#!/usr/bin/env python3
"""Safely extract the pinned InHARD fit and calibration data."""

from __future__ import annotations

import argparse
import ctypes
import csv
import datetime as dt
import fcntl
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import zlib


FIT_SUBJECTS = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
CALIBRATION_SUBJECTS = ("P13", "P14")
ALLOWED_SUBJECTS = FIT_SUBJECTS + CALIBRATION_SUBJECTS
SEALED_SUBJECTS = ("P15", "P16")
CLOSED_SUBJECTS = ("P02", "P05", "P06", "P07")
FORBIDDEN_SUBJECTS = SEALED_SUBJECTS + CLOSED_SUBJECTS
TARGET_ACTIONS = {
    4: "Take screwdriver",
    5: "Put down screwdriver",
    10: "Take component",
    11: "Put down component",
}

DEFAULT_ARCHIVE = Path("/home/zwatx/datasets/inhard/archive/01-InHARD.7z.001")
DEFAULT_LISTING = Path("/home/zwatx/datasets/inhard/archive_listing.slt")
DEFAULT_SEVEN_ZIP = Path("/home/zwatx/tools/7zip-26.00/root/usr/lib/7zip/7z")
DEFAULT_OUTPUT = Path("/home/zwatx/datasets/inhard/development")
CSV_ARCHIVE_PATH = "Online/InHARD.csv"
SPECS_PATH = "Online/Labels/Annotation_specs/Annotation_specs.xml"
MARKER_NAME = ".inhard-development-owner"
MARKER_CONTENT = b"inhard-development-extraction-v1\n"
INCLUDE_NAME = ".inhard-development-include"
MANIFEST_NAME = "extraction_manifest.json"
MANIFEST_TEMP_NAME = ".extraction_manifest.json.partial"
RECORDING_RE = re.compile(r"^(P\d{2}_R[^/]*)$")
CRC_RE = re.compile(r"^[0-9A-Fa-f]{8}$")


class ExtractionError(RuntimeError):
    """A fail-closed extraction failure."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_archive_path(value: str) -> PurePosixPath:
    if not value or "\x00" in value or "\\" in value or "\n" in value or "\r" in value:
        raise ExtractionError(f"invalid archive path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/") or any(part in ("", ".", "..") for part in path.parts):
        raise ExtractionError(f"unsafe archive path: {value!r}")
    if re.match(r"^[A-Za-z]:", value):
        raise ExtractionError(f"absolute archive path: {value!r}")
    return path


def parse_slt(text: str) -> list[dict]:
    lines = text.splitlines()
    try:
        start = lines.index("----------") + 1
    except ValueError as exc:
        raise ExtractionError("listing has no file-record separator") from exc

    blocks: list[list[str]] = []
    block: list[str] = []
    for line in lines[start:] + [""]:
        if line == "":
            if block:
                blocks.append(block)
                block = []
            continue
        block.append(line)
    if not blocks:
        raise ExtractionError("listing contains no file records")

    records = []
    seen_paths: set[str] = set()
    for block in blocks:
        fields: dict[str, str] = {}
        for line in block:
            if " = " not in line:
                raise ExtractionError(f"malformed listing line: {line!r}")
            key, value = line.split(" = ", 1)
            if not key or key in fields:
                raise ExtractionError(f"duplicate or empty listing field: {key!r}")
            fields[key] = value
        required = {"Path", "Size", "CRC", "Attributes"}
        if not required <= fields.keys():
            raise ExtractionError(f"incomplete listing record: {fields.get('Path', '<unknown>')}")
        path = str(validate_archive_path(fields["Path"]))
        if path in seen_paths:
            raise ExtractionError(f"duplicate archive path: {path}")
        seen_paths.add(path)
        if not re.fullmatch(r"(?:0|[1-9]\d*)", fields["Size"]):
            raise ExtractionError(f"invalid size for {path}")
        size = int(fields["Size"])
        attributes = fields["Attributes"]
        if not attributes:
            raise ExtractionError(f"missing attributes for {path}")
        is_dir = attributes[0] == "D"
        symlink_like = any(key in fields for key in ("Symbolic Link", "Hard Link"))
        symlink_like = symlink_like or re.search(r"(?:^|\s)l[rwx-]{9}(?:\s|$)", attributes) is not None
        if symlink_like or attributes[0] not in ("D", "A", "."):
            raise ExtractionError(f"unsupported archive entry type: {path}")
        crc = fields["CRC"].upper()
        if is_dir:
            if size != 0 or crc:
                raise ExtractionError(f"ambiguous directory record: {path}")
        elif not CRC_RE.fullmatch(crc):
            raise ExtractionError(f"invalid CRC for {path}")
        records.append(
            {
                "path": path,
                "size": size,
                "crc": crc,
                "attributes": attributes,
                "is_dir": is_dir,
            }
        )
    return records


def _media_match(path: str) -> tuple[str, str] | None:
    patterns = (
        (r"^Online/RGB/(P\d{2}_R[^/]*)\.mp4$", "rgb"),
        (r"^Online/Skeleton/(P\d{2}_R[^/]*)\.bvh$", "skeleton"),
        (r"^Online/Labels/(P\d{2}_R[^/]*)\.anvil$", "labels"),
    )
    for pattern, modality in patterns:
        match = re.fullmatch(pattern, path)
        if match:
            return match.group(1), modality
    return None


def select_files(records: list[dict]) -> tuple[list[dict], set[str]]:
    selected = []
    stems = {"rgb": set(), "skeleton": set(), "labels": set()}
    specs = []
    for record in records:
        if record["is_dir"]:
            continue
        path = record["path"]
        if path == SPECS_PATH:
            specs.append(record)
            selected.append(record)
            continue
        match = _media_match(path)
        if not match:
            continue
        stem, modality = match
        subject = stem[:3]
        if subject in ALLOWED_SUBJECTS:
            if not RECORDING_RE.fullmatch(stem):
                raise ExtractionError(f"invalid recording stem: {stem}")
            stems[modality].add(stem)
            selected.append(record)
    if len(specs) != 1:
        raise ExtractionError("annotation specs file is missing or ambiguous")
    if not (stems["rgb"] == stems["skeleton"] == stems["labels"]):
        raise ExtractionError("RGB, Skeleton, and ANVIL recording stems do not align")
    recordings = stems["rgb"]
    represented = {stem[:3] for stem in recordings}
    if represented != set(ALLOWED_SUBJECTS):
        raise ExtractionError("selected files do not represent every allowed subject")
    if any(stem[:3] in FORBIDDEN_SUBJECTS for stem in recordings):
        raise ExtractionError("selected files include a forbidden subject")
    return sorted(selected, key=lambda item: item["path"]), recordings


def crc32_file(path: Path) -> str:
    checksum = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return f"{checksum & 0xFFFFFFFF:08X}"


def verify_regular_file(path: Path, record: dict) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ExtractionError(f"missing extracted file: {record['path']}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ExtractionError(f"extracted path is not a regular file: {record['path']}")
    if info.st_size != record["size"]:
        raise ExtractionError(f"size mismatch for {record['path']}")
    if crc32_file(path) != record["crc"]:
        raise ExtractionError(f"CRC mismatch for {record['path']}")


def expected_directories(selected: list[dict]) -> set[str]:
    result = set()
    for record in selected:
        parent = PurePosixPath(record["path"]).parent
        while str(parent) != ".":
            result.add(str(parent))
            parent = parent.parent
    result.add("Online")
    return result


def inspect_staging(
    stage: Path,
    selected: list[dict],
    allow_generated: bool = True,
    require_all_selected: bool = False,
) -> None:
    selected_by_path = {record["path"]: record for record in selected}
    allowed_files = set(selected_by_path)
    if allow_generated:
        allowed_files.update(
            {MARKER_NAME, INCLUDE_NAME, CSV_ARCHIVE_PATH, MANIFEST_NAME, MANIFEST_TEMP_NAME}
        )
    allowed_dirs = expected_directories(selected)
    found_selected = set()
    for path in stage.rglob("*"):
        relative = path.relative_to(stage).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ExtractionError(f"symlink in staging tree: {relative}")
        if stat.S_ISDIR(info.st_mode):
            if relative not in allowed_dirs:
                raise ExtractionError(f"unexpected staged directory: {relative}")
        elif stat.S_ISREG(info.st_mode):
            if relative not in allowed_files:
                raise ExtractionError(f"unexpected staged file: {relative}")
            if relative in selected_by_path:
                verify_regular_file(path, selected_by_path[relative])
                found_selected.add(relative)
        else:
            raise ExtractionError(f"unsupported staged path: {relative}")
    if require_all_selected:
        missing = sorted(set(selected_by_path) - found_selected)
        if missing:
            raise ExtractionError(f"missing selected archive file: {missing[0]}")


def prepare_staging(stage: Path) -> bool:
    try:
        stage.mkdir(mode=0o700, parents=False)
    except FileExistsError:
        try:
            stage_info = stage.lstat()
        except OSError as exc:
            raise ExtractionError("cannot inspect existing staging path") from exc
        if not stat.S_ISDIR(stage_info.st_mode):
            raise ExtractionError("existing staging path is not an owned directory")
        marker = stage / MARKER_NAME
        try:
            info = marker.lstat()
        except OSError as exc:
            raise ExtractionError("existing staging directory is not owned") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ExtractionError("existing staging directory has no exact ownership marker")
        try:
            content = marker.read_bytes()
        except OSError as exc:
            raise ExtractionError("cannot read staging ownership marker") from exc
        if content != MARKER_CONTENT:
            raise ExtractionError("existing staging directory has no exact ownership marker")
        return True
    (stage / MARKER_NAME).write_bytes(MARKER_CONTENT)
    return False


def write_include_list(stage: Path, selected: list[dict]) -> Path:
    path = stage / INCLUDE_NAME
    content = "".join(record["path"] + "\n" for record in selected)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def subject_role(subject: str) -> str:
    return "fit" if subject in FIT_SUBJECTS else "calibration"


def filter_csv_rows(source: io.TextIOBase, destination: io.TextIOBase, recordings: set[str]) -> tuple[int, dict]:
    reader = csv.DictReader(source)
    required = {"File", "Subject", "Meta_action_class_number", "Meta_action_label"}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ExtractionError("InHARD.csv is missing required columns")

    writer = csv.DictWriter(destination, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    row_count = 0
    retained_subjects = set()
    counts = {
        str(number): {
            "label": label,
            "total": 0,
            "by_role": {},
            "by_subject": {},
            "by_recording": {},
        }
        for number, label in TARGET_ACTIONS.items()
    }
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ExtractionError("InHARD.csv contains a malformed row")
        subject = row["Subject"]
        if subject not in ALLOWED_SUBJECTS:
            continue
        recording = row["File"]
        if recording[:3] != subject or not RECORDING_RE.fullmatch(recording):
            raise ExtractionError("CSV recording prefix disagrees with Subject")
        if recording not in recordings:
            raise ExtractionError(f"CSV references an unselected recording: {recording}")
        if subject in FORBIDDEN_SUBJECTS:
            raise ExtractionError("retained CSV contains a forbidden subject")
        writer.writerow(row)
        row_count += 1
        retained_subjects.add(subject)
        try:
            action = int(row["Meta_action_class_number"])
        except ValueError as exc:
            raise ExtractionError("invalid meta action number") from exc
        if action in TARGET_ACTIONS:
            if row["Meta_action_label"] != TARGET_ACTIONS[action]:
                raise ExtractionError(f"meta action label mismatch for {action}")
            target = counts[str(action)]
            target["total"] += 1
            for key, value in (
                ("by_role", subject_role(subject)),
                ("by_subject", subject),
                ("by_recording", recording),
            ):
                target[key][value] = target[key].get(value, 0) + 1
    if retained_subjects != set(ALLOWED_SUBJECTS):
        raise ExtractionError("filtered CSV does not represent every allowed subject")
    return row_count, counts


def filter_csv(data: bytes, recordings: set[str]) -> tuple[str, int, dict]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("InHARD.csv is not valid UTF-8") from exc
    source = io.StringIO(text, newline="")
    output = io.StringIO(newline="")
    row_count, counts = filter_csv_rows(source, output, recordings)
    return output.getvalue(), row_count, counts


def stream_filter_csv(command: list[str], destination: Path, recordings: set[str]) -> tuple[int, dict]:
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if process.stdout is None:
        process.wait()
        raise ExtractionError("7zip CSV stream has no stdout pipe")
    try:
        with io.TextIOWrapper(
            process.stdout, encoding="utf-8-sig", errors="strict", newline=""
        ) as source:
            with destination.open("w", encoding="utf-8", newline="") as output:
                row_count, counts = filter_csv_rows(source, output, recordings)
    except UnicodeDecodeError as exc:
        raise ExtractionError("InHARD.csv is not valid UTF-8") from exc
    finally:
        returncode = process.wait()
    if returncode != 0:
        raise ExtractionError(f"7zip CSV stream failed with status {returncode}")
    return row_count, counts


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_name(MANIFEST_TEMP_NAME)
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def promote_no_replace(stage: Path, output: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise ExtractionError("atomic no-replace rename is unavailable")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd,
        os.fsencode(stage),
        at_fdcwd,
        os.fsencode(output),
        rename_noreplace,
    )
    if result:
        error = ctypes.get_errno()
        if error == getattr(os, "EEXIST", 17):
            raise ExtractionError(f"refusing to overwrite existing output: {output}")
        raise ExtractionError(f"could not atomically promote staging directory: {os.strerror(error)}")


class ProcessLock:
    def __init__(self, output: Path):
        self.path = output.parent / f".{output.name}.lock"
        self.fd: int | None = None

    def __enter__(self) -> "ProcessLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            self.fd = os.open(self.path, flags, 0o600)
            if not stat.S_ISREG(os.fstat(self.fd).st_mode):
                raise ExtractionError(f"lock is not a regular file: {self.path}")
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.close()
            raise ExtractionError(f"another extraction holds {self.path}") from exc
        except (OSError, ExtractionError):
            self.close()
            raise
        return self

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *_args: object) -> None:
        self.close()


def run_extraction(archive: Path, listing: Path, seven_zip: Path, output: Path) -> dict:
    created_at = utc_now()
    stage = output.with_name(output.name + ".partial")
    with ProcessLock(output):
        if output.exists() or output.is_symlink():
            raise ExtractionError(f"refusing to overwrite existing output: {output}")
        records = parse_slt(listing.read_text(encoding="utf-8"))
        selected, recordings = select_files(records)
        resumed = prepare_staging(stage)
        inspect_staging(stage, selected)
        include = write_include_list(stage, selected)

        command = [
            str(seven_zip), "x", str(archive), f"-o{stage}", "-y", "-aos", "-spd",
            f"-i@{include}",
        ]
        completed = subprocess.run(command, stdin=subprocess.DEVNULL)
        if completed.returncode != 0:
            raise ExtractionError(f"7zip extraction failed with status {completed.returncode}")
        inspect_staging(stage, selected, require_all_selected=True)

        csv_command = [str(seven_zip), "x", "-so", str(archive), CSV_ARCHIVE_PATH]
        csv_path = stage / CSV_ARCHIVE_PATH
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        row_count, target_counts = stream_filter_csv(csv_command, csv_path, recordings)

        inspect_staging(stage, selected, require_all_selected=True)
        if any(subject in path.name for path in stage.rglob("*") for subject in FORBIDDEN_SUBJECTS):
            raise ExtractionError("forbidden subject filename in final staging tree")
        if any(path.name.endswith(".partial") for path in stage.rglob("*")):
            raise ExtractionError("partial filename remains in final staging tree")
        completed_at = utc_now()
        manifest = {
            "status": "complete",
            "created_at": created_at,
            "completed_at": completed_at,
            "resumed": resumed,
            "subjects": {
                "fit": list(FIT_SUBJECTS),
                "calibration": list(CALIBRATION_SUBJECTS),
                "sealed_excluded": list(SEALED_SUBJECTS),
                "closed_excluded": list(CLOSED_SUBJECTS),
            },
            "source": {
                "archive": str(archive),
                "listing": str(listing),
                "seven_zip": str(seven_zip),
            },
            "selected_file_count": len(selected),
            "selected_bytes": sum(record["size"] for record in selected),
            "filtered_csv_row_count": row_count,
            "target_action_counts": target_counts,
        }
        atomic_json(stage / MANIFEST_NAME, manifest)
        promote_no_replace(stage, output)
        return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--listing", type=Path, default=DEFAULT_LISTING)
    parser.add_argument("--seven-zip", type=Path, default=DEFAULT_SEVEN_ZIP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_extraction(args.archive, args.listing, args.seven_zip, args.output)
    except (ExtractionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"complete: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
