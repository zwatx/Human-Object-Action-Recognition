#!/usr/bin/env python3
"""Audit the extracted InHARD development dataset for downstream readiness."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import xml.etree.ElementTree as ET


FIT_SUBJECTS = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
CALIBRATION_SUBJECTS = ("P13", "P14")
SEALED_SUBJECTS = ("P15", "P16")
CLOSED_SUBJECTS = ("P02", "P05", "P06", "P07")
ALLOWED_SUBJECTS = FIT_SUBJECTS + CALIBRATION_SUBJECTS
FORBIDDEN_SUBJECTS = SEALED_SUBJECTS + CLOSED_SUBJECTS
TARGET_ACTIONS = {
    4: "Take screwdriver",
    5: "Put down screwdriver",
    10: "Take component",
    11: "Put down component",
}
EXPECTED_RECORDINGS = 25
RGB_FPS = 30_000 / 1_001
DURATION_TOLERANCE_SECONDS = 5e-5
FRAME_TOLERANCE = 1.0
DEFAULT_DATA_ROOT = Path("/home/zwatx/datasets/inhard/development")
DEFAULT_OUTPUT = Path("/home/zwatx/datasets/inhard/analysis/development_readiness.json")
RECORDING_RE = re.compile(r"^(P\d{2}_R.+)$")
CHANNELS_RE = re.compile(r"^\s*CHANNELS\s+(\d+)(?:\s+\S+)*\s*$")
FRAMES_RE = re.compile(r"^\s*Frames:\s*(\d+)\s*$")
FRAME_TIME_RE = re.compile(r"^\s*Frame Time:\s*(\S+)\s*$")
ANVIL_LABEL_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")


class AuditError(RuntimeError):
    """A fail-closed readiness audit error."""


def regular_file(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise AuditError(f"missing file: {path}") from exc
    if not stat.S_ISREG(mode):
        raise AuditError(f"path is not a regular file: {path}")


def load_manifest(path: Path) -> dict:
    regular_file(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError("extraction manifest is not valid UTF-8 JSON") from exc
    expected = {
        "fit": list(FIT_SUBJECTS),
        "calibration": list(CALIBRATION_SUBJECTS),
        "sealed_excluded": list(SEALED_SUBJECTS),
        "closed_excluded": list(CLOSED_SUBJECTS),
    }
    if manifest.get("status") != "complete":
        raise AuditError("extraction manifest is not complete")
    if manifest.get("subjects") != expected:
        raise AuditError("extraction manifest subject lists are not exact")
    if not isinstance(manifest.get("target_action_counts"), dict):
        raise AuditError("extraction manifest has no target_action_counts")
    return manifest


def discover_recordings(data_root: Path) -> list[str]:
    modalities = {
        "RGB": (data_root / "Online" / "RGB", ".mp4"),
        "Skeleton": (data_root / "Online" / "Skeleton", ".bvh"),
        "Labels": (data_root / "Online" / "Labels", ".anvil"),
    }
    discovered: dict[str, set[str]] = {}
    for name, (directory, suffix) in modalities.items():
        try:
            entries = list(directory.iterdir())
        except OSError as exc:
            raise AuditError(f"cannot inventory {name} directory") from exc
        stems: set[str] = set()
        for path in entries:
            if path.suffix.lower() != suffix:
                continue
            regular_file(path)
            if not RECORDING_RE.fullmatch(path.stem):
                raise AuditError(f"invalid {name} recording stem: {path.stem}")
            if path.stem in stems:
                raise AuditError(f"duplicate {name} recording stem: {path.stem}")
            stems.add(path.stem)
        discovered[name] = stems
    if not (
        discovered["RGB"] == discovered["Skeleton"] == discovered["Labels"]
    ):
        raise AuditError("RGB, Skeleton, and Labels recording stems do not align")
    recordings = sorted(discovered["RGB"])
    if len(recordings) != EXPECTED_RECORDINGS:
        raise AuditError(f"expected exactly {EXPECTED_RECORDINGS} recordings")
    for recording in recordings:
        subject = recording[:3]
        if subject not in ALLOWED_SUBJECTS or subject in FORBIDDEN_SUBJECTS:
            raise AuditError(f"recording has forbidden or unknown subject: {recording}")
    return recordings


def finite_float(value: str, context: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise AuditError(f"{context} is not numeric") from exc
    if not math.isfinite(number):
        raise AuditError(f"{context} is not finite")
    return number


def parse_bvh(path: Path) -> dict:
    regular_file(path)
    expected_channels = 0
    declared_frames: int | None = None
    frame_time: float | None = None
    motion_rows = 0
    in_motion = False
    try:
        with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
            for line_number, line in enumerate(handle, 1):
                stripped = line.strip()
                if not in_motion:
                    channel_match = CHANNELS_RE.fullmatch(line)
                    if channel_match:
                        count = int(channel_match.group(1))
                        if len(stripped.split()) != count + 2:
                            raise AuditError(
                                f"{path.name} CHANNELS declaration does not match its names"
                            )
                        expected_channels += count
                    if stripped == "MOTION":
                        in_motion = True
                    continue
                if not stripped and (declared_frames is None or frame_time is None):
                    continue
                if declared_frames is None:
                    match = FRAMES_RE.fullmatch(line)
                    if not match:
                        raise AuditError(f"{path.name} has no valid Frames declaration")
                    declared_frames = int(match.group(1))
                    if declared_frames == 0:
                        raise AuditError(f"{path.name} must declare at least one frame")
                    continue
                if frame_time is None:
                    match = FRAME_TIME_RE.fullmatch(line)
                    if not match:
                        raise AuditError(f"{path.name} has no valid Frame Time declaration")
                    frame_time = finite_float(match.group(1), f"{path.name} frame time")
                    if frame_time <= 0:
                        raise AuditError(f"{path.name} frame time must be positive")
                    continue
                fields = stripped.split()
                if not fields:
                    raise AuditError(f"{path.name} has an empty motion row at line {line_number}")
                if len(fields) != expected_channels:
                    raise AuditError(
                        f"{path.name} motion row has {len(fields)} fields, "
                        f"expected {expected_channels}"
                    )
                for field in fields:
                    finite_float(field, f"{path.name} motion value")
                motion_rows += 1
    except (OSError, UnicodeDecodeError) as exc:
        raise AuditError(f"cannot parse BVH file: {path.name}") from exc
    if not in_motion:
        raise AuditError(f"{path.name} has no MOTION section")
    if expected_channels <= 0:
        raise AuditError(f"{path.name} has no HIERARCHY CHANNELS")
    if declared_frames is None or frame_time is None:
        raise AuditError(f"{path.name} has incomplete MOTION metadata")
    if declared_frames != motion_rows:
        raise AuditError(
            f"{path.name} declares {declared_frames} frames but has {motion_rows} motion rows"
        )
    return {
        "declared_frames": declared_frames,
        "frame_time_seconds": frame_time,
        "channel_count": expected_channels,
    }


def parse_anvil_track(track: ET.Element, recording: str) -> list[dict]:
    result = []
    for expected_index, element in enumerate(track.findall("el")):
        if element.get("index") != str(expected_index):
            raise AuditError(
                f"{recording} {track.get('name')} indices are not contiguous"
            )
        attributes = [
            item for item in element.findall("attribute") if item.get("name") == "type"
        ]
        if len(attributes) != 1 or attributes[0].text is None:
            raise AuditError(f"{recording} {track.get('name')} has no exact type label")
        start = finite_float(element.get("start", ""), f"{recording} ANVIL start")
        end = finite_float(element.get("end", ""), f"{recording} ANVIL end")
        if start < 0 or end < start:
            raise AuditError(f"{recording} ANVIL timing is invalid")
        result.append({"label": attributes[0].text, "start": start, "end": end})
    return result


def parse_anvil(path: Path, recording: str) -> tuple[list[dict], list[dict]]:
    regular_file(path)
    try:
        with path.open("rb") as handle:
            if handle.read(2) not in (b"\xff\xfe", b"\xfe\xff"):
                raise AuditError(f"{recording} ANVIL file is not UTF-16")
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError, UnicodeError) as exc:
        raise AuditError(f"cannot parse UTF-16 ANVIL XML: {recording}") from exc
    tracks: dict[str, ET.Element] = {}
    for track in root.findall(".//track"):
        name = track.get("name")
        if name in ("Action Label", "Meta-Action Label"):
            if name in tracks:
                raise AuditError(f"{recording} has duplicate {name} tracks")
            tracks[name] = track
    if set(tracks) != {"Action Label", "Meta-Action Label"}:
        raise AuditError(f"{recording} is missing required ANVIL tracks")
    return (
        parse_anvil_track(tracks["Action Label"], recording),
        parse_anvil_track(tracks["Meta-Action Label"], recording),
    )


def integer(row: dict[str, str], field: str, row_number: int) -> int:
    try:
        value = int(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuditError(f"CSV row {row_number} has invalid {field}") from exc
    return value


def number(row: dict[str, str], field: str, row_number: int) -> float:
    try:
        value = row[field]
    except KeyError as exc:
        raise AuditError(f"CSV is missing required field: {field}") from exc
    return finite_float(value, f"CSV row {row_number} {field}")


def read_csv(
    path: Path, recordings: set[str], bvh: dict[str, dict]
) -> tuple[dict[str, list[dict]], int]:
    regular_file(path)
    grouped = {recording: [] for recording in recordings}
    required = {
        "Action_end_bvh_frame",
        "Action_end_rgb_frame",
        "Action_end_rgb_sec",
        "Action_label",
        "Action_start_bvh_frame",
        "Action_start_rgb_frame",
        "Action_start_rgb_sec",
        "Duration_sec",
        "File",
        "Meta_action_class_number",
        "Meta_action_label",
        "Subject",
    }
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
        with handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not required <= set(reader.fieldnames):
                raise AuditError("CSV is missing required fields")
            for row_number, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise AuditError(f"CSV row {row_number} has missing or surplus fields")
                recording = row["File"]
                subject = row["Subject"]
                if (
                    recording not in recordings
                    or subject not in ALLOWED_SUBJECTS
                    or subject in FORBIDDEN_SUBJECTS
                    or recording[:3] != subject
                ):
                    raise AuditError(
                        f"CSV row {row_number} has forbidden or unselected recording/subject"
                    )
                bvh_start = integer(row, "Action_start_bvh_frame", row_number)
                bvh_end = integer(row, "Action_end_bvh_frame", row_number)
                rgb_start = integer(row, "Action_start_rgb_frame", row_number)
                rgb_end = integer(row, "Action_end_rgb_frame", row_number)
                start_sec = number(row, "Action_start_rgb_sec", row_number)
                end_sec = number(row, "Action_end_rgb_sec", row_number)
                duration = number(row, "Duration_sec", row_number)
                declared_frames = bvh[recording]["declared_frames"]
                if not (0 <= bvh_start <= bvh_end < declared_frames):
                    raise AuditError(f"CSV row {row_number} BVH frame bounds are invalid")
                if not (0 <= rgb_start <= rgb_end and 0 <= start_sec <= end_sec):
                    raise AuditError(f"CSV row {row_number} RGB bounds are invalid")
                if duration < 0 or abs(duration - (end_sec - start_sec)) > DURATION_TOLERANCE_SECONDS:
                    raise AuditError(f"CSV row {row_number} duration does not match endpoints")
                frame_time = bvh[recording]["frame_time_seconds"]
                for frame, seconds, label in (
                    (bvh_start, start_sec, "start"),
                    (bvh_end, end_sec, "end"),
                ):
                    if abs(frame * frame_time - seconds) > frame_time * FRAME_TOLERANCE + 1e-12:
                        raise AuditError(
                            f"CSV row {row_number} BVH {label} disagrees with seconds"
                        )
                for frame, seconds, label in (
                    (rgb_start, start_sec, "start"),
                    (rgb_end, end_sec, "end"),
                ):
                    if abs(frame / RGB_FPS - seconds) > FRAME_TOLERANCE / RGB_FPS + 1e-12:
                        raise AuditError(
                            f"CSV row {row_number} RGB {label} disagrees with seconds"
                        )
                row["_duration"] = duration
                row["_meta_class"] = integer(row, "Meta_action_class_number", row_number)
                expected_label = TARGET_ACTIONS.get(row["_meta_class"])
                if expected_label is not None and row["Meta_action_label"] != expected_label:
                    raise AuditError(
                        f"CSV row {row_number} target action label is not exact"
                    )
                grouped[recording].append(row)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise AuditError("cannot parse filtered CSV") from exc
    return grouped, sum(len(rows) for rows in grouped.values())


def compare_anvil(recording: str, rows: list[dict], actions: list[dict],
                  meta_actions: list[dict]) -> list[dict]:
    if len(actions) != len(rows) or len(meta_actions) != len(rows):
        raise AuditError(f"{recording} ANVIL and CSV row counts differ")
    differences = []
    for index, (row, action, meta) in enumerate(zip(rows, actions, meta_actions)):
        if action["label"] != row["Action_label"]:
            raise AuditError(f"{recording} Action Label differs from CSV at index {index}")
        match = ANVIL_LABEL_RE.fullmatch(meta["label"])
        if (
            match is None
            or int(match.group(1)) != row["_meta_class"]
            or match.group(2) != row["Meta_action_label"]
        ):
            raise AuditError(f"{recording} Meta-Action Label differs from CSV at index {index}")
        if action["start"] != meta["start"] or action["end"] != meta["end"]:
            differences.append(
                {
                    "recording": recording,
                    "index": index,
                    "action_start_seconds": action["start"],
                    "action_end_seconds": action["end"],
                    "meta_start_seconds": meta["start"],
                    "meta_end_seconds": meta["end"],
                    "start_difference_seconds": meta["start"] - action["start"],
                    "end_difference_seconds": meta["end"] - action["end"],
                }
            )
    return differences


def percentile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def target_report(grouped: dict[str, list[dict]], manifest: dict) -> dict:
    report = {}
    for action_number, label in TARGET_ACTIONS.items():
        entries = [
            (recording, row)
            for recording, rows in grouped.items()
            for row in rows
            if row["_meta_class"] == action_number
        ]
        durations = sorted(row["_duration"] for _, row in entries)
        if not durations:
            raise AuditError(f"target action {action_number} has no segments")
        by_role: dict[str, int] = {}
        by_subject: dict[str, int] = {}
        by_recording: dict[str, int] = {}
        for recording, row in entries:
            subject = row["Subject"]
            role = "fit" if subject in FIT_SUBJECTS else "calibration"
            for mapping, key in (
                (by_role, role),
                (by_subject, subject),
                (by_recording, recording),
            ):
                mapping[key] = mapping.get(key, 0) + 1
        actual = {
            "label": label,
            "total": len(entries),
            "by_role": dict(sorted(by_role.items())),
            "by_subject": dict(sorted(by_subject.items())),
            "by_recording": dict(sorted(by_recording.items())),
        }
        expected = manifest["target_action_counts"].get(str(action_number))
        if expected != actual:
            raise AuditError(f"manifest target count drift for action {action_number}")
        report[str(action_number)] = {
            "label": label,
            "segment_count": len(entries),
            "by_role": actual["by_role"],
            "by_subject": actual["by_subject"],
            "by_recording": actual["by_recording"],
            "duration_seconds": {
                "min": durations[0],
                "p25": percentile(durations, 0.25),
                "median": percentile(durations, 0.5),
                "p75": percentile(durations, 0.75),
                "max": durations[-1],
                "total": sum(durations),
            },
        }
    return report


def build_audit(data_root: Path) -> dict:
    manifest = load_manifest(data_root / "extraction_manifest.json")
    recordings = discover_recordings(data_root)
    bvh = {
        recording: parse_bvh(data_root / "Online" / "Skeleton" / f"{recording}.bvh")
        for recording in recordings
    }
    grouped, csv_row_count = read_csv(
        data_root / "Online" / "InHARD.csv", set(recordings), bvh
    )
    if manifest.get("filtered_csv_row_count") != csv_row_count:
        raise AuditError("manifest filtered CSV row count drift")
    timing_differences = []
    for recording in recordings:
        actions, meta_actions = parse_anvil(
            data_root / "Online" / "Labels" / f"{recording}.anvil", recording
        )
        timing_differences.extend(
            compare_anvil(recording, grouped[recording], actions, meta_actions)
        )
    report = {
        "status": "ready",
        "protected_media": {"opened": False},
        "subjects": {
            "fit": list(FIT_SUBJECTS),
            "calibration": list(CALIBRATION_SUBJECTS),
        },
        "recordings": recordings,
        "recording_count": len(recordings),
        "tolerances": {
            "duration_seconds": DURATION_TOLERANCE_SECONDS,
            "bvh_frames": FRAME_TOLERANCE,
            "rgb_frames": FRAME_TOLERANCE,
            "rgb_fps": RGB_FPS,
        },
        "bvh": {recording: bvh[recording] for recording in recordings},
        "anvil_action_meta_timing_differences": timing_differences,
        "target_actions": target_report(grouped, manifest),
    }
    encoded = json.dumps(report, sort_keys=True)
    if any(subject in encoded for subject in FORBIDDEN_SUBJECTS):
        raise AuditError("audit artifact would disclose a protected subject")
    return report


def atomic_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(partial, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    except BaseException:
        try:
            partial.unlink()
        except FileNotFoundError:
            pass
        raise


def run_audit(data_root: Path, output: Path) -> dict:
    report = build_audit(data_root)
    atomic_json(output, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_audit(args.data_root, args.out)
    except (AuditError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"ready: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
