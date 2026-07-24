#!/usr/bin/env python3
"""Safely import and verify a returned HAR campaign ZIP archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Mapping

ARTIFACT_VERSION = 1
EXPECTED_RECEIPTS = {
    "endpoint": 6,
    "embedding": 6,
    "temporal": 36,
    "calibration": 36,
}


class ImportError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _safe_member_path(name: str) -> Path:
    value = PurePosixPath(name)
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise ImportError(f"archive path is unsafe: {name}")
    return Path(*value.parts)


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    *,
    max_uncompressed_bytes: int,
) -> dict:
    """Extract regular files only, rejecting escapes, links, and duplicates."""

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    seen: set[Path] = set()
    total = 0
    files = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            relative = _safe_member_path(info.filename)
            if relative in seen:
                raise ImportError(f"archive path is duplicated: {info.filename}")
            seen.add(relative)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ImportError(f"archive link is not allowed: {info.filename}")
            if info.is_dir():
                (destination / relative).mkdir(parents=True, exist_ok=True)
                continue
            total += int(info.file_size)
            if total > max_uncompressed_bytes:
                raise ImportError(
                    "archive exceeds the configured uncompressed-size limit"
                )
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            files += 1
    return {"files": files, "uncompressed_bytes": total}


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportError(f"invalid JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise ImportError(f"JSON artifact must contain an object: {path}")
    return value


def _campaign_relative(recorded: object) -> Path:
    value = PurePosixPath(str(recorded).replace("\\", "/"))
    parts = value.parts
    indices = [index for index, part in enumerate(parts) if part == "campaign"]
    if not indices:
        if value.is_absolute() or ".." in parts:
            raise ImportError(f"recorded campaign path is unsafe: {recorded}")
        return Path(*parts)
    relative = parts[indices[-1] + 1 :]
    if not relative or ".." in relative:
        raise ImportError(f"recorded campaign path is invalid: {recorded}")
    return Path(*relative)


def _validate_record(
    campaign_root: Path,
    record: Mapping[str, object],
    *,
    exact_fields: bool = True,
) -> Path:
    required = {"path", "bytes", "sha256"}
    if exact_fields and set(record) != required:
        raise ImportError("artifact record fields drifted")
    if not exact_fields and not {"path", "sha256"} <= set(record):
        raise ImportError("artifact record fields are incomplete")
    path = campaign_root / _campaign_relative(record["path"])
    if (
        not path.is_file()
        or (
            "bytes" in record
            and path.stat().st_size != record["bytes"]
        )
        or sha256_file(path) != record["sha256"]
    ):
        raise ImportError(f"returned artifact is missing or changed: {path}")
    return path


def _find_campaign_root(extracted_root: Path) -> Path:
    candidates = sorted(extracted_root.rglob("preflight_receipt.json"))
    if len(candidates) != 1:
        raise ImportError(
            "returned archive must contain exactly one campaign preflight receipt"
        )
    return candidates[0].parent


def validate_returned_campaign(extracted_root: Path) -> dict:
    """Validate every returned receipt and summarize completion truthfully."""

    campaign_root = _find_campaign_root(extracted_root)
    preflight = _load_json(campaign_root / "preflight_receipt.json")
    if preflight.get("artifact_version") != ARTIFACT_VERSION:
        raise ImportError("campaign preflight version drifted")

    receipt_root = campaign_root / "receipts"
    counts: Counter[str] = Counter()
    validated_artifacts = 0
    for receipt_path in sorted(receipt_root.glob("*/*.json")):
        category = receipt_path.parent.name
        receipt = _load_json(receipt_path)
        records = receipt.get("artifacts")
        command_sha = receipt.get("command_sha256")
        if (
            receipt.get("artifact_version") != ARTIFACT_VERSION
            or not isinstance(command_sha, str)
            or len(command_sha) != 64
            or not isinstance(records, list)
            or not records
        ):
            raise ImportError(f"job receipt is invalid: {receipt_path}")
        for record in records:
            if not isinstance(record, Mapping):
                raise ImportError(f"job receipt artifact is invalid: {receipt_path}")
            _validate_record(campaign_root, record)
            validated_artifacts += 1
        counts[category] += 1

    collection_path = campaign_root / "campaign_collection.json"
    collection = _load_json(collection_path) if collection_path.is_file() else None
    freeze_path = campaign_root / "winner_freeze.json"
    freeze = _load_json(freeze_path) if freeze_path.is_file() else None
    screen_path = campaign_root / "screen_results.json"
    screen = _load_json(screen_path) if screen_path.is_file() else None
    if collection is not None:
        if (
            collection.get("artifact_version") != ARTIFACT_VERSION
            or collection.get("kind") != "har_b40_campaign_collection"
        ):
            raise ImportError("campaign collection identity drifted")
        for name, path in (("screen", screen_path), ("freeze", freeze_path)):
            record = collection.get(name)
            if not isinstance(record, Mapping):
                raise ImportError(f"campaign collection is missing {name}")
            resolved = _validate_record(
                campaign_root, record, exact_fields=False
            )
            if resolved != path:
                raise ImportError(f"campaign collection {name} path drifted")
        winner_records = collection.get("winner_only")
        if not isinstance(winner_records, list):
            raise ImportError("campaign winner-only collection is invalid")
        for winner in winner_records:
            if not isinstance(winner, Mapping):
                raise ImportError("campaign winner-only record is invalid")
            _validate_record(
                campaign_root, winner, exact_fields=False
            )

    complete = bool(collection and collection.get("complete") is True)
    expected = dict(EXPECTED_RECEIPTS)
    winner_authorized = bool(
        freeze and freeze.get("protected_final_authorized") is True
    )
    expected["winner_only"] = 3 if winner_authorized else 0
    if complete:
        drifted = {
            key: {"expected": value, "actual": counts.get(key, 0)}
            for key, value in expected.items()
            if counts.get(key, 0) != value
        }
        if drifted:
            raise ImportError(f"complete campaign receipt counts drifted: {drifted}")

    relative_root = campaign_root.relative_to(extracted_root).as_posix()
    return {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "har_campaign_return_import",
        "campaign_root": relative_root,
        "preflight_complete": True,
        "screen_complete": screen is not None,
        "freeze_complete": freeze is not None,
        "collection_complete": collection is not None,
        "complete": complete,
        "freeze_decision": freeze.get("decision") if freeze else None,
        "protected_final_authorized": winner_authorized,
        "receipt_counts": {
            key: counts.get(key, 0)
            for key in (*EXPECTED_RECEIPTS, "winner_only")
        },
        "expected_receipt_counts": expected,
        "validated_receipt_artifacts": validated_artifacts,
        "screen_decision": screen.get("decision") if screen else None,
        "promotion": collection.get("promotion") if collection else None,
    }


def import_archive(
    archive_path: Path,
    output_dir: Path,
    *,
    max_uncompressed_gb: float = 200.0,
) -> dict:
    archive_path = Path(archive_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not archive_path.is_file():
        raise ImportError(f"returned archive is missing: {archive_path}")
    if output_dir.exists():
        raise ImportError(f"import destination already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent)
    )
    try:
        extracted = staging / "files"
        extraction = safe_extract_zip(
            archive_path,
            extracted,
            max_uncompressed_bytes=int(max_uncompressed_gb * 1024**3),
        )
        result = validate_returned_campaign(extracted)
        receipt = {
            **result,
            "source_archive": {
                "name": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
                **extraction,
            },
        }
        atomic_write_json(staging / "import_receipt.json", receipt)
        staging.rename(output_dir)
        return receipt
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-uncompressed-gb", type=float, default=200.0)
    args = parser.parse_args()
    result = import_archive(
        args.archive,
        args.out,
        max_uncompressed_gb=args.max_uncompressed_gb,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
