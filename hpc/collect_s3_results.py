#!/usr/bin/env python3
"""Create or verify the immutable true-S3 result archive."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def inventory(root: Path) -> dict[str, tuple[int, str]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"refusing symbolic link: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            content = path.read_bytes()
            result[relative] = (len(content), sha256_bytes(content))
    return result


def ensure_receipt(output_root: Path) -> None:
    summary = output_root / "campaign_summary.json"
    if not summary.is_file():
        raise ValueError("campaign summary is missing after validation")
    summary_value = json.loads(summary.read_text())
    if (
        summary_value.get("complete") is not True
        or summary_value.get("protected_final_opened") is not False
    ):
        raise ValueError("campaign summary is not a complete development-only result")
    summary_sha256 = sha256_bytes(summary.read_bytes())
    receipt = output_root / "recovery_receipt.json"
    if receipt.exists():
        value = json.loads(receipt.read_text())
        if (
            value.get("status") != "complete"
            or value.get("campaign_summary_sha256") != summary_sha256
        ):
            raise ValueError(
                "existing recovery receipt does not match the campaign summary"
            )
        return
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = "unknown"
    receipt.write_text(
        json.dumps(
            {
                "artifact_version": 1,
                "status": "complete",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.executable,
                "torch": torch_version,
                "campaign_summary_sha256": summary_sha256,
            },
            indent=2,
        )
        + "\n"
    )


def verify_archive(
    destination: Path,
    expected: dict[str, tuple[int, str]],
) -> None:
    with zipfile.ZipFile(destination) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"result archive is corrupt at {corrupt}")
        names = set(archive.namelist())
        expected_names = {f"s3_output/{name}" for name in expected}
        if names != expected_names:
            raise ValueError("result archive inventory does not match current output")
        for relative, (size, digest) in expected.items():
            content = archive.read(f"s3_output/{relative}")
            if len(content) != size or sha256_bytes(content) != digest:
                raise ValueError(
                    f"result archive content does not match current output: {relative}"
                )


def collect(output_root: Path, destination: Path) -> Path:
    output_root = output_root.resolve()
    destination = destination.resolve()
    ensure_receipt(output_root)
    expected = inventory(output_root)
    if destination.exists():
        verify_archive(destination, expected)
        return destination

    temporary = destination.with_name(destination.name + f".partial.{os.getpid()}")
    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        allowZip64=True,
    ) as archive:
        for relative in expected:
            archive.write(output_root / relative, f"s3_output/{relative}")
    verify_archive(temporary, expected)
    os.replace(temporary, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print("S3 result archive:", collect(args.output_root, args.destination))


if __name__ == "__main__":
    main()
