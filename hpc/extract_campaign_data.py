#!/usr/bin/env python3
"""Safely extract and validate the two prepared cadence datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path


ROOT_NAMES = ("campaign_stride10", "campaign_stride5")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_root(root: Path) -> None:
    manifest_path = root / "payload_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("artifact_version") != 1 or not manifest.get("files"):
        raise ValueError(f"invalid payload manifest: {manifest_path}")
    for record in manifest["files"]:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe manifest path: {relative}")
        path = (root / relative).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"payload file is missing: {relative}")
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"payload file drifted: {relative}")


def extract(archive: Path, scratch_root: Path) -> None:
    destination = scratch_root / "har"
    roots = [destination / name for name in ROOT_NAMES]
    if all((root / "payload_manifest.json").is_file() for root in roots):
        for root in roots:
            validate_root(root)
        print(f"validated existing datasets in {destination}")
        return
    if any(root.exists() for root in roots):
        raise FileExistsError("partial campaign datasets exist; preserve or move them before extraction")
    destination.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="har-campaign-", dir=destination))
    try:
        with tarfile.open(archive, "r:gz") as handle:
            members = handle.getmembers()
            for member in members:
                relative = Path(member.name)
                if (
                    member.issym()
                    or member.islnk()
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or not relative.parts
                    or relative.parts[0] not in ROOT_NAMES
                ):
                    raise ValueError(f"unsafe archive member: {member.name}")
                target = (temporary / relative).resolve()
                if temporary.resolve() not in target.parents:
                    raise ValueError(f"archive member escapes extraction root: {member.name}")
            handle.extractall(temporary, filter="data")
        for name in ROOT_NAMES:
            validate_root(temporary / name)
        for name in ROOT_NAMES:
            (temporary / name).replace(destination / name)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    print(f"extracted and validated datasets in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    args = parser.parse_args()
    extract(args.archive.resolve(), args.scratch_root.resolve())


if __name__ == "__main__":
    main()
