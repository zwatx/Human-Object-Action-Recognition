#!/usr/bin/env python3
"""Safely extract the immutable true-S3 source payload."""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
from pathlib import Path


def extract(archive_path: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"refusing to replace source payload: {destination}")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive.getmembers():
                relative = Path(member.name)
                if (
                    not member.isfile()
                    or relative.is_absolute()
                    or ".." in relative.parts
                ):
                    raise ValueError(f"unsafe S3 payload member: {member.name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"unreadable S3 payload member: {member.name}")
                target = partial / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read())
                target.chmod(0o444)
        if not (partial / "manifest.json").is_file():
            raise ValueError("S3 payload has no manifest")
        os.replace(partial, destination)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.destination)


if __name__ == "__main__":
    main()
