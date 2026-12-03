#!/usr/bin/env python3
"""Add the true-S3 lane to a validated resumable campaign payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath


ADDED_FILES = (
    "scripts/s3_campaign.py",
    "scripts/run_appearance_skeleton_screen.mjs",
)
FORBIDDEN_SUBJECTS = ("P02", "P05", "P06", "P07", "P15", "P16")
FORBIDDEN_WORDS = ("phase", "smoke")
TEXT_SUFFIXES = (".json", ".mjs", ".py", ".sh", ".txt", ".toml", ".yaml", ".yml")
RUNNER = """#!/usr/bin/env bash
set -euo pipefail

: "${HAR_SOURCE_ROOT:?set HAR_SOURCE_ROOT}"
: "${HAR_SOURCE_MANIFEST:?set HAR_SOURCE_MANIFEST}"
: "${HAR_OUTPUT_ROOT:?set HAR_OUTPUT_ROOT}"
: "${HAR_CUDA_DEVICE:?set HAR_CUDA_DEVICE, for example cuda:0}"
: "${HAR_HPC_PYTHON:?set HAR_HPC_PYTHON to the prepared Python executable}"
python_bin="$HAR_HPC_PYTHON"
if [[ ! -x "$python_bin" ]]; then
  echo "Python environment is missing: $python_bin" >&2
  exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HAR_OUTPUT_ROOT"
failure_receipt="$HAR_OUTPUT_ROOT/s3_failure.json"
record_failure() {
  status=$?
  if [[ ! -e "$failure_receipt" ]]; then
    printf '{"returncode":%d}\n' "$status" > "$failure_receipt"
    chmod 0444 "$failure_receipt"
  fi
  exit "$status"
}
trap record_failure ERR

if [[ ! -e "$HAR_OUTPUT_ROOT/s3_prepared/contract.json" ]]; then
  "$python_bin" scripts/s3_campaign.py prepare \
    --source-root "$HAR_SOURCE_ROOT" \
    --source-manifest "$HAR_SOURCE_MANIFEST" \
    --output "$HAR_OUTPUT_ROOT/s3_prepared"
fi
"$python_bin" scripts/s3_campaign.py validate-prepared \
  --prepared "$HAR_OUTPUT_ROOT/s3_prepared"

for seed in 0 1 2; do
  "$python_bin" scripts/s3_campaign.py train \
    --prepared "$HAR_OUTPUT_ROOT/s3_prepared" \
    --runs "$HAR_OUTPUT_ROOT/s3_runs" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  "$python_bin" scripts/s3_campaign.py cache \
    --prepared "$HAR_OUTPUT_ROOT/s3_prepared" \
    --run "$HAR_OUTPUT_ROOT/s3_runs/seed_$seed" \
    --output "$HAR_OUTPUT_ROOT/s3_cache/s3_seed_$seed.npz" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
done

if [[ ! -e "$HAR_OUTPUT_ROOT/s3_fusion_input/manifest.json" ]]; then
  "$python_bin" scripts/s3_campaign.py fusion-input \
    --prepared "$HAR_OUTPUT_ROOT/s3_prepared" \
    --caches "$HAR_OUTPUT_ROOT/s3_cache" \
    --output "$HAR_OUTPUT_ROOT/s3_fusion_input"
fi

if [[ ! -e "$HAR_OUTPUT_ROOT/s3_fusion_report.json" ]]; then
  node scripts/run_appearance_skeleton_screen.mjs \
    --input "$HAR_OUTPUT_ROOT/s3_fusion_input" \
    --output "$HAR_OUTPUT_ROOT/s3_fusion_report.json"
fi
"$python_bin" scripts/s3_campaign.py validate-fusion-result \
  --input "$HAR_OUTPUT_ROOT/s3_fusion_input" \
  --report "$HAR_OUTPUT_ROOT/s3_fusion_report.json"
"""


class PayloadError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise PayloadError(f"unsafe payload path: {value}")
    return path


def inventory(root: Path) -> dict[str, dict[str, int | str]]:
    return {
        path.relative_to(root).as_posix(): {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "payload_manifest.json"
    }


def validate_payload(root: Path) -> dict:
    if any(path.is_symlink() for path in root.rglob("*")):
        raise PayloadError("payload must not contain symbolic links")
    manifest_path = root / "payload_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if set(manifest) != {"artifact_version", "files"} or manifest["artifact_version"] != 1:
        raise PayloadError("payload manifest schema drifted")
    declared = manifest["files"]
    if not isinstance(declared, dict):
        raise PayloadError("payload manifest files must be an object")
    for name in declared:
        safe_relative(name)
    actual = inventory(root)
    if declared != actual:
        raise PayloadError("payload manifest does not exactly cover the payload")
    for name in actual:
        path = root / name
        lowered_name = name.lower()
        if path.suffix.lower() in (".md", ".markdown") or "readme" in lowered_name:
            raise PayloadError(f"documentation artifact is forbidden: {name}")
        if "protected_final" in lowered_name or "protected-final" in lowered_name:
            raise PayloadError(f"protected-final data is forbidden: {name}")
        if any(subject.lower() in lowered_name for subject in FORBIDDEN_SUBJECTS):
            raise PayloadError(f"forbidden subject path: {name}")
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8").lower()
            if any(word in text for word in FORBIDDEN_WORDS):
                raise PayloadError(f"forbidden packaged terminology in {name}")
            if (
                path.suffix.lower() not in {".py", ".sh", ".mjs"}
                and any(
                    subject.lower() in text for subject in FORBIDDEN_SUBJECTS
                )
            ):
                raise PayloadError(f"forbidden subject data in {name}")
    return manifest


def build(repo: Path, base: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if not base.is_dir():
        raise PayloadError("base campaign payload does not exist")
    shutil.copytree(base, output, symlinks=False)
    required_runtime = (
        "src/har/train.py", "src/har/streams.py", "src/har/evaluate.py"
    )
    missing = [
        relative for relative in required_runtime
        if not (output / relative).is_file()
    ]
    if missing:
        raise PayloadError(f"base campaign runtime is incomplete: {missing}")
    trainer = (output / "src/har/train.py").read_text(encoding="utf-8")
    if any(option not in trainer for option in (
        "--device", "--min-epochs", "--early-stopping-patience", "--save-state",
    )):
        raise PayloadError("base campaign trainer lacks the S3 resume contract")
    old_manifest = output / "payload_manifest.json"
    if old_manifest.exists():
        old_manifest.unlink()
    for relative in ADDED_FILES:
        source = repo / relative
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    runner = output / "run_s3_campaign.sh"
    runner.write_text(RUNNER)
    os.chmod(runner, 0o755)
    manifest = {"artifact_version": 1, "files": inventory(output)}
    old_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    validate_payload(output)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", type=Path)
    args = parser.parse_args()
    if args.validate is None and (args.base is None or args.output is None):
        parser.error("--base and --output are required unless --validate is used")
    return args


def main() -> None:
    args = parse_args()
    if args.validate is not None:
        validate_payload(args.validate)
    else:
        build(args.repo, args.base, args.output)


if __name__ == "__main__":
    main()
