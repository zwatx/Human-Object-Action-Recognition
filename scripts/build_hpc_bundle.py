#!/usr/bin/env python3
"""Build the upload-ready code and sealed development-data bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed_xsubject_phase16"
DEFAULT_OUT = ROOT / "HAR_HPC_TRAINING_2026-07-22.zip"
FINAL_SUBJECTS = {"P02", "P05", "P06", "P07"}
SELECTION_SUBJECTS = {"P15", "P16"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phase32_payload_files(data: Path) -> list[Path]:
    names = (
        "train.npz",
        "classes.json",
        "parents.json",
        "verb_groups.json",
        "sequence_index.json",
        "phase16_config.json",
    )
    files = [data / name for name in names]
    files.extend(
        sorted(
            path
            for subject in SELECTION_SUBJECTS
            for path in (data / "streams").glob(f"{subject}_*.npz")
        )
    )
    missing = [path for path in files[: len(names)] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Phase 32 data is incomplete: {missing}")
    if not files[len(names) :]:
        raise FileNotFoundError("selection stream files are missing")
    if any(path.stem[:3] in FINAL_SUBJECTS for path in files):
        raise ValueError("protected-final data must not enter the HPC payload")
    return files


def _payload_relative(data: Path, path: Path) -> Path:
    relative = path.relative_to(data)
    if relative.name == "phase16_config.json":
        return relative.with_name("data_config.json")
    return relative


def payload_manifest(data: Path, files: list[Path]) -> dict:
    return {
        "artifact_version": 1,
        "experiment": "clean_streaming_baseline",
        "source": "processed_xsubject",
        "protected_final_arrays_included": False,
        "protected_final_media_included": False,
        "selection_streams_included_for_one_shot_evaluation": True,
        "files": [
            {
                "path": _payload_relative(data, path).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        ],
    }


_PACKAGED_SCRIPT_NAMES = {
    "check_cuda_environment.py": "check_cuda_environment.py",
    "hpc_phase32.py": "training_runner.py",
    "phase16_embed_updates.py": "cache_embeddings.py",
    "phase16_train_tcn.py": "train_temporal.py",
    "phase16_eval_tcn.py": "evaluate_temporal.py",
    "check_phase32_gate.py": "check_training_gate.py",
}

_TEXT_REPLACEMENTS = (
    ("Run registered Phase 32 training", "Run complete training"),
    ("scripts/phase16_embed_updates.py", "scripts/cache_embeddings.py"),
    ("scripts/phase16_train_tcn.py", "scripts/train_temporal.py"),
    ("scripts/phase16_eval_tcn.py", "scripts/evaluate_temporal.py"),
    ("scripts/check_phase32_gate.py", "scripts/check_training_gate.py"),
    ("scripts/hpc_phase32.py", "scripts/training_runner.py"),
    ("hpc_phase32.py", "training_runner.py"),
    ("run_phase32_direct.sh", "run_training.sh"),
    ("phase16_config.json", "data_config.json"),
    ("phase32_clean_streaming_baseline", "clean_streaming_baseline"),
    ("phase32_stride15", "training_stride15"),
    ("processed_xsubject_phase16", "processed_xsubject"),
    ("PHASE32", "TRAINING"),
    ("Phase 32", "training"),
    ("phase32", "training"),
    ("PHASE16", "REGISTERED"),
    ("Phase 16", "registered"),
    ("phase16", "registered"),
)


def _sanitize_packaged_text(value: str) -> str:
    for old, new in _TEXT_REPLACEMENTS:
        value = value.replace(old, new)
    return re.sub("phase", "stage", value, flags=re.IGNORECASE)


def _copy_sanitized(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(_sanitize_packaged_text(source.read_text()))


def _copy_repository(destination: Path) -> None:
    source_root = ROOT / "src" / "har"
    destination_root = destination / "src" / "har"
    for source in sorted(source_root.glob("*.py")):
        _copy_sanitized(source, destination_root / source.name)
    for source_name, destination_name in _PACKAGED_SCRIPT_NAMES.items():
        _copy_sanitized(
            ROOT / "scripts" / source_name,
            destination / "scripts" / destination_name,
        )


def _build_data_payload(source_data: Path, destination: Path) -> dict:
    files = phase32_payload_files(source_data)
    manifest = payload_manifest(source_data, files)
    with tempfile.TemporaryDirectory() as temporary:
        manifest_path = Path(temporary) / "payload_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        with tarfile.open(destination, "w:gz") as archive:
            prefix = Path("har") / "training_stride15"
            for path in files:
                relative = _payload_relative(source_data, path)
                archive.add(path, arcname=(prefix / relative).as_posix())
            archive.add(manifest_path, arcname=(prefix / "payload_manifest.json").as_posix())
    return manifest


def _bundle_manifest(staging: Path, payload_manifest_value: dict) -> dict:
    files = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name != "BUNDLE_MANIFEST.json":
            files.append(
                {
                    "path": path.relative_to(staging).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return {
        "artifact_version": 1,
        "bundle": "HAR_HPC_TRAINING_2026-07-22",
        "entry_notebook": "/lustre/nvwulf/home/fangao/zach/main.ipynb",
        "project_root": "/lustre/nvwulf/home/fangao/zach/har_hpc",
        "data_root": "/lustre/nvwulf/scratch/fangao/har/training_stride15",
        "training_seeds": [0, 1, 2],
        "training_epochs_per_stage": 60,
        "target_gpu": "NVIDIA B40",
        "scheduler_required": False,
        "protected_final_included": False,
        "payload": payload_manifest_value,
        "files": files,
    }


def _validate_staging(staging: Path) -> None:
    text_suffixes = {".ipynb", ".json", ".py", ".sh", ".txt"}
    for path in staging.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(staging).as_posix()
        if path.suffix.lower() == ".md":
            raise ValueError(f"Markdown file entered bundle: {relative}")
        if "phase" in relative.lower():
            raise ValueError(f"numbered-stage reference entered bundle path: {relative}")
        if "smoke" in relative.lower():
            raise ValueError(f"smoke artifact entered bundle path: {relative}")
        if path.suffix.lower() in text_suffixes:
            text = path.read_text().lower()
            if "phase" in text:
                raise ValueError(f"numbered-stage reference entered bundle text: {relative}")
            if "smoke" in text:
                raise ValueError(f"smoke reference entered bundle text: {relative}")


def build_bundle(source_data: Path, output: Path) -> Path:
    source_data = source_data.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing bundle: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary) / "bundle"
        project = staging / "har_hpc"
        repo = project / "repo"
        staging.mkdir()
        _copy_repository(repo)
        _copy_sanitized(ROOT / "hpc" / "main.ipynb", staging / "main.ipynb")
        for source_name, destination_name in (
            ("requirements-hpc.txt", "requirements-hpc.txt"),
            ("run_phase32_direct.sh", "run_training.sh"),
            ("setup_environment.sh", "setup_environment.sh"),
        ):
            _copy_sanitized(
                ROOT / "hpc" / source_name,
                project / destination_name,
            )
        payload = project / "data_payload.tar.gz"
        payload_manifest_value = _build_data_payload(source_data, payload)
        manifest = _bundle_manifest(staging, payload_manifest_value)
        (project / "BUNDLE_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        _validate_staging(staging)
        with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
            for path in sorted(staging.rglob("*")):
                if not path.is_file():
                    continue
                compression = (
                    zipfile.ZIP_STORED
                    if path.name == "data_payload.tar.gz"
                    else zipfile.ZIP_DEFLATED
                )
                archive.write(
                    path,
                    path.relative_to(staging).as_posix(),
                    compress_type=compression,
                )
    print(f"wrote {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_bundle(args.data, args.out)


if __name__ == "__main__":
    main()
