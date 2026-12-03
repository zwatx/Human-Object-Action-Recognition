#!/usr/bin/env python3
"""Build and verify the upload-ready resumable B40 campaign archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = {
    10: ROOT / "data" / "processed_xsubject_campaign_stride10",
    5: ROOT / "data" / "processed_xsubject_campaign_stride5",
}
DEFAULT_REFERENCE = ROOT / "outputs" / "b40_campaign_reference" / "reference"
DEFAULT_OBJECT = ROOT / "docs" / "phase38_visibility_audit" / "object_detector_screen.json"
DEFAULT_S3_DATA = ROOT / "data" / "processed_xsubject_phase16"
DEFAULT_APPEARANCE = ROOT / "data" / "appearance_skeleton_screen_input_v1"
DEFAULT_OUT = ROOT / "HAR_B40_CAMPAIGN_2026-07-22.zip"
CLOSED_SUBJECTS = {"P02", "P05", "P06", "P07"}
CALIBRATION_SUBJECTS = {"P13", "P14"}
WINNER_ONLY_SUBJECTS = {"P15", "P16"}
STRIDES = (10, 5)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def _subject(recording: object) -> str:
    return str(recording)[:3]


def _redacted_index(source: Path, stride: int) -> tuple[dict, list[dict]]:
    index = json.loads((source / "sequence_index.json").read_text())
    train = index.get("splits", {}).get("train")
    if not isinstance(train, list) or not train:
        raise ValueError(f"stride-{stride} sequence index lacks training streams")
    retained = [
        row
        for row in train
        if _subject(row.get("recording")) not in CLOSED_SUBJECTS | WINNER_ONLY_SUBJECTS
    ]
    subjects = {_subject(row.get("recording")) for row in retained}
    if subjects & CLOSED_SUBJECTS:
        raise ValueError(f"stride-{stride} training split contains closed subjects")
    if not CALIBRATION_SUBJECTS <= subjects:
        raise ValueError(f"stride-{stride} payload lacks calibration subjects")
    redacted_rows = []
    cursor = 0
    for row in retained:
        start = int(row["start"])
        stop = int(row["stop"])
        if stop <= start:
            raise ValueError(f"stride-{stride} sequence row is empty")
        redacted_rows.append(
            {**row, "start": cursor, "stop": cursor + stop - start}
        )
        cursor += stop - start
    return {
        **{key: value for key, value in index.items() if key != "splits"},
        "protected_final_redacted": True,
        "splits": {"train": redacted_rows, "val": []},
    }, retained


def _redacted_train_bytes(source: Path, retained: list[dict], stride: int) -> bytes:
    with np.load(source / "train.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    lengths = {
        len(value)
        for value in arrays.values()
        if value.ndim > 0
    }
    if len(lengths) != 1:
        raise ValueError(f"stride-{stride} training arrays are misaligned")
    source_rows = next(iter(lengths))
    slices = []
    for row in retained:
        start = int(row["start"])
        stop = int(row["stop"])
        if start < 0 or stop > source_rows or stop <= start:
            raise ValueError(f"stride-{stride} sequence slice is invalid")
        slices.append(slice(start, stop))
    redacted = {
        key: (
            value
            if value.ndim == 0
            else np.concatenate([value[segment] for segment in slices], axis=0)
        )
        for key, value in arrays.items()
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **redacted)
    return buffer.getvalue()


def _grid_records(source: Path, stride: int) -> tuple[dict[str, bytes | Path], dict]:
    config = json.loads((source / "phase16_config.json").read_text())
    if config.get("window") != 45 or config.get("stride") != stride:
        raise ValueError(f"stride-{stride} dataset does not use the registered 45-frame grid")
    index, retained = _redacted_index(source, stride)
    records: dict[str, bytes | Path] = {
        "train.npz": _redacted_train_bytes(source, retained, stride),
        "classes.json": source / "classes.json",
        "parents.json": source / "parents.json",
        "verb_groups.json": source / "verb_groups.json",
        "data_config.json": _json_bytes(config),
        "sequence_index.json": _json_bytes(index),
    }
    for row in index["splits"]["train"]:
        relative = Path(str(row.get("stream", "")))
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("streams",):
            raise ValueError(f"unsafe stream path in stride-{stride} index: {relative}")
        path = source / relative
        if not path.is_file() or _subject(path.stem) in CLOSED_SUBJECTS:
            raise ValueError(f"missing or closed stream in stride-{stride} payload: {relative}")
        records[relative.as_posix()] = path
    manifest_rows = []
    for relative, value in sorted(records.items()):
        if isinstance(value, Path):
            size = value.stat().st_size
            digest = sha256_file(value)
        else:
            size = len(value)
            digest = hashlib.sha256(value).hexdigest()
        manifest_rows.append({"path": relative, "bytes": size, "sha256": digest})
    manifest = {
        "artifact_version": 1,
        "kind": "har_campaign_dataset",
        "window_frames": 45,
        "stride": stride,
        "protected_final_arrays_included": False,
        "protected_final_streams_included": False,
        "winner_only_streams_included": False,
        "files": manifest_rows,
    }
    records["payload_manifest.json"] = _json_bytes(manifest)
    return records, manifest


def build_data_payload(data: dict[int, Path], destination: Path) -> dict:
    manifests = {}
    with tarfile.open(destination, "w:gz") as archive:
        for stride in STRIDES:
            records, manifest = _grid_records(data[stride].resolve(), stride)
            manifests[str(stride)] = manifest
            prefix = Path(f"campaign_stride{stride}")
            for relative, value in sorted(records.items()):
                arcname = (prefix / relative).as_posix()
                if isinstance(value, Path):
                    archive.add(value, arcname=arcname, recursive=False)
                else:
                    info = tarfile.TarInfo(arcname)
                    info.size = len(value)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(value))
    return manifests


PACKAGED_SCRIPTS = {
    "phase16_train_tcn.py": "train_temporal.py",
    "phase16_eval_tcn.py": "evaluate_temporal.py",
    "check_cuda_environment.py": "check_cuda_environment.py",
    "s3_campaign.py": "s3_campaign.py",
    "run_appearance_skeleton_screen.mjs": "run_appearance_skeleton_screen.mjs",
}
TEXT_REPLACEMENTS = (
    ("scripts/phase16_embed_updates.py", "scripts/cache_embeddings.py"),
    ("scripts/phase16_train_tcn.py", "scripts/train_temporal.py"),
    ("scripts/phase16_eval_tcn.py", "scripts/evaluate_temporal.py"),
    ("phase16_config.json", "data_config.json"),
    ("processed_xsubject_phase16", "processed_xsubject"),
)


def sanitize_text(value: str) -> str:
    for old, new in TEXT_REPLACEMENTS:
        value = value.replace(old, new)
    return re.sub("phase", "stage", value, flags=re.IGNORECASE)


def copy_sanitized(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(sanitize_text(source.read_text()))


def copy_repository(destination: Path) -> None:
    for source in sorted((ROOT / "src" / "har").glob("*.py")):
        copy_sanitized(source, destination / "src" / "har" / source.name)
    for source_name, destination_name in PACKAGED_SCRIPTS.items():
        copy_sanitized(
            ROOT / "scripts" / source_name,
            destination / "scripts" / destination_name,
        )
    copy_sanitized(ROOT / "hpc" / "requirements-campaign.txt", destination / "requirements.txt")


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def build_s3_data_payload(
    skeleton_data: Path, appearance_data: Path, destination: Path
) -> dict:
    appearance_manifest = json.loads(
        (appearance_data / "manifest.json").read_text()
    )
    if (
        appearance_manifest.get("rows") != 20246
        or appearance_manifest.get("appearance_dimensions") != 64
        or appearance_manifest.get("provenance", {}).get(
            "protected_final_arrays_opened"
        ) is not False
        or appearance_manifest.get("provenance", {}).get(
            "protected_final_media_opened"
        ) is not False
    ):
        raise ValueError("localized appearance payload contract drifted")
    for name, digest in appearance_manifest.get("receipts", {}).items():
        if sha256_file(appearance_data / name) != digest:
            raise ValueError(f"localized appearance receipt drifted: {name}")

    rows = appearance_manifest["rows"]
    appearance = np.fromfile(
        appearance_data / "appearance_features.f32", dtype="<f4"
    ).reshape(rows, 64)
    boundary = np.fromfile(
        appearance_data / "boundary_probabilities.f32", dtype="<f4"
    )
    availability = np.fromfile(
        appearance_data / "availability.u8", dtype="u1"
    )
    fresh = np.fromfile(appearance_data / "fresh.u8", dtype="u1")
    labels = np.fromfile(appearance_data / "labels.i32", dtype="<i4")

    sequence_index = json.loads(
        (skeleton_data / "sequence_index.json").read_text()
    )
    index_rows = {
        row["recording"]: row
        for row in sequence_index.get("splits", {}).get("train", [])
    }
    with np.load(skeleton_data / "train.npz", allow_pickle=False) as source:
        skeletons = source["X"]
        skeleton_labels = source["y"]

        payload_records: dict[str, bytes] = {}
        manifest_rows = []
        for appearance_row in appearance_manifest["recordings"]:
            recording = appearance_row["recording"]
            source_row = index_rows.get(recording)
            if source_row is None:
                raise ValueError(f"missing stride-15 skeleton recording: {recording}")
            source_slice = slice(source_row["start"], source_row["stop"])
            appearance_slice = slice(
                appearance_row["start"], appearance_row["stop"]
            )
            if source_row["stop"] - source_row["start"] != (
                appearance_row["stop"] - appearance_row["start"]
            ):
                raise ValueError(f"row-count drift for {recording}")
            if not np.array_equal(
                skeleton_labels[source_slice], labels[appearance_slice]
            ):
                raise ValueError(f"label alignment drift for {recording}")
            content = _npz_bytes(
                X=skeletons[source_slice],
                y=skeleton_labels[source_slice],
                appearance=appearance[appearance_slice],
                boundary=boundary[appearance_slice],
                availability=availability[appearance_slice],
                fresh=fresh[appearance_slice],
            )
            relative = f"recordings/{recording}.npz"
            payload_records[relative] = content
            stream_source = skeleton_data / source_row["stream"]
            stream_content = stream_source.read_bytes()
            stream_relative = f"streams/{recording}.npz"
            payload_records[stream_relative] = stream_content
            manifest_rows.append(
                {
                    "recording": recording,
                    "path": relative,
                    "size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "stream_path": stream_relative,
                    "stream_size": len(stream_content),
                    "stream_sha256": hashlib.sha256(stream_content).hexdigest(),
                }
            )

    for name in ("parents", "classes", "verb_groups"):
        content = (skeleton_data / f"{name}.json").read_bytes()
        payload_records[f"{name}.json"] = content

    source_manifest = {
        "artifact_version": 1,
        "stride_frames": 15,
        "appearance_contract": "causal_localized_cls_same_update",
        "recordings": manifest_rows,
    }
    for name in ("parents", "classes", "verb_groups"):
        content = payload_records[f"{name}.json"]
        source_manifest[name] = {
            "path": f"{name}.json",
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    manifest_bytes = _json_bytes(source_manifest)
    payload_records["manifest.json"] = manifest_bytes

    with tarfile.open(destination, "w:gz") as archive:
        for relative, content in sorted(payload_records.items()):
            info = tarfile.TarInfo(relative)
            info.size = len(content)
            info.mode = 0o444
            archive.addfile(info, io.BytesIO(content))
    return {
        "artifact_version": 1,
        "kind": "true_s3_source",
        "rows": rows,
        "recordings": len(manifest_rows),
        "protected_final_included": False,
        "sha256": sha256_file(destination),
    }


def bundle_manifest(staging: Path, payloads: dict) -> dict:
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
        "bundle": "HAR_B40_CAMPAIGN_2026-07-22",
        "entry_notebook": "main.ipynb",
        "project_root": "har_hpc",
        "data_roots": {
            "true_s3": "/lustre/nvwulf/scratch/fangao/har/true_s3",
        },
        "target_gpu": "NVIDIA B40",
        "endpoint_runs": 3,
        "temporal_runs": 3,
        "s3_run_matrix": {
            "joint_bone_velocity_training_runs": 3,
            "causal_temporal_training_runs": 3,
            "fusion_seeds": 3,
            "conditions_per_seed": 6,
            "protected_final_evaluations": 0,
        },
        "resource_assumptions": {
            "gpu": "one NVIDIA B40-compatible CUDA device",
            "minimum_gpu_memory_gb": 24,
            "cpu_cores": 16,
            "ram_gb": 64,
            "scratch_gb": 50,
            "wall_time_hours": 12,
        },
        "s3_output_contract": [
            "output/prepared/contract.json",
            "output/endpoint/seed_0",
            "output/endpoint/seed_1",
            "output/endpoint/seed_2",
            "output/temporal/seed_0",
            "output/temporal/seed_1",
            "output/temporal/seed_2",
            "output/freezes/seed_0.json",
            "output/freezes/seed_1.json",
            "output/freezes/seed_2.json",
            "output/calibration/seed_0.json",
            "output/calibration/seed_1.json",
            "output/calibration/seed_2.json",
            "output/baseline_gate.json",
            "output/campaign_summary.json",
            "s3_results.zip",
        ],
        "protected_final_included": False,
        "winner_only_subjects_claimed": False,
        "object_review_evidence_included": False,
        "object_detector_cache_included": False,
        "payloads": payloads,
        "files": files,
    }


def validate_staging(staging: Path) -> None:
    text_suffixes = {".ipynb", ".json", ".py", ".sh", ".txt"}
    for path in staging.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(staging).as_posix()
        if path.suffix.lower() == ".md":
            raise ValueError(f"Markdown file entered bundle: {relative}")
        if "phase" in relative.lower() or "smoke" in relative.lower():
            raise ValueError(f"forbidden packaging term entered path: {relative}")
        if path.suffix.lower() in text_suffixes:
            text = path.read_text().lower()
            if "phase" in text or "smoke" in text:
                raise ValueError(f"forbidden packaging term entered text: {relative}")
    notebook = json.loads((staging / "main.ipynb").read_text())
    source = "".join(
        line
        for cell in notebook.get("cells", [])
        for line in cell.get("source", [])
    )
    for required in (
        "har_hpc", "setup_environment.sh", "run_s3_campaign.sh",
        "s3_results.zip",
    ):
        if required not in source:
            raise ValueError(f"notebook does not resolve packaged path: {required}")


def validate_data_payload(path: Path) -> None:
    with tarfile.open(path, "r:gz") as archive:
        names = {member.name for member in archive.getmembers()}
        for member in archive.getmembers():
            relative = Path(member.name)
            if member.issym() or member.islnk() or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe data member: {member.name}")
            if any(
                subject in member.name
                for subject in CLOSED_SUBJECTS | WINNER_ONLY_SUBJECTS
            ):
                raise ValueError(f"protected subject entered data payload: {member.name}")
        for stride in STRIDES:
            prefix = f"campaign_stride{stride}"
            required = {
                f"{prefix}/train.npz",
                f"{prefix}/data_config.json",
                f"{prefix}/sequence_index.json",
                f"{prefix}/payload_manifest.json",
            }
            if not required <= names:
                raise ValueError(f"stride-{stride} payload is incomplete")
            if f"{prefix}/val.npz" in names:
                raise ValueError(f"stride-{stride} payload contains protected-final arrays")
            index_file = archive.extractfile(f"{prefix}/sequence_index.json")
            if index_file is None:
                raise ValueError(f"stride-{stride} sequence index cannot be read")
            index = json.load(index_file)
            if index.get("protected_final_redacted") is not True or index["splits"].get("val") != []:
                raise ValueError(f"stride-{stride} protected-final index was not redacted")
            subjects = {
                _subject(row.get("recording"))
                for row in index["splits"].get("train", [])
            }
            if subjects & (CLOSED_SUBJECTS | WINNER_ONLY_SUBJECTS):
                raise ValueError(f"stride-{stride} protected-final rows were not redacted")
            train_file = archive.extractfile(f"{prefix}/train.npz")
            if train_file is None:
                raise ValueError(f"stride-{stride} training arrays cannot be read")
            with np.load(io.BytesIO(train_file.read()), allow_pickle=False) as arrays:
                row_counts = {
                    len(arrays[key])
                    for key in arrays.files
                    if arrays[key].ndim > 0
                }
            expected_rows = max(
                (int(row["stop"]) for row in index["splits"].get("train", [])),
                default=0,
            )
            if row_counts != {expected_rows}:
                raise ValueError(f"stride-{stride} redacted arrays do not match the index")


def validate_s3_data_payload(path: Path) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for member in members.values():
            relative = Path(member.name)
            if (
                not member.isfile()
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError(f"unsafe S3 data member: {member.name}")
        manifest_file = archive.extractfile("manifest.json")
        if manifest_file is None:
            raise ValueError("S3 data manifest cannot be read")
        manifest = json.load(manifest_file)
        rows = manifest.get("recordings")
        if (
            manifest.get("stride_frames") != 15
            or manifest.get("appearance_contract")
            != "causal_localized_cls_same_update"
            or not isinstance(rows, list)
            or len(rows) != 25
        ):
            raise ValueError("S3 data manifest contract drifted")
        for row in rows:
            recording = row.get("recording", "")
            relative = row.get("path", "")
            if _subject(recording) in CLOSED_SUBJECTS | WINNER_ONLY_SUBJECTS:
                raise ValueError(f"closed subject entered S3 payload: {recording}")
            member = members.get(relative)
            source = archive.extractfile(member) if member is not None else None
            if source is None:
                raise ValueError(f"S3 recording payload is missing: {recording}")
            content = source.read()
            if (
                len(content) != row.get("size")
                or hashlib.sha256(content).hexdigest() != row.get("sha256")
            ):
                raise ValueError(f"S3 recording receipt drifted: {recording}")
            stream_member = members.get(row.get("stream_path", ""))
            stream = (
                archive.extractfile(stream_member)
                if stream_member is not None
                else None
            )
            if stream is None:
                raise ValueError(f"S3 source stream is missing: {recording}")
            stream_content = stream.read()
            if (
                len(stream_content) != row.get("stream_size")
                or hashlib.sha256(stream_content).hexdigest()
                != row.get("stream_sha256")
            ):
                raise ValueError(f"S3 source stream receipt drifted: {recording}")


def validate_clean_extract(archive_path: Path) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                relative = Path(info.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"unsafe zip member: {info.filename}")
            archive.extractall(root)
        manifest = json.loads((root / "har_hpc" / "BUNDLE_MANIFEST.json").read_text())
        for record in manifest["files"]:
            path = root / record["path"]
            if (
                not path.is_file()
                or path.stat().st_size != record["bytes"]
                or sha256_file(path) != record["sha256"]
            ):
                raise ValueError(f"clean-extracted file drifted: {record['path']}")
        validate_staging(root)
        validate_s3_data_payload(root / "har_hpc" / "s3_data_payload.tar.gz")


def write_object_evidence(object_result: Path, destination: Path) -> None:
    """Package linked review evidence while retaining the stopped decision."""

    annotation_source = object_result.parent / "visibility_annotations.model_assisted.json"
    gate_source = object_result.parent / "visibility_gate.json"
    if not annotation_source.is_file() or not gate_source.is_file():
        raise FileNotFoundError("object review evidence is incomplete")
    destination.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(sanitize_text(annotation_source.read_text()))
    annotation_bytes = _json_bytes(annotations)
    (destination / "annotations.json").write_bytes(annotation_bytes)
    gate = json.loads(sanitize_text(gate_source.read_text()))
    gate["annotation_sha256"] = hashlib.sha256(annotation_bytes).hexdigest()
    gate_bytes = _json_bytes(gate)
    (destination / "visibility_gate.json").write_bytes(gate_bytes)
    screen = json.loads(sanitize_text(object_result.read_text()))
    screen["visibility_gate_sha256"] = hashlib.sha256(gate_bytes).hexdigest()
    (destination / "detector_screen.json").write_bytes(_json_bytes(screen))


def build_bundle(
    data: dict[int, Path],
    reference: Path,
    object_result: Path,
    s3_data: Path,
    appearance_data: Path,
    output: Path,
) -> Path:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing bundle: {output}")
    reports = [reference / f"seed{seed}.json" for seed in range(3)]
    if any(not path.is_file() for path in reports):
        raise FileNotFoundError("all dense-joint calibration reports are required")
    for seed, path in enumerate(reports):
        value = json.loads(path.read_text())
        if (
            value.get("seed") != seed
            or value.get("subjects") != ["P13", "P14"]
            or value.get("protected_final_opened") is not False
            or value.get("evaluation_role") != "calibration"
        ):
            raise ValueError("dense-joint calibration reference drifted")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary) / "bundle"
        project = staging / "har_hpc"
        repo = project / "repo"
        staging.mkdir()
        copy_repository(repo)
        copy_sanitized(ROOT / "hpc" / "campaign_main.ipynb", staging / "main.ipynb")
        copy_sanitized(ROOT / "hpc" / "setup_campaign_environment.sh", project / "setup_environment.sh")
        copy_sanitized(
            ROOT / "hpc" / "run_s3_campaign.sh",
            project / "run_s3_campaign.sh",
        )
        copy_sanitized(
            ROOT / "hpc" / "extract_s3_data.py",
            project / "extract_s3_data.py",
        )
        copy_sanitized(
            ROOT / "hpc" / "collect_s3_results.py",
            project / "collect_s3_results.py",
        )
        for seed, source in enumerate(reports):
            copy_sanitized(source, project / "reference" / f"seed{seed}.json")
        payloads = {
            "s3": build_s3_data_payload(
                s3_data,
                appearance_data,
                project / "s3_data_payload.tar.gz",
            )
        }
        manifest = bundle_manifest(staging, payloads)
        (project / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        validate_staging(staging)
        validate_s3_data_payload(project / "s3_data_payload.tar.gz")
        with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    archive.write(
                        path,
                        path.relative_to(staging).as_posix(),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
    validate_clean_extract(output)
    print(f"wrote and verified {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-stride10", type=Path, default=DEFAULT_DATA[10])
    parser.add_argument("--data-stride5", type=Path, default=DEFAULT_DATA[5])
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--object-result", type=Path, default=DEFAULT_OBJECT)
    parser.add_argument("--s3-data", type=Path, default=DEFAULT_S3_DATA)
    parser.add_argument("--appearance-data", type=Path, default=DEFAULT_APPEARANCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_bundle(
        {10: args.data_stride10, 5: args.data_stride5},
        args.reference,
        args.object_result,
        args.s3_data,
        args.appearance_data,
        args.out,
    )


if __name__ == "__main__":
    main()
