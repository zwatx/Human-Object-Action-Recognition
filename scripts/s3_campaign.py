#!/usr/bin/env python3
"""Prepare, run, and cache the clean three-stream InHARD campaign lane."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN
from har.evaluate import batched_forward, load_model
from har.streams import build_streams


SEEDS = (0, 1, 2)
FIT_RECORDINGS = (
    "P01_R01", "P01_R02", "P01_R03",
    "P03_R01", "P03_R03", "P03_R04",
    "P04_R01", "P04_R02",
    "P08_R01", "P08_R02", "P08_R03", "P08_R04",
    "P09_R01", "P09_R02", "P09_R03",
    "P10_R01", "P10_R02", "P10_R03",
    "P11_R01", "P11_R02",
    "P12_R01", "P12_R02",
)
CALIBRATION_RECORDINGS = ("P13_R02", "P14_R01", "P14_R02")
CHECKPOINT_RECORDINGS = (
    "P01_R03", "P03_R04", "P04_R02", "P08_R04",
    "P09_R03", "P10_R03", "P11_R02", "P12_R02",
)
FORBIDDEN_SUBJECTS = tuple(
    f"P{index:02d}" for index in (2, 5, 6, 7, 15, 16)
)
ARRAY_KEYS = ("X", "y", "appearance", "boundary", "availability", "fresh")
TARGET_CLASSES = (2, 3, 8, 9)
TARGET_FAMILIES = {"take": [2, 8], "put_down": [3, 9]}
FIT_SUBJECTS = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
CALIBRATION_SUBJECTS = ("P13", "P14")
FUSION_CONDITIONS = {
    "skeleton_only",
    "appearance_only",
    "fused",
    "within_recording_appearance_shuffle",
    "wrong_object",
    "forced_missing",
}
FUSION_CHECKS = {
    "target_macro_f1_at_least_plus_0_05",
    "confusion_reduction_at_least_20_percent_each_family",
    "nonnegative_target_macro_f1_delta_each_evaluation_subject",
    "global_macro_f1_no_worse_than_minus_0_02",
    "edit_no_worse_than_minus_2",
    "ordered_fused_strictly_beats_within_recording_appearance_shuffle",
    "ordered_fused_strictly_beats_wrong_object",
    "exact_missing_fallback",
}
FUSION_METRICS = {
    "frame_accuracy",
    "global_macro_f1",
    "f1_at_50",
    "edit",
    "background_false_positive_rate",
    "latency_proxy_seconds",
    "target_macro_f1",
    "target_per_class",
    "per_subject_target_macro_f1",
}
FUSION_RECIPE = {
    "appearanceEpochs": 240,
    "appearanceLearningRate": 0.12,
    "appearanceL2": 1e-4,
    "gateEpochs": 160,
    "gateLearningRate": 0.08,
    "gateL2": 1e-3,
    "decoderSustain": 2,
    "decoderBoundaryThreshold": 0.5,
    "decoderRefractory": 1,
}
BASELINE_CHECKS = {
    "global_macro_f1_within_minus_0_01",
    "f1_at_50_nonnegative_delta",
    "edit_within_minus_1",
    "background_false_positive_rate_within_plus_0_02",
    "P13_target_macro_f1_nonnegative_delta",
    "P14_target_macro_f1_nonnegative_delta",
}


class ContractError(ValueError):
    pass


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recording_subject(recording: str) -> str:
    return recording[:3]


def validate_source_manifest(root: Path, manifest: dict) -> dict[str, Path]:
    if manifest.get("stride_frames") != 15:
        raise ContractError("source manifest must declare stride_frames 15")
    if manifest.get("appearance_contract") != "causal_localized_cls_same_update":
        raise ContractError("source manifest appearance contract drifted")
    expected = [*FIT_RECORDINGS, *CALIBRATION_RECORDINGS]
    rows = manifest.get("recordings")
    if not isinstance(rows, list) or [row.get("recording") for row in rows] != expected:
        raise ContractError("source manifest recording allowlist or order drifted")
    resolved = {}
    for row in rows:
        if set(row) != {
            "recording", "path", "size", "sha256",
            "stream_path", "stream_size", "stream_sha256",
        }:
            raise ContractError("source manifest recording fields drifted")
        recording = row["recording"]
        if recording_subject(recording) in FORBIDDEN_SUBJECTS:
            raise ContractError(f"forbidden subject in source manifest: {recording}")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError(f"unsafe recording path: {relative}")
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ContractError(f"recording path escapes source root: {relative}")
        stat = path.stat()
        if stat.st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise ContractError(f"recording receipt drifted: {recording}")
        stream_relative = Path(row["stream_path"])
        if stream_relative.is_absolute() or ".." in stream_relative.parts:
            raise ContractError(f"unsafe source stream path: {stream_relative}")
        stream = (root / stream_relative).resolve()
        if (
            not stream.is_relative_to(root.resolve())
            or stream.stat().st_size != row["stream_size"]
            or sha256_file(stream) != row["stream_sha256"]
        ):
            raise ContractError(f"source stream receipt drifted: {recording}")
        resolved[recording] = path
    return resolved


def load_recording(path: Path, recording: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != set(ARRAY_KEYS):
            raise ContractError(f"{recording} array fields drifted")
        arrays = {key: source[key] for key in ARRAY_KEYS}
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
        raise ContractError(f"{recording} arrays are empty or misaligned")
    if arrays["X"].ndim != 4 or arrays["X"].shape[1] != 3:
        raise ContractError(f"{recording} skeletons must have (N,3,T,V) shape")
    return arrays


def _concatenate(
    recordings: tuple[str, ...], paths: dict[str, Path]
) -> tuple[dict[str, np.ndarray], list[dict]]:
    collected = {key: [] for key in ARRAY_KEYS}
    slices = []
    cursor = 0
    for recording in recordings:
        arrays = load_recording(paths[recording], recording)
        count = len(arrays["y"])
        slices.append(
            {
                "recording": recording,
                "subject": recording_subject(recording),
                "start": cursor,
                "stop": cursor + count,
            }
        )
        cursor += count
        for key in ARRAY_KEYS:
            collected[key].append(arrays[key])
    return (
        {key: np.concatenate(values, axis=0) for key, values in collected.items()},
        slices,
    )


def write_once_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to replace immutable artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.chmod(temporary, 0o444)
    temporary.replace(path)


def prepare(source_root: Path, source_manifest: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to replace immutable artifact {output}")
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    manifest = json.loads(source_manifest.read_text())
    paths = validate_source_manifest(source_root, manifest)
    checkpoint = frozenset(CHECKPOINT_RECORDINGS)
    fit_train = tuple(row for row in FIT_RECORDINGS if row not in checkpoint)
    if checkpoint - set(FIT_RECORDINGS) or not fit_train:
        raise ContractError("fit-internal checkpoint split is invalid")
    train_arrays, train_slices = _concatenate(fit_train, paths)
    checkpoint_arrays, checkpoint_slices = _concatenate(
        CHECKPOINT_RECORDINGS, paths
    )
    calibration_arrays, calibration_slices = _concatenate(
        CALIBRATION_RECORDINGS, paths
    )
    screen_arrays, screen_slices = _concatenate(
        (*FIT_RECORDINGS, *CALIBRATION_RECORDINGS), paths
    )
    partial.mkdir(parents=True)
    training = partial / "training"
    training.mkdir()
    write_once_npz(training / "train.npz", {
        "X": train_arrays["X"], "y": train_arrays["y"],
        "boundary": train_arrays["boundary"],
    })
    write_once_npz(training / "val.npz", {
        "X": checkpoint_arrays["X"], "y": checkpoint_arrays["y"],
        "boundary": checkpoint_arrays["boundary"],
    })
    write_once_npz(partial / "calibration.npz", calibration_arrays)
    write_once_npz(partial / "screen.npz", screen_arrays)
    source_data = partial / "source_data"
    (source_data / "streams").mkdir(parents=True)
    for name in ("parents", "classes", "verb_groups"):
        row = manifest.get(name)
        if not isinstance(row, dict) or set(row) != {"path", "size", "sha256"}:
            raise ContractError(f"{name} manifest fields drifted")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError(f"unsafe {name} path")
        source = (source_root / relative).resolve()
        if not source.is_relative_to(source_root.resolve()):
            raise ContractError(f"{name} path escapes source root")
        if (
            source.stat().st_size != row["size"]
            or sha256_file(source) != row["sha256"]
        ):
            raise ContractError(f"{name} receipt drifted")
        destinations = [source_data / f"{name}.json"]
        if name in {"parents", "classes"}:
            destinations.append(training / f"{name}.json")
        for destination in destinations:
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o444)
    manifest_by_recording = {
        row["recording"]: row for row in manifest["recordings"]
    }
    for recording in (*FIT_RECORDINGS, *CALIBRATION_RECORDINGS):
        row = manifest_by_recording[recording]
        source = source_root / row["stream_path"]
        destination = source_data / "streams" / f"{recording}.npz"
        destination.write_bytes(source.read_bytes())
        os.chmod(destination, 0o444)
    indexed_slices = {
        role: [
            {**row, "stream": f"streams/{row['recording']}.npz"}
            for row in slices
        ]
        for role, slices in {
            "fit": train_slices,
            "checkpoint": checkpoint_slices,
            "calibration": calibration_slices,
            "screen": screen_slices,
        }.items()
    }
    sequence_index = {
        "artifact_version": 1,
        "protected_final_redacted": True,
        "splits": {
            "train": indexed_slices["fit"],
            "val": indexed_slices["checkpoint"],
            "calibration": indexed_slices["calibration"],
            "screen": indexed_slices["screen"],
        },
    }
    (source_data / "sequence_index.json").write_text(canonical_json(sequence_index))
    os.chmod(source_data / "sequence_index.json", 0o444)
    contract = {
        "artifact_version": 1,
        "lane": "true_s3_joint_bone_velocity",
        "protocol_id": "inhard_true_s3_fit_internal_v1",
        "stride_frames": 15,
        "stream_contract": {
            "implementation": "har.streams.build_streams",
            "streams": "joint,bone,vel",
            "format": "3d",
        },
        "seeds": list(SEEDS),
        "epochs": {"maximum": 60, "minimum": 15, "patience": 10},
        "fit_recordings": list(fit_train),
        "checkpoint_recordings": list(CHECKPOINT_RECORDINGS),
        "calibration_recordings": list(CALIBRATION_RECORDINGS),
        "checkpoint_is_fit_internal": True,
        "calibration_used_for_training_or_selection": False,
        "forbidden_subjects": list(FORBIDDEN_SUBJECTS),
        "slices": indexed_slices,
    }
    receipts = {}
    for path in sorted(partial.rglob("*")):
        if path.is_file():
            receipts[str(path.relative_to(partial))] = {
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    contract["receipts"] = receipts
    contract_path = partial / "contract.json"
    contract_path.write_text(canonical_json(contract))
    os.chmod(contract_path, 0o444)
    validate_prepared(partial)
    os.replace(partial, output)
    return contract


def validate_prepared(output: Path) -> dict:
    contract = json.loads((output / "contract.json").read_text())
    if (
        contract.get("artifact_version") != 1
        or contract.get("lane") != "true_s3_joint_bone_velocity"
        or contract.get("seeds") != list(SEEDS)
        or contract.get("epochs") != {
            "maximum": 60, "minimum": 15, "patience": 10
        }
        or contract.get("checkpoint_recordings") != list(CHECKPOINT_RECORDINGS)
        or contract.get("calibration_recordings")
        != list(CALIBRATION_RECORDINGS)
        or not contract.get("checkpoint_is_fit_internal")
        or contract.get("calibration_used_for_training_or_selection") is not False
    ):
        raise ContractError("prepared S3 contract drifted")
    receipts = contract.get("receipts")
    required_files = {
        "calibration.npz", "screen.npz", "training/classes.json",
        "training/parents.json", "training/train.npz", "training/val.npz",
        "source_data/classes.json", "source_data/parents.json",
        "source_data/verb_groups.json", "source_data/sequence_index.json",
        *{
            f"source_data/streams/{recording}.npz"
            for recording in (*FIT_RECORDINGS, *CALIBRATION_RECORDINGS)
        },
    }
    if not isinstance(receipts, dict) or not required_files <= set(receipts):
        raise ContractError("prepared artifact inventory drifted")
    for relative, receipt in receipts.items():
        path = output / relative
        if (
            not path.is_file()
            or path.stat().st_size != receipt.get("size")
            or sha256_file(path) != receipt.get("sha256")
        ):
            raise ContractError(f"prepared artifact receipt drifted: {relative}")
    return contract


def finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_metric_report(value: object) -> None:
    if not isinstance(value, dict) or set(value) != FUSION_METRICS:
        raise ContractError("fusion condition metric fields drifted")
    for name in FUSION_METRICS - {
        "latency_proxy_seconds",
        "target_per_class",
        "per_subject_target_macro_f1",
    }:
        if not finite_number(value[name]):
            raise ContractError(f"fusion condition metric is invalid: {name}")
    if (
        value["latency_proxy_seconds"] is not None
        and not finite_number(value["latency_proxy_seconds"])
    ):
        raise ContractError("fusion latency metric is invalid")
    target_per_class = value["target_per_class"]
    if (
        not isinstance(target_per_class, dict)
        or set(target_per_class) != {str(item) for item in TARGET_CLASSES}
        or not all(finite_number(item) for item in target_per_class.values())
    ):
        raise ContractError("fusion target per-class metrics drifted")
    per_subject = value["per_subject_target_macro_f1"]
    if (
        not isinstance(per_subject, dict)
        or set(per_subject) != set(CALIBRATION_SUBJECTS)
        or not all(finite_number(item) for item in per_subject.values())
    ):
        raise ContractError("fusion per-subject metrics drifted")


def validate_seed_report(value: object, seed: int) -> None:
    if not isinstance(value, dict) or set(value) != {"seed", "reports", "acceptance"}:
        raise ContractError("fusion seed report fields drifted")
    if value["seed"] != seed:
        raise ContractError("fusion seed order drifted")
    reports = value["reports"]
    if not isinstance(reports, dict) or set(reports) != FUSION_CONDITIONS:
        raise ContractError("fusion control set drifted")
    for condition in FUSION_CONDITIONS:
        validate_metric_report(reports[condition])
    if reports["forced_missing"] != reports["skeleton_only"]:
        raise ContractError("fusion missing-input fallback drifted")

    acceptance = value["acceptance"]
    if (
        not isinstance(acceptance, dict)
        or set(acceptance)
        != {"passed", "checks", "deltas", "family_confusion_reduction"}
    ):
        raise ContractError("fusion acceptance fields drifted")
    checks = acceptance["checks"]
    if (
        not isinstance(checks, dict)
        or set(checks) != FUSION_CHECKS
        or not all(isinstance(item, bool) for item in checks.values())
        or checks["exact_missing_fallback"] is not True
    ):
        raise ContractError("fusion acceptance checks drifted")
    if (
        not isinstance(acceptance["passed"], bool)
        or acceptance["passed"] != all(checks.values())
    ):
        raise ContractError("fusion acceptance decision drifted")

    deltas = acceptance["deltas"]
    if (
        not isinstance(deltas, dict)
        or set(deltas)
        != {
            "target_macro_f1",
            "global_macro_f1",
            "edit",
            "per_subject_target_macro_f1",
        }
        or not all(
            finite_number(deltas[name])
            for name in ("target_macro_f1", "global_macro_f1", "edit")
        )
    ):
        raise ContractError("fusion acceptance deltas drifted")
    subject_deltas = deltas["per_subject_target_macro_f1"]
    if (
        not isinstance(subject_deltas, dict)
        or set(subject_deltas) != set(CALIBRATION_SUBJECTS)
        or not all(finite_number(item) for item in subject_deltas.values())
    ):
        raise ContractError("fusion acceptance subject deltas drifted")

    reductions = acceptance["family_confusion_reduction"]
    if not isinstance(reductions, dict) or set(reductions) != {"2_8", "3_9"}:
        raise ContractError("fusion family-confusion reductions drifted")
    for row in reductions.values():
        if (
            not isinstance(row, dict)
            or set(row) != {"skeleton_errors", "fused_errors", "reduction"}
            or not isinstance(row["skeleton_errors"], int)
            or isinstance(row["skeleton_errors"], bool)
            or row["skeleton_errors"] < 0
            or not isinstance(row["fused_errors"], int)
            or isinstance(row["fused_errors"], bool)
            or row["fused_errors"] < 0
            or (
                row["reduction"] is not None
                and not finite_number(row["reduction"])
            )
        ):
            raise ContractError("fusion family-confusion reduction row drifted")


def validate_fusion_seed_result(
    input_directory: Path, report_path: Path, seed: int
) -> dict:
    manifest_path = input_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("s3_contract")
        != "frozen_true_s3_temporal_seed"
        or manifest.get("s3_seed") != seed
        or not isinstance(manifest.get("seed_freeze_sha256"), str)
    ):
        raise ContractError("fusion input S3 contract drifted")
    for name, digest in manifest.get("receipts", {}).items():
        if sha256_file(input_directory / name) != digest:
            raise ContractError(f"fusion input receipt drifted: {name}")
    report = json.loads(report_path.read_text())
    expected_recordings = [*FIT_RECORDINGS, *CALIBRATION_RECORDINGS]
    protocol = report.get("protocol")
    if (
        report.get("artifact_version") != 1
        or report.get("experiment") != "localized_appearance_skeleton_screen"
        or protocol
        != {
            "target_class_ids": list(TARGET_CLASSES),
            "families": TARGET_FAMILIES,
            "fit_subjects": list(FIT_SUBJECTS),
            "evaluation_subjects": list(CALIBRATION_SUBJECTS),
            "recordings": expected_recordings,
            "seeds": [seed],
            "evaluation_used_for_training_or_selection": False,
        }
        or report.get("recipe") != FUSION_RECIPE
        or report.get("input")
        != {
            "manifest_sha256": sha256_file(manifest_path),
            "receipts": manifest["receipts"],
            "rows": manifest["rows"],
            "class_count": manifest["class_count"],
            "appearance_dimensions": manifest["appearance_dimensions"],
            "cadence_seconds": manifest.get("cadence_seconds"),
        }
        or not isinstance(report.get("seeds"), list)
        or len(report["seeds"]) != 1
        or not isinstance(report.get("acceptance_passed_all_seeds"), bool)
    ):
        raise ContractError("fusion report contract drifted")
    validate_seed_report(report["seeds"][0], seed)
    if (
        report["acceptance_passed_all_seeds"]
        != report["seeds"][0]["acceptance"]["passed"]
    ):
        raise ContractError("fusion aggregate acceptance decision drifted")
    return report


def aggregate_fusion_results(
    inputs: Path, reports: Path, output: Path
) -> dict:
    seed_rows = []
    provenance = {}
    for seed in SEEDS:
        input_directory = inputs / f"seed_{seed}"
        report_path = reports / f"seed_{seed}.json"
        report = validate_fusion_seed_result(input_directory, report_path, seed)
        seed_rows.append(report["seeds"][0])
        provenance[str(seed)] = {
            "input_manifest_sha256": sha256_file(
                input_directory / "manifest.json"
            ),
            "report_sha256": sha256_file(report_path),
        }
    summary = {
        "artifact_version": 1,
        "kind": "true_s3_localized_appearance_summary",
        "seeds": seed_rows,
        "seed_provenance": provenance,
        "acceptance_passed_all_seeds": all(
            row["acceptance"]["passed"] for row in seed_rows
        ),
        "protected_final_opened": False,
    }
    if output.exists():
        if json.loads(output.read_text()) != summary:
            raise ContractError("existing fusion summary drifted")
    else:
        write_json_once(output, summary)
    return summary


def baseline_gate(
    candidate_reports: Path,
    reference_reports: Path,
    freezes: Path,
    output: Path,
) -> dict:
    rows = []
    for seed in SEEDS:
        candidate_path = candidate_reports / f"seed_{seed}.json"
        reference_path = reference_reports / f"seed{seed}.json"
        candidate = json.loads(candidate_path.read_text())
        reference = json.loads(reference_path.read_text())
        if (
            candidate.get("seed") != seed
            or candidate.get("evaluation_role") != "calibration"
            or candidate.get("subjects") != list(CALIBRATION_SUBJECTS)
            or candidate.get("protected_final_opened") is not False
            or candidate.get("s3_freeze_sha256")
            != sha256_file(freezes / f"seed_{seed}.json")
            or reference.get("seed") != seed
            or reference.get("subjects") != list(CALIBRATION_SUBJECTS)
            or reference.get("protected_final_opened") is not False
        ):
            raise ContractError("S3 or dense calibration report drifted")
        current = candidate["metrics"]
        baseline = reference["metrics"]
        checks = {
            "global_macro_f1_within_minus_0_01":
                current["frame_macro_f1"]
                >= baseline["frame_macro_f1"] - 0.01,
            "f1_at_50_nonnegative_delta":
                current["f1_50"] >= baseline["f1_50"],
            "edit_within_minus_1":
                current["edit_score"] >= baseline["edit_score"] - 1.0,
            "background_false_positive_rate_within_plus_0_02":
                current["background_false_positive_rate"]
                <= baseline["background_false_positive_rate"] + 0.02,
            **{
                f"{subject}_target_macro_f1_nonnegative_delta":
                    current["by_subject"][subject]["target_macro_f1"]
                    >= baseline["by_subject"][subject]["target_macro_f1"]
                for subject in CALIBRATION_SUBJECTS
            },
        }
        if set(checks) != BASELINE_CHECKS:
            raise AssertionError("baseline check implementation drifted")
        rows.append(
            {
                "seed": seed,
                "candidate_sha256": sha256_file(candidate_path),
                "reference_sha256": sha256_file(reference_path),
                "checks": checks,
                "eligible": all(checks.values()),
                "deltas": {
                    "frame_macro_f1":
                        current["frame_macro_f1"] - baseline["frame_macro_f1"],
                    "f1_50": current["f1_50"] - baseline["f1_50"],
                    "edit_score": current["edit_score"] - baseline["edit_score"],
                    "background_false_positive_rate":
                        current["background_false_positive_rate"]
                        - baseline["background_false_positive_rate"],
                    "P13_target_macro_f1":
                        current["by_subject"]["P13"]["target_macro_f1"]
                        - baseline["by_subject"]["P13"]["target_macro_f1"],
                    "P14_target_macro_f1":
                        current["by_subject"]["P14"]["target_macro_f1"]
                        - baseline["by_subject"]["P14"]["target_macro_f1"],
                },
            }
        )
    result = {
        "artifact_version": 1,
        "kind": "true_s3_dense_reference_gate",
        "seeds": rows,
        "eligible_all_seeds": all(row["eligible"] for row in rows),
        "protected_final_opened": False,
    }
    if output.exists():
        if json.loads(output.read_text()) != result:
            raise ContractError("existing S3 baseline gate drifted")
    else:
        write_json_once(output, result)
    return result


def finalize_campaign(
    baseline_path: Path,
    fusion_path: Path | None,
    output: Path,
) -> dict:
    baseline = json.loads(baseline_path.read_text())
    if baseline.get("eligible_all_seeds") is True:
        if fusion_path is None or not fusion_path.is_file():
            raise ContractError("eligible S3 baseline requires fusion evidence")
        fusion = json.loads(fusion_path.read_text())
        status = (
            "fusion_eligible"
            if fusion.get("acceptance_passed_all_seeds") is True
            else "fusion_not_eligible"
        )
        fusion_sha256 = sha256_file(fusion_path)
    else:
        if fusion_path is not None and fusion_path.exists():
            raise ContractError("ineligible S3 baseline must not claim fusion evidence")
        status = "s3_baseline_not_eligible"
        fusion_sha256 = None
    value = {
        "artifact_version": 1,
        "kind": "true_s3_campaign_summary",
        "status": status,
        "baseline_gate_sha256": sha256_file(baseline_path),
        "fusion_summary_sha256": fusion_sha256,
        "protected_final_opened": False,
        "complete": True,
    }
    if output.exists():
        if json.loads(output.read_text()) != value:
            raise ContractError("existing campaign summary drifted")
    else:
        write_json_once(output, value)
    return value


def training_command(prepared: Path, output: Path, seed: int, device: str) -> list[str]:
    if seed not in SEEDS:
        raise ContractError(f"seed must be one of {SEEDS}")
    return [
        sys.executable, "-m", "har.train",
        "--data", str((prepared / "training").resolve()),
        "--out", str(output.resolve()),
        "--parents-json", str((prepared / "training/parents.json").resolve()),
        "--seed", str(seed),
        "--epochs", "60",
        "--min-epochs", "15",
        "--early-stopping-patience", "10",
        "--save-state",
        "--skeleton-streams", "joint,bone,vel",
        "--stream-format", "3d",
        "--device", device,
    ]


def run_training(prepared: Path, runs: Path, seed: int, device: str) -> None:
    output = runs / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "endpoint_complete.json"
    if (output / "last.pt").exists():
        expected = endpoint_complete_receipt(prepared, output, seed)
        if not receipt.is_file() or json.loads(receipt.read_text()) != expected:
            raise ContractError(
                "completed endpoint run is not bound to this payload; "
                "use a new work root"
            )
        return
    command = training_command(prepared, output, seed, device)
    state = output / "train_state.pt"
    if state.exists():
        command.extend(["--resume-state", str(state.resolve())])
    log = output / "train.log"
    with log.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        receipt = output / "failure.json"
        content = canonical_json({
            "returncode": completed.returncode,
            "command": command,
            "log": str(log.resolve()),
        })
        if not receipt.exists():
            write_once_bytes(receipt, content.encode())
        raise SystemExit(completed.returncode)
    write_json_once(receipt, endpoint_complete_receipt(prepared, output, seed))


def endpoint_complete_receipt(
    prepared: Path, output: Path, seed: int
) -> dict:
    files = ("best.pt", "last.pt", "train_state.pt", "config.json", "history.json")
    if any(not (output / name).is_file() for name in files):
        raise ContractError("endpoint run is missing a completed artifact")
    config = json.loads((output / "config.json").read_text())
    if (
        config.get("seed") != seed
        or config.get("skeleton_streams") != "joint,bone,vel"
        or config.get("stream_format") != "3d"
    ):
        raise ContractError("endpoint run config drifted")
    return {
        "artifact_version": 1,
        "kind": "true_s3_endpoint_complete",
        "seed": seed,
        "prepared_contract_sha256": sha256_file(prepared / "contract.json"),
        "runner_sha256": sha256_file(Path(__file__)),
        "files": {
            name: sha256_file(output / name)
            for name in files
        },
        "protected_final_opened": False,
    }


def cache_seed(prepared: Path, run: Path, output: Path, seed: int, device: str) -> None:
    if output.exists():
        with np.load(output, allow_pickle=False) as existing:
            if int(existing["seed"]) != seed or not {
                "probabilities", "embeddings", "y", "appearance",
                "boundary", "availability", "fresh",
                "train_embeddings", "train_y", "train_boundary",
                "val_embeddings", "val_y", "val_boundary",
            }.issubset(existing.files):
                raise ContractError(f"completed S3 cache drifted: {output}")
        return
    torch_device = torch.device(device)
    model, _, config = load_model(run, prepared / "training", torch_device)
    if (
        config.get("skeleton_streams") != "joint,bone,vel"
        or config.get("stream_format") != "3d"
        or config.get("seed") != seed
    ):
        raise ContractError("trained run does not match the S3 stream and seed contract")
    with np.load(prepared / "screen.npz", allow_pickle=False) as source:
        arrays = {key: source[key] for key in ARRAY_KEYS}
    parents = json.loads((prepared / "training/parents.json").read_text())["parents"]
    skeleton = build_streams(
        torch.from_numpy(arrays["X"]), "joint,bone,vel", "3d", parents
    )
    logits = batched_forward(model, skeleton, torch_device)
    probabilities = torch.softmax(logits, dim=1).numpy()
    embeddings = batched_forward(
        model, skeleton, torch_device, features=True
    ).numpy()
    training_embeddings = {}
    for split in ("train", "val"):
        with np.load(
            prepared / f"training/{split}.npz", allow_pickle=False
        ) as source:
            split_x = source["X"]
            split_y = source["y"]
            split_boundary = source["boundary"]
        split_skeleton = build_streams(
            torch.from_numpy(split_x), "joint,bone,vel", "3d", parents
        )
        training_embeddings[f"{split}_embeddings"] = batched_forward(
            model, split_skeleton, torch_device, features=True
        ).numpy()
        training_embeddings[f"{split}_y"] = split_y
        training_embeddings[f"{split}_boundary"] = split_boundary
    write_once_npz(output, {
        "seed": np.asarray(seed, dtype=np.int64),
        "probabilities": probabilities,
        "embeddings": embeddings,
        **training_embeddings,
        **{key: arrays[key] for key in ARRAY_KEYS if key != "X"},
    })


def write_json_once(path: Path, value: object) -> None:
    write_once_bytes(path, canonical_json(value).encode())


def build_temporal_input(
    prepared: Path,
    cache: Path,
    endpoint_run: Path,
    output: Path,
    seed: int,
) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to replace immutable artifact {output}")
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    with np.load(cache, allow_pickle=False) as source:
        if int(source["seed"]) != seed:
            raise ContractError("temporal input cache seed drifted")
        for split in ("train", "val"):
            write_once_npz(
                partial / f"{split}.npz",
                {
                    "artifact_version": np.asarray(1, dtype=np.int64),
                    "embeddings": source[f"{split}_embeddings"],
                    "y": source[f"{split}_y"],
                    "boundary": source[f"{split}_boundary"],
                },
            )
        write_once_npz(
            partial / "calibration.npz",
            {
                "artifact_version": np.asarray(1, dtype=np.int64),
                "embeddings": source["embeddings"][
                    sum(
                        int(row["stop"]) - int(row["start"])
                        for row in json.loads(
                            (prepared / "contract.json").read_text()
                        )["slices"]["screen"]
                        if row["subject"] in FIT_SUBJECTS
                    ):
                ],
                "y": source["y"][
                    sum(
                        int(row["stop"]) - int(row["start"])
                        for row in json.loads(
                            (prepared / "contract.json").read_text()
                        )["slices"]["screen"]
                        if row["subject"] in FIT_SUBJECTS
                    ):
                ],
                "boundary": source["boundary"][
                    sum(
                        int(row["stop"]) - int(row["start"])
                        for row in json.loads(
                            (prepared / "contract.json").read_text()
                        )["slices"]["screen"]
                        if row["subject"] in FIT_SUBJECTS
                    ):
                ],
            },
        )
        write_once_npz(
            partial / "screen.npz",
            {
                "artifact_version": np.asarray(1, dtype=np.int64),
                "embeddings": source["embeddings"],
                "y": source["y"],
                "boundary": source["boundary"],
            },
        )
    contract = json.loads((prepared / "contract.json").read_text())
    sequence_index = {
        "artifact_version": 1,
        "protected_final_redacted": True,
        "splits": {
            key: contract["slices"][key]
            for key in ("fit", "checkpoint", "calibration", "screen")
        },
    }
    sequence_index["splits"]["train"] = sequence_index["splits"].pop("fit")
    sequence_index["splits"]["val"] = sequence_index["splits"].pop("checkpoint")
    write_json_once(partial / "sequence_index.json", sequence_index)
    shutil.copyfile(prepared / "training/classes.json", partial / "classes.json")
    os.chmod(partial / "classes.json", 0o444)
    embedding_config = {
        "artifact_version": 1,
        "source_data": str((prepared / "source_data").resolve()),
        "source_run": str(endpoint_run.resolve()),
        "source_checkpoint": str((endpoint_run / "best.pt").resolve()),
        "source_checkpoint_sha256": sha256_file(endpoint_run / "best.pt"),
        "source_config_sha256": sha256_file(endpoint_run / "config.json"),
        "encoder": "STGCN.extract_features",
        "encoder_frozen": True,
        "embedding_dim": 256,
        "window": 45,
        "stride": 15,
        "s3_contract_sha256": sha256_file(prepared / "contract.json"),
        "s3_seed": seed,
        "protected_final_opened": False,
    }
    write_json_once(partial / "embedding_config.json", embedding_config)
    os.replace(partial, output)


def _temporal_trainer() -> Path:
    packaged = Path(__file__).with_name("train_temporal.py")
    if packaged.is_file():
        return packaged
    local = next(Path(__file__).parent.glob("*16_train_tcn.py"), None)
    if local is None:
        raise FileNotFoundError("temporal trainer is missing")
    return local


def temporal_training_command(
    data: Path, output: Path, seed: int, device: str
) -> list[str]:
    return [
        sys.executable,
        str(_temporal_trainer()),
        "--data", str(data.resolve()),
        "--out", str(output.resolve()),
        "--seed", str(seed),
        "--epochs", "60",
        "--min-epochs", "15",
        "--early-stopping-patience", "10",
        "--target-class-ids", *[str(item) for item in TARGET_CLASSES],
        "--target-weight", "1.0",
        "--consistency-weight", "0.0",
        "--device", device,
        "--save-state",
    ]


def run_temporal(
    data: Path, runs: Path, seed: int, device: str
) -> None:
    output = runs / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    complete = output / "complete.json"
    receipt = output / "s3_temporal_complete.json"
    if complete.exists():
        expected = temporal_complete_receipt(data, output, seed)
        if not receipt.is_file() or json.loads(receipt.read_text()) != expected:
            raise ContractError(
                "completed temporal run is not bound to this input; "
                "use a new work root"
            )
        return
    command = temporal_training_command(data, output, seed, device)
    state = output / "train_state.pt"
    if state.exists():
        command.extend(["--resume-state", str(state.resolve())])
    log = output / "train.log"
    with log.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        failure = output / "failure.json"
        if not failure.exists():
            write_json_once(
                failure,
                {
                    "returncode": completed.returncode,
                    "command": command,
                    "log": str(log.resolve()),
                },
            )
        raise SystemExit(completed.returncode)
    write_json_once(receipt, temporal_complete_receipt(data, output, seed))


def temporal_complete_receipt(data: Path, output: Path, seed: int) -> dict:
    files = (
        "best.pt", "last.pt", "train_state.pt", "config.json",
        "history.json", "complete.json",
    )
    if any(not (output / name).is_file() for name in files):
        raise ContractError("temporal run is missing a completed artifact")
    config = json.loads((output / "config.json").read_text())
    embedding = json.loads((data / "embedding_config.json").read_text())
    if (
        config.get("seed") != seed
        or config.get("memory_frames") != 180
        or embedding.get("s3_seed") != seed
        or config.get("embedding_artifact_sha256")
        != sha256_file(data / "train.npz")
    ):
        raise ContractError("temporal run config drifted")
    return {
        "artifact_version": 1,
        "kind": "true_s3_temporal_complete",
        "seed": seed,
        "embedding_config_sha256": sha256_file(data / "embedding_config.json"),
        "trainer_sha256": sha256_file(_temporal_trainer()),
        "files": {name: sha256_file(output / name) for name in files},
        "protected_final_opened": False,
    }


def cache_temporal_predictions(
    prepared: Path,
    temporal_data: Path,
    temporal_run: Path,
    endpoint_cache: Path,
    output: Path,
    seed: int,
    device: str,
) -> None:
    if output.exists():
        with np.load(output, allow_pickle=False) as source:
            if (
                int(source["seed"]) != seed
                or not {
                    "probabilities", "boundary_probabilities", "y",
                    "appearance", "availability", "fresh",
                } <= set(source.files)
            ):
                raise ContractError("completed temporal cache drifted")
        return
    config = json.loads((temporal_run / "config.json").read_text())
    if config.get("seed") != seed or config.get("memory_frames") != 180:
        raise ContractError("temporal run recipe drifted")
    torch_device = torch.device(device)
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
        expected_memory_updates=config["memory_updates"],
    ).to(torch_device)
    model.load_state_dict(
        torch.load(
            temporal_run / "best.pt",
            map_location=torch_device,
            weights_only=True,
        )
    )
    model.eval()
    with np.load(temporal_data / "screen.npz", allow_pickle=False) as source:
        embeddings = source["embeddings"]
    contract = json.loads((prepared / "contract.json").read_text())
    class_parts = []
    boundary_parts = []
    with torch.no_grad():
        for row in contract["slices"]["screen"]:
            recording = torch.from_numpy(
                embeddings[int(row["start"]):int(row["stop"])]
            ).unsqueeze(0).to(torch_device)
            state = None
            recording_classes = []
            recording_boundaries = []
            for start in range(0, recording.shape[1], 24):
                class_logits, boundary_logits, state = model.forward_stream(
                    recording[:, start:start + 24], state
                )
                recording_classes.append(class_logits)
                recording_boundaries.append(boundary_logits)
            class_parts.append(
                torch.cat(recording_classes, dim=1).softmax(-1)[0].cpu().numpy()
            )
            boundary_parts.append(
                torch.cat(recording_boundaries, dim=1).sigmoid()[0].cpu().numpy()
            )
    with np.load(endpoint_cache, allow_pickle=False) as source:
        arrays = {
            key: source[key]
            for key in ("y", "appearance", "availability", "fresh")
        }
    write_once_npz(
        output,
        {
            "seed": np.asarray(seed, dtype=np.int64),
            "probabilities": np.concatenate(class_parts).astype(
                np.float32, copy=False
            ),
            "boundary_probabilities": np.concatenate(boundary_parts).astype(
                np.float32, copy=False
            ),
            **arrays,
        },
    )


def freeze_seed(
    prepared: Path,
    endpoint_run: Path,
    endpoint_cache: Path,
    temporal_run: Path,
    temporal_cache: Path,
    output: Path,
    seed: int,
) -> dict:
    value = {
        "artifact_version": 1,
        "kind": "true_s3_seed_freeze",
        "seed": seed,
        "protected_final_opened": False,
        "prepared_contract_sha256": sha256_file(prepared / "contract.json"),
        "endpoint_config_sha256": sha256_file(endpoint_run / "config.json"),
        "endpoint_best_sha256": sha256_file(endpoint_run / "best.pt"),
        "endpoint_cache_sha256": sha256_file(endpoint_cache),
        "temporal_config_sha256": sha256_file(temporal_run / "config.json"),
        "temporal_best_sha256": sha256_file(temporal_run / "best.pt"),
        "temporal_complete_sha256": sha256_file(temporal_run / "complete.json"),
        "temporal_receipt_sha256": sha256_file(
            temporal_run / "s3_temporal_complete.json"
        ),
        "temporal_cache_sha256": sha256_file(temporal_cache),
    }
    if output.exists():
        if json.loads(output.read_text()) != value:
            raise ContractError("existing S3 seed freeze receipt drifted")
    else:
        write_json_once(output, value)
    return value


def write_once_bytes(path: Path, content: bytes) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to replace immutable artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)
    os.chmod(path, 0o444)


def build_fusion_input(
    prepared: Path,
    cache: Path,
    freeze: Path,
    output: Path,
    seed: int,
) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to replace immutable artifact {output}")
    with np.load(cache, allow_pickle=False) as source:
        if int(source["seed"]) != seed:
            raise ContractError(f"S3 temporal cache seed drifted for seed {seed}")
        reference = {key: source[key] for key in source.files}
    freeze_value = json.loads(freeze.read_text())
    if (
        freeze_value.get("seed") != seed
        or freeze_value.get("temporal_cache_sha256") != sha256_file(cache)
    ):
        raise ContractError("fusion seed freeze receipt drifted")
    probabilities = reference["probabilities"]
    contract = json.loads((prepared / "contract.json").read_text())
    slices = contract["slices"]["screen"]
    rows = len(reference["y"])
    output.mkdir(parents=True)
    payloads = {
        "labels.i32": np.asarray(reference["y"], dtype="<i4").tobytes(),
        "skeleton_probabilities.f32": np.asarray(
            probabilities, dtype="<f4"
        ).tobytes(),
        "appearance_features.f32": np.asarray(
            reference["appearance"], dtype="<f4"
        ).tobytes(),
        "boundary_probabilities.f32": np.asarray(
            reference["boundary_probabilities"], dtype="<f4"
        ).tobytes(),
        "availability.u8": np.asarray(
            reference["availability"], dtype="u1"
        ).tobytes(),
        "fresh.u8": np.asarray(reference["fresh"], dtype="u1").tobytes(),
    }
    receipts = {}
    for name, content in payloads.items():
        path = output / name
        write_once_bytes(path, content)
        receipts[name] = hashlib.sha256(content).hexdigest()
    manifest = {
        "version": 1,
        "appearance_contract": "causal_localized_cls_same_update",
        "skeleton_contract": "frozen_family_mass_and_timing",
        "s3_contract": "frozen_true_s3_temporal_seed",
        "s3_seed": seed,
        "seed_freeze_sha256": sha256_file(freeze),
        "rows": rows,
        "class_count": probabilities.shape[1],
        "appearance_dimensions": reference["appearance"].shape[1],
        "background_id": 0,
        "recordings": [
            {
                **row,
                "role": (
                    "fit"
                    if row["recording"] in FIT_RECORDINGS
                    else "evaluation"
                ),
            }
            for row in slices
        ],
        "receipts": receipts,
        "s3_cache_sha256": sha256_file(cache),
    }
    write_once_bytes(output / "manifest.json", canonical_json(manifest).encode())
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--source-root", type=Path, required=True)
    prepare_parser.add_argument("--source-manifest", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    validate_parser = commands.add_parser("validate-prepared")
    validate_parser.add_argument("--prepared", type=Path, required=True)
    command_parser = commands.add_parser("training-command")
    command_parser.add_argument("--prepared", type=Path, required=True)
    command_parser.add_argument("--output", type=Path, required=True)
    command_parser.add_argument("--seed", type=int, required=True)
    command_parser.add_argument("--device", required=True)
    run_parser = commands.add_parser("train")
    run_parser.add_argument("--prepared", type=Path, required=True)
    run_parser.add_argument("--runs", type=Path, required=True)
    run_parser.add_argument("--seed", type=int, required=True)
    run_parser.add_argument("--device", required=True)
    cache_parser = commands.add_parser("cache")
    cache_parser.add_argument("--prepared", type=Path, required=True)
    cache_parser.add_argument("--run", type=Path, required=True)
    cache_parser.add_argument("--output", type=Path, required=True)
    cache_parser.add_argument("--seed", type=int, required=True)
    cache_parser.add_argument("--device", required=True)
    temporal_input_parser = commands.add_parser("temporal-input")
    temporal_input_parser.add_argument("--prepared", type=Path, required=True)
    temporal_input_parser.add_argument("--cache", type=Path, required=True)
    temporal_input_parser.add_argument("--endpoint-run", type=Path, required=True)
    temporal_input_parser.add_argument("--output", type=Path, required=True)
    temporal_input_parser.add_argument("--seed", type=int, required=True)
    temporal_train_parser = commands.add_parser("train-temporal")
    temporal_train_parser.add_argument("--data", type=Path, required=True)
    temporal_train_parser.add_argument("--runs", type=Path, required=True)
    temporal_train_parser.add_argument("--seed", type=int, required=True)
    temporal_train_parser.add_argument("--device", required=True)
    temporal_cache_parser = commands.add_parser("cache-temporal")
    temporal_cache_parser.add_argument("--prepared", type=Path, required=True)
    temporal_cache_parser.add_argument("--data", type=Path, required=True)
    temporal_cache_parser.add_argument("--run", type=Path, required=True)
    temporal_cache_parser.add_argument("--endpoint-cache", type=Path, required=True)
    temporal_cache_parser.add_argument("--output", type=Path, required=True)
    temporal_cache_parser.add_argument("--seed", type=int, required=True)
    temporal_cache_parser.add_argument("--device", required=True)
    freeze_parser = commands.add_parser("freeze-seed")
    freeze_parser.add_argument("--prepared", type=Path, required=True)
    freeze_parser.add_argument("--endpoint-run", type=Path, required=True)
    freeze_parser.add_argument("--endpoint-cache", type=Path, required=True)
    freeze_parser.add_argument("--temporal-run", type=Path, required=True)
    freeze_parser.add_argument("--temporal-cache", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    freeze_parser.add_argument("--seed", type=int, required=True)
    fusion_parser = commands.add_parser("fusion-input")
    fusion_parser.add_argument("--prepared", type=Path, required=True)
    fusion_parser.add_argument("--cache", type=Path, required=True)
    fusion_parser.add_argument("--freeze", type=Path, required=True)
    fusion_parser.add_argument("--output", type=Path, required=True)
    fusion_parser.add_argument("--seed", type=int, required=True)
    result_parser = commands.add_parser("aggregate-fusion")
    result_parser.add_argument("--inputs", type=Path, required=True)
    result_parser.add_argument("--reports", type=Path, required=True)
    result_parser.add_argument("--output", type=Path, required=True)
    baseline_parser = commands.add_parser("baseline-gate")
    baseline_parser.add_argument("--reports", type=Path, required=True)
    baseline_parser.add_argument("--reference", type=Path, required=True)
    baseline_parser.add_argument("--freezes", type=Path, required=True)
    baseline_parser.add_argument("--output", type=Path, required=True)
    finalize_parser = commands.add_parser("finalize")
    finalize_parser.add_argument("--baseline", type=Path, required=True)
    finalize_parser.add_argument("--fusion", type=Path)
    finalize_parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args.source_root, args.source_manifest, args.output)
    elif args.command == "validate-prepared":
        validate_prepared(args.prepared)
    elif args.command == "training-command":
        print(json.dumps(training_command(
            args.prepared, args.output, args.seed, args.device
        )))
    elif args.command == "train":
        run_training(args.prepared, args.runs, args.seed, args.device)
    elif args.command == "cache":
        cache_seed(
            args.prepared, args.run, args.output, args.seed, args.device
        )
    elif args.command == "temporal-input":
        build_temporal_input(
            args.prepared, args.cache, args.endpoint_run, args.output, args.seed
        )
    elif args.command == "train-temporal":
        run_temporal(args.data, args.runs, args.seed, args.device)
    elif args.command == "cache-temporal":
        cache_temporal_predictions(
            args.prepared,
            args.data,
            args.run,
            args.endpoint_cache,
            args.output,
            args.seed,
            args.device,
        )
    elif args.command == "freeze-seed":
        freeze_seed(
            args.prepared,
            args.endpoint_run,
            args.endpoint_cache,
            args.temporal_run,
            args.temporal_cache,
            args.output,
            args.seed,
        )
    elif args.command == "fusion-input":
        build_fusion_input(
            args.prepared, args.cache, args.freeze, args.output, args.seed
        )
    elif args.command == "aggregate-fusion":
        aggregate_fusion_results(args.inputs, args.reports, args.output)
    elif args.command == "baseline-gate":
        baseline_gate(
            args.reports, args.reference, args.freezes, args.output
        )
    else:
        finalize_campaign(args.baseline, args.fusion, args.output)


if __name__ == "__main__":
    main()
