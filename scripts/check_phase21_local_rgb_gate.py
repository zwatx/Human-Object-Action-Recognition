#!/usr/bin/env python3
"""Hardened promotion gate for the registered Phase 21 localized-RGB arms."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from har.local_rgb_expert import ARMS, TRANSFORM_CONTRACT
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, audit_stream_predictions, sha256_file


ARTIFACT_VERSION = 1
EXPERIMENT = "phase21_isolated_local_rgb"
SEEDS = (0, 1)
FAMILIES = ((2, 3), (4, 5), (8, 9))
EXPECTED_HISTORY_KEYS = {
    "epoch",
    "fit_loss",
    "fit_class_loss",
    "fit_boundary_loss",
    "fit_accuracy",
    "calibration_loss",
    "calibration_class_loss",
    "calibration_boundary_loss",
    "calibration_accuracy",
    "calibration_endpoint_macro_f1",
    "seconds",
}
THRESHOLDS = {
    "f1_50_delta": 0.010,
    "frame_macro_f1_delta": -0.005,
    "edit_score_delta": -1.0,
    "subject_f1_50_delta": 0.0,
    "recording_f1_50_delta": 0.0,
    "nonnegative_recordings": 3,
    "family_recall_delta": 0.020,
    "improved_families": 2,
}
TOLERANCE = 1e-12


class GateError(ValueError):
    pass


def validate_run_grid(values) -> dict[tuple[str, int], object]:
    """Require exactly five registered arms crossed with seeds zero and one."""

    indexed = {}
    for value in values:
        arm, seed = value["arm"], value["seed"]
        key = (arm, seed)
        if arm not in ARMS or seed not in SEEDS or isinstance(seed, bool):
            raise GateError(f"unexpected Phase 21 run {key}")
        if key in indexed:
            raise GateError(f"duplicate Phase 21 run {key}")
        indexed[key] = value
    expected = {(arm, seed) for arm in ARMS for seed in SEEDS}
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        unexpected = sorted(set(indexed) - expected)
        raise GateError(f"Phase 21 run grid drifted: missing={missing}, unexpected={unexpected}")
    return indexed


def validate_training_history(history: object, config: dict, run: Path) -> None:
    """Verify the calibration-only 60-epoch checkpoint selection contract."""

    if (
        not isinstance(history, list)
        or len(history) != 60
        or [row.get("epoch") for row in history if isinstance(row, dict)]
        != list(range(60))
    ):
        raise GateError(f"{run}: training history is not 60 contiguous epochs")
    for row in history:
        if not isinstance(row, dict) or set(row) != EXPECTED_HISTORY_KEYS:
            raise GateError(f"{run}: history contains non-fit/calibration fields")
        for name in EXPECTED_HISTORY_KEYS:
            value = row[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise GateError(f"{run}: history field {name} is not finite numeric evidence")
        if (
            not 0.0 <= float(row["fit_accuracy"]) <= 1.0
            or not 0.0 <= float(row["calibration_accuracy"]) <= 1.0
            or not 0.0 <= float(row["calibration_endpoint_macro_f1"]) <= 1.0
            or float(row["seconds"]) < 0.0
            or not np.isclose(
                row["fit_loss"],
                row["fit_class_loss"] + row["fit_boundary_loss"],
                rtol=0.0,
                atol=2e-6,
            )
            or not np.isclose(
                row["calibration_loss"],
                row["calibration_class_loss"] + row["calibration_boundary_loss"],
                rtol=0.0,
                atol=2e-6,
            )
        ):
            raise GateError(f"{run}: history metric arithmetic drifted")

    # Reproduce the trainer's registered first-best policy exactly.  Calibration
    # class loss cannot select a checkpoint, and changes within 1e-12 retain the
    # earlier epoch.
    best = history[0]
    for row in history[1:]:
        if (
            row["calibration_endpoint_macro_f1"]
            > best["calibration_endpoint_macro_f1"] + 1e-12
        ):
            best = row
    if (
        config.get("epochs") != 60
        or config.get("checkpoint_metric") != "calibration_endpoint_macro_f1"
        or config.get("checkpoint_tie_break") != "earliest_epoch"
        or config.get("best_epoch") != best["epoch"]
        or not np.isclose(
            config.get("best_calibration_endpoint_macro_f1", np.nan),
            best["calibration_endpoint_macro_f1"],
            rtol=0.0,
            atol=TOLERANCE,
        )
    ):
        raise GateError(f"{run}: calibration checkpoint policy drifted")


def _sha(path: Path, cache: dict[Path, str]) -> str:
    path = path.resolve()
    if path not in cache:
        if not path.is_file():
            raise GateError(f"required artifact is missing: {path}")
        cache[path] = sha256_file(path)
    return cache[path]


def _require_hash(path: Path, expected: object, cache: dict[Path, str], label: str) -> None:
    if not isinstance(expected, str) or _sha(path, cache) != expected:
        raise GateError(f"{label} hash drifted")


def _direct_artifact(report_path: Path, name: object) -> Path:
    path = (report_path.parent / str(name)).resolve()
    if path.parent != report_path.parent.resolve() or not path.is_file():
        raise GateError(f"unsafe or missing evaluation artifact: {name}")
    return path


def validate_receipt(
    report_path: Path,
    report: dict,
    config_path: Path,
    prediction_path: Path,
    audit_path: Path,
    receipt: dict,
    cache: dict[Path, str],
) -> None:
    expected_recordings = report["protocol"]["selection_recordings"]
    expected = {
        "artifact_version": ARTIFACT_VERSION,
        "arm": report["arm"],
        "seed": report["seed"],
        "selection_inference_count": 1,
        "recordings": expected_recordings,
        "updates": 3357,
        "run_config_sha256": _sha(config_path, cache),
        "report_sha256": _sha(report_path, cache),
        "prediction_sha256": _sha(prediction_path, cache),
        "audit_sha256": _sha(audit_path, cache),
    }
    if receipt != expected:
        raise GateError(f"{report_path}: one-shot selection receipt drifted")


def validate_claim(
    claim: dict,
    run: Path,
    output: Path,
    config_path: Path,
    report_path: Path,
    prediction_path: Path,
    receipt_path: Path,
    cache: dict[Path, str],
) -> None:
    expected = {
        "artifact_version": ARTIFACT_VERSION,
        "status": "complete",
        "run_config_sha256": _sha(config_path, cache),
        "output": str(output.resolve()),
        "selection_inference_count": 1,
        "receipt_sha256": _sha(receipt_path, cache),
        "report_sha256": _sha(report_path, cache),
        "prediction_sha256": _sha(prediction_path, cache),
    }
    if claim != expected:
        raise GateError(f"{run}: persistent selection-evaluation claim drifted")


def _validate_input_hashes(config: dict, cache: dict[Path, str]) -> None:
    local_rgb = Path(config["local_rgb"]).resolve()
    embeddings = Path(config["embeddings"]).resolve()
    hashes = config.get("input_hashes", {})
    scalar_files = {
        "cache_config_sha256": local_rgb / "cache_config.json",
        "embedding_config_sha256": embeddings / "embedding_config.json",
        "sequence_index_sha256": embeddings / "sequence_index.json",
        "train_labels_sha256": embeddings / "train.npz",
        "classes_sha256": embeddings / "classes.json",
    }
    for key, path in scalar_files.items():
        _require_hash(path, hashes.get(key), cache, key)
    localized = hashes.get("localized_recordings")
    if not isinstance(localized, dict) or not localized:
        raise GateError("localized RGB input manifest is missing")
    actual = {path.stem for path in local_rgb.glob("*.npz")}
    if set(localized) != actual:
        raise GateError("localized RGB input manifest recording set drifted")
    for recording, values in localized.items():
        if not isinstance(values, dict) or set(values) != {
            "artifact_sha256",
            "sidecar_sha256",
        }:
            raise GateError(f"localized RGB manifest fields drifted for {recording}")
        _require_hash(
            local_rgb / f"{recording}.npz",
            values["artifact_sha256"],
            cache,
            f"{recording} localized RGB artifact",
        )
        _require_hash(
            local_rgb / f"{recording}.json",
            values["sidecar_sha256"],
            cache,
            f"{recording} localized RGB sidecar",
        )


def _source_data_path(embedding_config: dict) -> Path:
    path = Path(str(embedding_config.get("source_data", "")))
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path.resolve()


def _false_access_contract(value: object, location: str) -> None:
    watched = {
        "protected_final_arrays_opened",
        "protected_final_media_opened",
        "final_split_cached",
        "final_used_for_training_or_checkpointing",
    }
    if isinstance(value, dict):
        for key, child in value.items():
            if key in watched and child is not False:
                raise GateError(f"{location}.{key} does not prove protected-final isolation")
            _false_access_contract(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _false_access_contract(child, f"{location}[{index}]")


def _load_evidence(report_path: Path, cache: dict[Path, str]) -> dict:
    report_path = report_path.resolve()
    report = json.loads(report_path.read_text())
    expected_report_keys = {
        "artifact_version",
        "experiment",
        "arm",
        "seed",
        "split",
        "protocol_id",
        "protocol",
        "n3_role_contract",
        "run",
        "data",
        "window",
        "stride",
        "decoder_sustain",
        "boundary_threshold",
        "decoder_refractory_updates",
        "boundary_source",
        "recordings",
        "selection_policy",
        "provenance",
        "prediction_artifact",
        "endpoint_metrics",
        "metrics",
        "per_recording",
    }
    if set(report) != expected_report_keys:
        raise GateError(f"{report_path}: selection report schema drifted")
    arm, seed = report.get("arm"), report.get("seed")
    if (
        report.get("artifact_version") != ARTIFACT_VERSION
        or report.get("experiment") != EXPERIMENT
        or arm not in ARMS
        or seed not in SEEDS
        or isinstance(seed, bool)
        or report.get("split") != "train_subject_selection"
        or report.get("protocol_id") != PROTOCOL_ID
        or report.get("boundary_source") != "local_rgb_expert"
        or report.get("recordings") != 4
        or report.get("window") != 45
        or report.get("stride") != 15
        or report.get("decoder_sustain") != 2
        or report.get("boundary_threshold") != 0.5
        or report.get("decoder_refractory_updates") != 1
    ):
        raise GateError(f"{report_path}: registered report contract drifted")

    run = Path(report["run"]).resolve()
    config_path = run / "config.json"
    history_path = run / "history.json"
    checkpoint_path = run / "best.pt"
    normalization_path = run / "normalization.npz"
    config = json.loads(config_path.read_text())
    history = json.loads(history_path.read_text())
    sequence_index_path = Path(config["embeddings"]).resolve() / "sequence_index.json"
    sequence_index = json.loads(sequence_index_path.read_text())
    local_config = json.loads(
        (Path(config["local_rgb"]).resolve() / "cache_config.json").read_text()
    )
    embedding_config = json.loads(
        (Path(config["embeddings"]).resolve() / "embedding_config.json").read_text()
    )
    protocol = protocol_contract(sequence_index)
    partitions = protocol_partitions(sequence_index)
    role = config.get("n3_role_contract", {})
    expected_role = {
        "fit_subjects": sorted(partitions["fit"]["subjects"]),
        "checkpoint_role": "calibration",
        "checkpoint_subjects": sorted(partitions["calibration"]["subjects"]),
        "one_shot_selection_subjects": sorted(partitions["selection"]["subjects"]),
        "selection_rows_used_for_optimizer_or_checkpointing": False,
        "protected_final_arrays_opened": False,
    }
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != EXPERIMENT
        or config.get("registered_run") is not True
        or config.get("arm") != arm
        or config.get("seed") != seed
        or config.get("batch_size") != 256
        or config.get("learning_rate") != 1e-3
        or config.get("weight_decay") != 1e-4
        or config.get("hidden_dim") != 128
        or config.get("dropout") != 0.2
        or config.get("context_updates") != 13
        or config.get("feature_dim") != (1536 if arm == "ordered_cls" else 578)
        or config.get("transform_contract") != TRANSFORM_CONTRACT[arm]
        or config.get("feature_provenance", {}).get("transforms")
        != TRANSFORM_CONTRACT
        or config.get("protocol") != protocol
        or report.get("protocol") != protocol
        or local_config.get("protocol") != protocol
        or embedding_config.get("protocol") != protocol
        or Path(report["data"]).resolve() != _source_data_path(embedding_config)
        or role != expected_role
        or report.get("n3_role_contract") != expected_role
        or report.get("selection_policy")
        != {
            "selection_inference_count": 1,
            "selection_metrics_used_for_training_or_checkpointing": False,
            "selection_metrics_used_for_hyperparameter_choice": False,
            "protected_final_arrays_opened": False,
        }
    ):
        raise GateError(f"{report_path}: run roles or one-shot selection policy drifted")
    _false_access_contract(config, "config")
    _false_access_contract(report, "report")
    _false_access_contract(local_config, "localized_rgb_cache")
    _false_access_contract(embedding_config, "embedding_cache")
    validate_training_history(history, config, run)

    provenance = report.get("provenance", {})
    _require_hash(config_path, provenance.get("config_sha256"), cache, "config")
    _require_hash(history_path, provenance.get("history_sha256"), cache, "history")
    _require_hash(checkpoint_path, provenance.get("checkpoint_sha256"), cache, "checkpoint")
    _require_hash(normalization_path, provenance.get("normalization_sha256"), cache, "normalization")
    _require_hash(history_path, config.get("history_sha256"), cache, "config history")
    _require_hash(checkpoint_path, config.get("best_checkpoint_sha256"), cache, "config checkpoint")
    _require_hash(normalization_path, config.get("normalization_sha256"), cache, "config normalization")
    _require_hash(
        Path(config["local_rgb"]).resolve() / "cache_config.json",
        provenance.get("cache_config_sha256"),
        cache,
        "cache config",
    )
    index_contract = provenance.get("sequence_index", {})
    if Path(index_contract.get("path", "")).resolve() != sequence_index_path:
        raise GateError(f"{report_path}: sequence-index path drifted")
    _require_hash(sequence_index_path, index_contract.get("sha256"), cache, "sequence index")
    if provenance.get("feature_provenance") != config.get("feature_provenance"):
        raise GateError(f"{report_path}: feature provenance drifted")
    _validate_input_hashes(config, cache)

    prediction_contract = report.get("prediction_artifact", {})
    if (
        set(prediction_contract) != {"artifact_version", "path", "sha256", "updates"}
        or prediction_contract.get("artifact_version") != ARTIFACT_VERSION
        or prediction_contract.get("updates") != 3357
    ):
        raise GateError(f"{report_path}: prediction contract drifted")
    prediction_path = _direct_artifact(report_path, prediction_contract["path"])
    _require_hash(prediction_path, prediction_contract["sha256"], cache, "prediction")
    with np.load(prediction_path, allow_pickle=False) as values:
        required = {
            "class_probabilities",
            "boundary_probabilities",
            "decoded_class_ids",
            "target_class_ids",
            "boundary_targets",
            "sequence_recordings",
        }
        if not required.issubset(values.files):
            raise GateError(f"{report_path}: RGB prediction arrays are incomplete")
        recordings = [str(value) for value in np.asarray(values["sequence_recordings"])]
    if recordings != protocol["selection_recordings"] or any(
        recording[:3] not in {"P15", "P16"} for recording in recordings
    ):
        raise GateError(f"{report_path}: prediction recordings are outside selection")

    audit_path = _direct_artifact(report_path, "selection_audit.json")
    receipt_path = _direct_artifact(report_path, "selection_evaluation_receipt.json")
    if (report_path.parent / ".selection_evaluation.lock").exists():
        raise GateError(f"{report_path}: selection evaluation is still locked")
    receipt = json.loads(receipt_path.read_text())
    validate_receipt(
        report_path,
        report,
        config_path,
        prediction_path,
        audit_path,
        receipt,
        cache,
    )
    claim_path = run / "selection_evaluation_claim.json"
    if not claim_path.is_file():
        raise GateError(f"{run}: persistent selection-evaluation claim is missing")
    claim = json.loads(claim_path.read_text())
    validate_claim(
        claim,
        run,
        report_path.parent,
        config_path,
        report_path,
        prediction_path,
        receipt_path,
        cache,
    )
    source_data = Path(report["data"]).resolve()
    audit = audit_stream_predictions(
        prediction_path,
        report_path,
        sequence_index_path,
        source_data,
        bootstrap_samples=1,
        seed=seed,
    )
    return {
        "arm": arm,
        "seed": seed,
        "report": str(report_path),
        "run": str(run),
        "audit": audit,
        "hashes": {
            "report_sha256": _sha(report_path, cache),
            "prediction_sha256": _sha(prediction_path, cache),
            "persisted_audit_sha256": _sha(audit_path, cache),
            "receipt_sha256": _sha(receipt_path, cache),
            "config_sha256": _sha(config_path, cache),
            "history_sha256": _sha(history_path, cache),
            "checkpoint_sha256": _sha(checkpoint_path, cache),
            "normalization_sha256": _sha(normalization_path, cache),
            "selection_claim_sha256": _sha(claim_path, cache),
        },
        "recomputed_audit_provenance": audit["provenance"],
        "common_contract": {
            "local_rgb": str(Path(config["local_rgb"]).resolve()),
            "embeddings": str(Path(config["embeddings"]).resolve()),
            "source_data": str(source_data),
            "protocol": protocol,
            "input_hashes": config["input_hashes"],
            "feature_provenance": config["feature_provenance"],
        },
    }


def _f1(counts: dict) -> float:
    tp, fp, fn = (int(counts[name]) for name in ("tp", "fp", "fn"))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def _pooled_f1(rows: list[dict], recordings: list[str]) -> float:
    counts = {
        name: sum(
            int(row["deployed"]["f1_counts"]["50"][name])
            for row in rows
            if row["recording"] in recordings
        )
        for name in ("tp", "fp", "fn")
    }
    return _f1(counts)


def summarize_audits(indexed: dict[tuple[str, int], dict]) -> dict:
    validate_run_grid(
        {"arm": arm, "seed": seed} for arm, seed in indexed
    )
    run_metrics = {}
    expected_recordings = None
    for key, value in indexed.items():
        audit = value.get("audit", value)
        deployed = audit["metrics"]["deployed_decoded"]
        rows = audit["per_recording"]
        recordings = [row["recording"] for row in rows]
        if len(recordings) != 4 or len(set(recordings)) != 4:
            raise GateError(f"{key}: selection audit must contain four unique recordings")
        if expected_recordings is None:
            expected_recordings = recordings
        elif recordings != expected_recordings:
            raise GateError(f"{key}: selection recording order drifted")
        if {name[:3] for name in recordings} != {"P15", "P16"}:
            raise GateError(f"{key}: selection audit must pool P15 and P16")
        class_rows = {
            int(row["class_id"]): row
            for row in audit["metrics"]["per_class_segment_iou_50"]
        }
        family_recall, family_support = {}, {}
        for family in FAMILIES:
            if any(class_id not in class_rows for class_id in family):
                raise GateError(f"{key}: missing family class rows for {family}")
            recalls, supports = [], []
            for class_id in family:
                row = class_rows[class_id]
                support = int(row["tp"]) + int(row["fn"])
                if support <= 0:
                    raise GateError(f"{key}: missing selection support for class {class_id}")
                supports.append(support)
                recalls.append(int(row["tp"]) / support)
            name = f"{family[0]}/{family[1]}"
            family_recall[name] = float(np.mean(recalls))
            family_support[name] = dict(zip((str(value) for value in family), supports))
        per_recording = {
            recording: _pooled_f1(rows, [recording]) for recording in recordings
        }
        per_subject = {
            subject: _pooled_f1(
                rows, [recording for recording in recordings if recording[:3] == subject]
            )
            for subject in ("P15", "P16")
        }
        run_metrics[key] = {
            "f1_50": float(deployed["f1_50"]),
            "frame_macro_f1": float(deployed["frame_macro_f1"]),
            "edit_score": float(deployed["edit_score"]),
            "per_recording_f1_50": per_recording,
            "per_subject_pooled_f1_50": per_subject,
            "family_unweighted_class_recall_iou_50": family_recall,
            "family_class_support": family_support,
        }

    means = {}
    for arm in ARMS:
        arms = [run_metrics[(arm, seed)] for seed in SEEDS]
        means[arm] = {
            name: float(np.mean([row[name] for row in arms]))
            for name in ("f1_50", "frame_macro_f1", "edit_score")
        }
    candidate = "ordered_grid_position"
    comparisons = {}
    for baseline in ("ordered_cls", "history_shuffle"):
        comparisons[baseline] = {
            name: means[candidate][name] - means[baseline][name]
            for name in ("f1_50", "frame_macro_f1", "edit_score")
        }
        comparisons[baseline]["per_subject_pooled_f1_50_delta"] = {
            subject: float(
                np.mean(
                    [
                        run_metrics[(candidate, seed)]["per_subject_pooled_f1_50"][subject]
                        - run_metrics[(baseline, seed)]["per_subject_pooled_f1_50"][subject]
                        for seed in SEEDS
                    ]
                )
            )
            for subject in ("P15", "P16")
        }
        comparisons[baseline]["per_recording_f1_50_delta"] = {
            recording: float(
                np.mean(
                    [
                        run_metrics[(candidate, seed)]["per_recording_f1_50"][recording]
                        - run_metrics[(baseline, seed)]["per_recording_f1_50"][recording]
                        for seed in SEEDS
                    ]
                )
            )
            for recording in expected_recordings
        }
    comparisons["ordered_cls"]["family_unweighted_class_recall_iou_50_delta"] = {
        family: float(
            np.mean(
                [
                    run_metrics[(candidate, seed)]["family_unweighted_class_recall_iou_50"][family]
                    - run_metrics[("ordered_cls", seed)]["family_unweighted_class_recall_iou_50"][family]
                    for seed in SEEDS
                ]
            )
        )
        for family in ("2/3", "4/5", "8/9")
    }
    return {"run_metrics": run_metrics, "mean_metrics": means, "comparisons": comparisons}


def promotion_checks(summary: dict) -> dict[str, bool]:
    comparisons = summary["comparisons"]
    checks = {}
    for baseline in ("ordered_cls", "history_shuffle"):
        values = comparisons[baseline]
        checks[f"f1_50_vs_{baseline}_at_least_plus_0_010"] = (
            values["f1_50"] >= THRESHOLDS["f1_50_delta"] - TOLERANCE
        )
        checks[f"frame_macro_f1_vs_{baseline}_no_worse_than_minus_0_005"] = (
            values["frame_macro_f1"]
            >= THRESHOLDS["frame_macro_f1_delta"] - TOLERANCE
        )
        checks[f"edit_score_vs_{baseline}_no_worse_than_minus_1_0"] = (
            values["edit_score"] >= THRESHOLDS["edit_score_delta"] - TOLERANCE
        )
        for subject in ("P15", "P16"):
            checks[f"{subject.lower()}_pooled_f1_50_vs_{baseline}_nonnegative"] = (
                values["per_subject_pooled_f1_50_delta"][subject]
                >= -TOLERANCE
            )
        checks[f"at_least_3_of_4_recordings_vs_{baseline}_nonnegative"] = sum(
            value >= -TOLERANCE
            for value in values["per_recording_f1_50_delta"].values()
        ) >= THRESHOLDS["nonnegative_recordings"]
    family_deltas = comparisons["ordered_cls"][
        "family_unweighted_class_recall_iou_50_delta"
    ]
    checks["at_least_2_of_3_families_vs_ordered_cls_at_least_plus_0_020"] = sum(
        value >= THRESHOLDS["family_recall_delta"] - TOLERANCE
        for value in family_deltas.values()
    ) >= THRESHOLDS["improved_families"]
    return checks


def validate_common_contract(indexed: dict[tuple[str, int], dict]) -> dict:
    first_key = (ARMS[0], SEEDS[0])
    expected = indexed[first_key].get("common_contract")
    if not isinstance(expected, dict):
        raise GateError(f"{first_key}: common data/provenance contract is missing")
    for key, value in indexed.items():
        if value.get("common_contract") != expected:
            raise GateError(f"{key}: common data/provenance contract drifted")
    return expected


def check_gate(report_paths: list[Path]) -> dict:
    hash_cache: dict[Path, str] = {}
    evidence = [_load_evidence(Path(path), hash_cache) for path in report_paths]
    indexed_evidence = validate_run_grid(evidence)
    common_contract = validate_common_contract(indexed_evidence)
    indexed_audits = {key: value["audit"] for key, value in indexed_evidence.items()}
    summary = summarize_audits(indexed_audits)
    checks = promotion_checks(summary)
    passed = all(checks.values())
    serializable_run_metrics = {
        f"{arm}/seed_{seed}": metrics
        for (arm, seed), metrics in summary["run_metrics"].items()
    }
    return {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "registered_grid": {"arms": list(ARMS), "seeds": list(SEEDS), "runs": 10},
        "thresholds": THRESHOLDS,
        "metrics_recomputed_from_prediction_artifacts": True,
        "recomputed_run_metrics": serializable_run_metrics,
        "mean_metrics": summary["mean_metrics"],
        "comparisons": summary["comparisons"],
        "checks": checks,
        "passed": passed,
        "decision": "proceed_to_n4" if passed else "stop_rgb_branch_no_fusion",
        "protected_final_arrays_opened": False,
        "common_data_provenance": common_contract,
        "evidence": {
            f"{arm}/seed_{seed}": {
                "report": value["report"],
                "run": value["run"],
                "hashes": value["hashes"],
                "recomputed_audit_provenance": value["recomputed_audit_provenance"],
            }
            for (arm, seed), value in indexed_evidence.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = check_gate([Path(path) for path in args.report])
    atomic_write_json(Path(args.out), result)
    print(json.dumps({"passed": result["passed"], "decision": result["decision"], "checks": result["checks"]}, indent=2))
    if not result["passed"]:
        raise SystemExit("FAIL: Phase 21 localized-RGB promotion gate did not pass")


if __name__ == "__main__":
    main()
