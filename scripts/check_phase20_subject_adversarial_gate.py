#!/usr/bin/env python3
"""Hardened promotion gate for the Phase 20 subject-invariance diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import phase20_eval_subject_adversarial as evaluation
from har.protocol import protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import endpoint_subset_metrics


ARTIFACT_VERSION = 1
ACCURACY_THRESHOLD = 0.01
MACRO_F1_THRESHOLD = 0.01
TOLERANCE = 1e-10


def _safe_artifact_path(report_path: Path, raw_path: str) -> Path:
    path = Path(raw_path).resolve()
    root = report_path.parent.resolve()
    if path.parent != root:
        raise ValueError("prediction artifact must be directly beneath the report directory")
    if not path.is_file():
        raise ValueError("prediction artifact is missing")
    return path


def _class_recall(labels: np.ndarray, predictions: np.ndarray, mask: np.ndarray, class_id: int) -> float:
    selected = mask & (labels == class_id)
    if not selected.any():
        raise ValueError(f"selection has no support for directional class {class_id}")
    return float(np.mean(predictions[selected] == class_id))


def check_gate(report_path: Path) -> dict:
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    if set(report) != {
        "artifact_version",
        "experiment",
        "seed",
        "protocol",
        "variants",
        "deltas",
        "historical_control_compatibility",
        "runs",
        "prediction_artifact",
        "provenance",
    }:
        raise ValueError("endpoint report fields violate the frozen schema")
    if report["artifact_version"] != ARTIFACT_VERSION or report["seed"] != 0:
        raise ValueError("endpoint report version or seed drifted")
    if report["experiment"] != evaluation.EXPERIMENT:
        raise ValueError("endpoint report experiment drifted")
    if report["provenance"] != {
        **report["provenance"],
        "protected_final_arrays_opened": False,
        "selection_rows_used_by_optimizer": False,
    }:
        raise ValueError("endpoint report admits protected or selection optimizer use")
    historical_checkpoint = evaluation.HISTORICAL_RUN.resolve() / "best.pt"
    historical_predictions_path = (
        evaluation.HISTORICAL_EVAL.resolve() / "endpoint_predictions.npz"
    )
    runs = {name: Path(report["runs"][name]["path"]).resolve() for name in ("control", "adversarial")}
    data = Path(json.loads((runs["control"] / "config.json").read_text())["data"]).resolve()
    sequence_index = json.loads((data / "sequence_index.json").read_text())
    protocol = protocol_contract(sequence_index)
    partitions = protocol_partitions(sequence_index)
    if report["protocol"] != protocol:
        raise ValueError("report protocol drifted")
    configs, histories = {}, {}
    for name in ("control", "adversarial"):
        configs[name], histories[name] = evaluation.validate_run(
            runs[name], name, data, protocol
        )
        for file_name, report_key in (
            ("config.json", "config_sha256"),
            ("history.json", "history_sha256"),
            ("train_state.pt", "train_state_sha256"),
            ("endpoint.pt", "endpoint_sha256"),
        ):
            if sha256_file(runs[name] / file_name) != report["runs"][name][report_key]:
                raise ValueError(f"reported {name} {file_name} hash drifted")
    if configs["control"]["initial_action_state_sha256"] != configs["adversarial"]["initial_action_state_sha256"]:
        raise ValueError("paired action initialization drifted")
    if configs["control"]["initial_subject_state_sha256"] != configs["adversarial"]["initial_subject_state_sha256"]:
        raise ValueError("paired subject initialization drifted")
    if [row["fit_order_sha256"] for row in histories["control"]] != [
        row["fit_order_sha256"] for row in histories["adversarial"]
    ]:
        raise ValueError("paired fit-row orders drifted")

    artifact = _safe_artifact_path(report_path, report["prediction_artifact"]["path"])
    if sha256_file(artifact) != report["prediction_artifact"]["sha256"]:
        raise ValueError("prediction artifact hash drifted")
    expected_keys = {
        "artifact_version",
        "target_class_ids",
        "control_class_probabilities",
        "adversarial_class_probabilities",
        "control_predicted_class_ids",
        "adversarial_predicted_class_ids",
        "fit_mask",
        "selection_mask",
        "mixed_window_mask",
        "action_to_action_mask",
        "selection_subject_ids",
        "protocol_id",
        "train_npz_sha256",
        "sequence_index_sha256",
        "control_config_sha256",
        "adversarial_config_sha256",
        "control_endpoint_sha256",
        "adversarial_endpoint_sha256",
    }
    with np.load(artifact, allow_pickle=False) as values:
        if set(values.files) != expected_keys:
            raise ValueError("prediction artifact fields violate the frozen schema")
        if values["artifact_version"].shape != () or int(values["artifact_version"]) != ARTIFACT_VERSION:
            raise ValueError("prediction artifact version drifted")
        labels = np.asarray(values["target_class_ids"])
        control = np.asarray(values["control_predicted_class_ids"])
        adversarial = np.asarray(values["adversarial_predicted_class_ids"])
        fit_mask = np.asarray(values["fit_mask"])
        selection_mask = np.asarray(values["selection_mask"])
        mixed_mask = np.asarray(values["mixed_window_mask"])
        action_mask = np.asarray(values["action_to_action_mask"])
        subject_ids = np.asarray(values["selection_subject_ids"])
        control_probabilities = np.asarray(values["control_class_probabilities"])
        adversarial_probabilities = np.asarray(values["adversarial_class_probabilities"])
        scalar_hashes = {
            name: str(np.asarray(values[name]).item())
            for name in (
                "train_npz_sha256",
                "sequence_index_sha256",
                "control_config_sha256",
                "adversarial_config_sha256",
                "control_endpoint_sha256",
                "adversarial_endpoint_sha256",
            )
        }
        if str(np.asarray(values["protocol_id"]).item()) != evaluation.PROTOCOL_ID:
            raise ValueError("prediction protocol ID drifted")
    n = len(labels)
    if labels.dtype != np.int64 or control.dtype != np.int64 or adversarial.dtype != np.int64:
        raise ValueError("target and prediction IDs must be int64")
    if (
        fit_mask.dtype != bool
        or selection_mask.dtype != bool
        or mixed_mask.dtype != bool
        or action_mask.dtype != bool
        or subject_ids.dtype.kind != "U"
    ):
        raise ValueError("prediction masks or subject IDs have invalid dtypes")
    if any(
        value.shape != labels.shape
        for value in (
            control,
            adversarial,
            fit_mask,
            selection_mask,
            mixed_mask,
            action_mask,
            subject_ids,
        )
    ):
        raise ValueError("prediction rows are not aligned")
    if control_probabilities.shape != (n, evaluation.NUM_CLASSES) or adversarial_probabilities.shape != (n, evaluation.NUM_CLASSES):
        raise ValueError("class probabilities have invalid shape")
    if not np.isfinite(control_probabilities).all() or not np.isfinite(adversarial_probabilities).all():
        raise ValueError("class probabilities contain non-finite values")
    if not np.array_equal(control, control_probabilities.argmax(1)) or not np.array_equal(adversarial, adversarial_probabilities.argmax(1)):
        raise ValueError("predicted IDs do not match probabilities")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        source_labels = np.asarray(values["y"], dtype=np.int64)
    if not np.array_equal(labels, source_labels):
        raise ValueError("prediction targets do not match source labels")
    expected_fit_mask = np.zeros(n, dtype=bool)
    expected_fit_mask[partitions["fit"]["indices"]] = True
    expected_selection_mask = np.zeros(n, dtype=bool)
    expected_selection_mask[partitions["selection"]["indices"]] = True
    expected_subject_ids = np.full(n, "", dtype="U3")
    for sequence in partitions["selection"]["sequences"]:
        expected_subject_ids[
            int(sequence["start"]) : int(sequence["stop"])
        ] = sequence["recording"][:3]
    if (
        not np.array_equal(fit_mask, expected_fit_mask)
        or not np.array_equal(selection_mask, expected_selection_mask)
        or not np.array_equal(subject_ids, expected_subject_ids)
        or int(fit_mask.sum()) != evaluation.FIT_ROWS
        or int(selection_mask.sum()) != 3357
    ):
        raise ValueError("fit, selection, or subject-row mapping drifted")
    current_hashes = {
        "train_npz_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "control_config_sha256": sha256_file(runs["control"] / "config.json"),
        "adversarial_config_sha256": sha256_file(runs["adversarial"] / "config.json"),
        "control_endpoint_sha256": sha256_file(runs["control"] / "endpoint.pt"),
        "adversarial_endpoint_sha256": sha256_file(runs["adversarial"] / "endpoint.pt"),
    }
    if scalar_hashes != current_hashes:
        raise ValueError("prediction artifact provenance hashes drifted")
    protected_streams = frozenset(
        evaluation.phase19._safe_stream_path(data, row["stream"])
        for row in sequence_index["splits"]["val"]
    )
    expected_mixed_mask, expected_action_mask, source_streams = (
        evaluation.phase19._context_masks(
            data,
            sequence_index["splits"]["train"],
            source_labels,
            protected_streams,
        )
    )
    if not np.array_equal(mixed_mask, expected_mixed_mask) or not np.array_equal(
        action_mask, expected_action_mask
    ):
        raise ValueError("mixed-window diagnostic masks drifted")
    historical_state = torch.load(
        historical_checkpoint, map_location="cpu", weights_only=True
    )
    control_state = torch.load(
        runs["control"] / "endpoint.pt", map_location="cpu", weights_only=True
    )
    checkpoint_tensor_exact = evaluation._state_dict_equal(
        control_state, historical_state
    )
    checkpoint_max_abs_difference = evaluation._state_dict_max_abs_difference(
        control_state, historical_state
    )
    with np.load(historical_predictions_path, allow_pickle=False) as values:
        required_historical = {
            "class_probabilities",
            "predicted_class_ids",
            "target_class_ids",
            "selection_mask",
            "protocol_id",
            "train_npz_sha256",
            "sequence_index_sha256",
            "source_checkpoint_sha256",
        }
        if not required_historical.issubset(values.files):
            raise ValueError("historical prediction artifact is incomplete")
        historical_predictions = np.asarray(
            values["predicted_class_ids"], dtype=np.int64
        )
        historical_targets = np.asarray(values["target_class_ids"], dtype=np.int64)
        historical_mask = np.asarray(values["selection_mask"])
        historical_protocol_id = str(np.asarray(values["protocol_id"]).item())
        historical_train_sha256 = str(
            np.asarray(values["train_npz_sha256"]).item()
        )
        historical_index_sha256 = str(
            np.asarray(values["sequence_index_sha256"]).item()
        )
        historical_checkpoint_sha256 = str(
            np.asarray(values["source_checkpoint_sha256"]).item()
        )
    if (
        historical_predictions.shape != labels.shape
        or not np.array_equal(historical_targets, labels)
        or historical_mask.dtype != bool
        or not np.array_equal(historical_mask, selection_mask)
        or historical_protocol_id != evaluation.PROTOCOL_ID
        or historical_train_sha256 != current_hashes["train_npz_sha256"]
        or historical_index_sha256 != current_hashes["sequence_index_sha256"]
        or historical_checkpoint_sha256 != sha256_file(historical_checkpoint)
    ):
        raise ValueError("historical prediction alignment or provenance drifted")
    expected_provenance = {
        "train_sha256": current_hashes["train_npz_sha256"],
        "sequence_index_sha256": current_hashes["sequence_index_sha256"],
        "classes_sha256": sha256_file(data / "classes.json"),
        "source_stream_manifest_sha256": evaluation._json_sha256(source_streams),
        "protected_final_arrays_opened": False,
        "selection_rows_used_by_optimizer": False,
    }
    if report["provenance"] != expected_provenance:
        raise ValueError("report provenance drifted")

    metrics = {
        name: endpoint_subset_metrics(labels, prediction, selection_mask, evaluation.NUM_CLASSES)
        for name, prediction in (("control", control), ("adversarial", adversarial))
    }
    historical_metrics = endpoint_subset_metrics(
        labels, historical_predictions, selection_mask, evaluation.NUM_CLASSES
    )
    historical_history = json.loads(
        (evaluation.HISTORICAL_RUN.resolve() / "history.json").read_text()
    )
    if not isinstance(historical_history, list) or len(historical_history) <= 44:
        raise ValueError("historical control history is incomplete")
    historical_epoch0 = historical_history[0]
    control_epoch0 = histories["control"][0]
    prediction_agreement = float(
        np.mean(control[selection_mask] == historical_predictions[selection_mask])
    )
    historical_checks = {
        "epoch0_accuracy_exact": control_epoch0["action_accuracy"]
        == historical_epoch0["train_acc"],
        "epoch0_loss_within_1e_6": abs(
            control_epoch0["action_loss"] - historical_epoch0["train_loss"]
        )
        <= evaluation.HISTORICAL_EPOCH0_LOSS_TOLERANCE,
        "selection_accuracy_within_0_01": abs(
            metrics["control"]["accuracy"] - historical_metrics["accuracy"]
        )
        <= evaluation.HISTORICAL_METRIC_TOLERANCE,
        "selection_macro_f1_within_0_01": abs(
            metrics["control"]["macro_f1"] - historical_metrics["macro_f1"]
        )
        <= evaluation.HISTORICAL_METRIC_TOLERANCE,
        "selection_prediction_agreement_at_least_0_90": (
            prediction_agreement >= evaluation.HISTORICAL_PREDICTION_AGREEMENT
        ),
    }
    expected_historical = {
        "amendment": "fit_only_paired_control_historical_compatibility_v1",
        "checkpoint_path": str(historical_checkpoint),
        "checkpoint_sha256": sha256_file(historical_checkpoint),
        "checkpoint_tensor_exact_diagnostic": checkpoint_tensor_exact,
        "checkpoint_max_abs_difference_diagnostic": checkpoint_max_abs_difference,
        "prediction_path": str(historical_predictions_path),
        "prediction_sha256": sha256_file(historical_predictions_path),
        "historical_epoch0": {
            "action_loss": historical_epoch0["train_loss"],
            "action_accuracy": historical_epoch0["train_acc"],
        },
        "control_epoch0": {
            "action_loss": control_epoch0["action_loss"],
            "action_accuracy": control_epoch0["action_accuracy"],
        },
        "historical_selection": {
            "accuracy": historical_metrics["accuracy"],
            "macro_f1": historical_metrics["macro_f1"],
        },
        "control_selection": {
            "accuracy": metrics["control"]["accuracy"],
            "macro_f1": metrics["control"]["macro_f1"],
        },
        "selection_prediction_agreement": prediction_agreement,
        "checks": historical_checks,
        "passes": all(historical_checks.values()),
    }
    if report["historical_control_compatibility"] != expected_historical:
        raise ValueError("reported historical compatibility evidence drifted")
    per_subject = {
        name: {
            subject: float(np.mean(labels[subject_ids == subject] == prediction[subject_ids == subject]))
            for subject in ("P15", "P16")
        }
        for name, prediction in (("control", control), ("adversarial", adversarial))
    }
    directional = {
        name: {
            str(class_id): _class_recall(labels, prediction, selection_mask, class_id)
            for class_id in (4, 5)
        }
        for name, prediction in (("control", control), ("adversarial", adversarial))
    }
    direction_confusions = {
        name: evaluation._direction_confusions(labels, prediction, selection_mask)
        for name, prediction in (("control", control), ("adversarial", adversarial))
    }
    for name in ("control", "adversarial"):
        persisted = report["variants"][name]
        for metric in ("accuracy", "macro_f1"):
            if abs(metrics[name][metric] - persisted["metrics"]["selection"][metric]) > 1e-15:
                raise ValueError(f"reported {name} selection {metric} drifted")
        if per_subject[name] != persisted["per_subject_selection_accuracy"]:
            raise ValueError(f"reported {name} subject metrics drifted")
        for class_id in ("4", "5"):
            if abs(directional[name][class_id] - persisted["selection_class_recall"][class_id]) > 1e-15:
                raise ValueError(f"reported {name} directional recall drifted")
        if direction_confusions[name] != persisted["selection_direction_confusions"]:
            raise ValueError(f"reported {name} directional confusions drifted")
    deltas = {
        "selection_accuracy": metrics["adversarial"]["accuracy"] - metrics["control"]["accuracy"],
        "selection_macro_f1": metrics["adversarial"]["macro_f1"] - metrics["control"]["macro_f1"],
        "per_subject_selection_accuracy": {
            subject: per_subject["adversarial"][subject] - per_subject["control"][subject]
            for subject in ("P15", "P16")
        },
        "directional_class_recall": {
            class_id: directional["adversarial"][class_id] - directional["control"][class_id]
            for class_id in ("4", "5")
        },
    }
    if deltas != report["deltas"]:
        raise ValueError("reported deltas do not match aligned predictions")
    promotion_checks = {
        "selection_accuracy_delta_at_least_0_01": deltas["selection_accuracy"] >= ACCURACY_THRESHOLD - TOLERANCE,
        "selection_macro_f1_delta_at_least_0_01": deltas["selection_macro_f1"] >= MACRO_F1_THRESHOLD - TOLERANCE,
        "p15_accuracy_nonnegative": deltas["per_subject_selection_accuracy"]["P15"] >= -TOLERANCE,
        "p16_accuracy_nonnegative": deltas["per_subject_selection_accuracy"]["P16"] >= -TOLERANCE,
        "picking_in_front_recall_nonnegative": deltas["directional_class_recall"]["4"] >= -TOLERANCE,
        "picking_left_recall_nonnegative": deltas["directional_class_recall"]["5"] >= -TOLERANCE,
    }
    historical_compatible = all(historical_checks.values())
    promotion_passes = all(promotion_checks.values())
    passes = historical_compatible and promotion_passes
    return {
        "artifact_version": ARTIFACT_VERSION,
        "seed": 0,
        "thresholds": {
            "selection_accuracy_delta": ACCURACY_THRESHOLD,
            "selection_macro_f1_delta": MACRO_F1_THRESHOLD,
            "per_subject_selection_accuracy_delta": 0.0,
            "directional_class_recall_delta": 0.0,
        },
        "deltas": deltas,
        "historical_compatibility_thresholds": {
            "selection_metric_absolute_delta": evaluation.HISTORICAL_METRIC_TOLERANCE,
            "selection_prediction_agreement": evaluation.HISTORICAL_PREDICTION_AGREEMENT,
            "epoch0_loss_absolute_delta": evaluation.HISTORICAL_EPOCH0_LOSS_TOLERANCE,
        },
        "historical_compatibility_checks": historical_checks,
        "historical_compatible": historical_compatible,
        "checks": promotion_checks,
        "promotion_passes": promotion_passes,
        "passes": passes,
        "decision": (
            "continue_to_temporal_token_gate"
            if passes
            else "stop_subject_invariance_branch"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        result = check_gate(Path(args.report))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 20 subject-invariance gate did not pass")


if __name__ == "__main__":
    main()
