#!/usr/bin/env python3
"""Validate and gate the Phase 20 fit-only MAMP frozen probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

from har.mamp import mamp_model_contract
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import endpoint_subset_metrics


ARTIFACT_VERSION = 1
SEED = 0
SUBJECTS = ("P15", "P16")
TOLERANCE = 1e-10
THRESHOLDS = {
    "selection_accuracy": 0.01,
    "selection_macro_f1": 0.02,
    "per_subject_selection_accuracy": 0.0,
}
OPTIMIZER_ROWS = 18156
OFFICIAL_EPOCHS = 120
FROZEN_RECIPE = {
    "batch_size": 16,
    "accumulation_steps": 4,
    "peak_lr": 1e-3,
    "min_lr": 5e-4,
    "warmup_epochs": 6,
    "weight_decay": 0.05,
    "betas": [0.9, 0.95],
    "mask_ratio": 0.9,
    "mask_temperature": 0.8,
    "augmentation": None,
    "amp": False,
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class GateError(ValueError):
    """Raised when probe evidence does not satisfy its frozen contract."""


def _require_keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise GateError(f"{name} must contain exactly {sorted(expected)}")
    return value


def _require_hash(value, name):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise GateError(f"{name} must be a lowercase SHA256 digest")
    return value


def _exact_contract(actual, expected):
    """Compare JSON-like contracts without Python's bool/int coercion."""

    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _exact_contract(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _exact_contract(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _absolute_resolved_directory(value, name):
    if not isinstance(value, str):
        raise GateError(f"{name} must be an absolute resolved path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise GateError(f"{name} must be an absolute resolved path")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise GateError(f"{name} does not exist") from exc
    if path != resolved or not resolved.is_dir():
        raise GateError(f"{name} must be an absolute resolved directory")
    return resolved


def _safe_child(root, name):
    """Resolve a fixed run artifact without allowing a symlink escape."""

    path = root / name
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise GateError(f"missing pretraining artifact: {name}") from exc
    if root not in resolved.parents or not resolved.is_file():
        raise GateError(f"pretraining artifact escapes its run directory: {name}")
    return resolved


def _safe_prediction_path(report_path, value):
    if not isinstance(value, str):
        raise GateError("prediction_artifact.path must be absolute and resolved")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise GateError("prediction_artifact.path must be absolute and resolved")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise GateError("prediction artifact is missing") from exc
    root = report_path.parent.resolve()
    if path != resolved or root not in resolved.parents or not resolved.is_file():
        raise GateError("prediction artifact must be a file beneath the report directory")
    return resolved


def _safe_indexed_stream(root, value):
    if not isinstance(value, str):
        raise GateError("sequence stream paths must be relative to source_data")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise GateError("sequence stream paths must be relative to source_data")
    resolved = (root / relative).resolve()
    if root not in resolved.parents:
        raise GateError("sequence stream path escapes source_data")
    return resolved


def _same_number(actual, expected, name):
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(float(actual))
        or not math.isclose(float(actual), float(expected), abs_tol=TOLERANCE, rel_tol=0)
    ):
        raise GateError(f"{name} does not reproduce from the prediction artifact")


def _source_row_sha256(indices):
    values = np.ascontiguousarray(indices, dtype="<i8")
    if values.ndim != 1:
        raise GateError("fit indices must be one-dimensional")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _expected_learning_rate(epoch):
    peak = FROZEN_RECIPE["peak_lr"]
    floor = FROZEN_RECIPE["min_lr"]
    warmup = FROZEN_RECIPE["warmup_epochs"]
    if epoch < warmup:
        return peak * (epoch + 1) / warmup
    progress = (epoch - warmup) / (OFFICIAL_EPOCHS - warmup - 1)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def _validate_history(path, optimizer_rows_sha256):
    history = json.loads(path.read_text())
    if not isinstance(history, list) or len(history) != OFFICIAL_EPOCHS:
        raise GateError("pretraining history must contain exactly 120 epochs")
    required = {"epoch", "loss", "lr", "rows", "optimizer_rows_sha256", "seconds"}
    for expected_epoch, row in enumerate(history):
        if not isinstance(row, dict) or set(row) != required:
            raise GateError("pretraining history row contract drifted")
        if (
            not isinstance(row["epoch"], int)
            or isinstance(row["epoch"], bool)
            or row["epoch"] != expected_epoch
            or not isinstance(row["rows"], int)
            or isinstance(row["rows"], bool)
            or row["rows"] != OPTIMIZER_ROWS
            or row["optimizer_rows_sha256"] != optimizer_rows_sha256
        ):
            raise GateError("pretraining history order or optimizer rows drifted")
        for name in ("loss", "lr", "seconds"):
            value = row[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
            ):
                raise GateError(f"pretraining history contains invalid {name}")
        if row["lr"] <= 0 or not math.isclose(
            float(row["lr"]), _expected_learning_rate(expected_epoch),
            abs_tol=TOLERANCE, rel_tol=0,
        ):
            raise GateError("pretraining history learning-rate recipe drifted")
    return history


def _validate_encoder_checkpoints(initial_path, last_path):
    checkpoints = []
    for name, path in (("initial", initial_path), ("last", last_path)):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state:
            raise GateError(f"{name} checkpoint is not an encoder state_dict")
        for key, value in state.items():
            if not isinstance(key, str) or not isinstance(value, torch.Tensor):
                raise GateError(f"{name} checkpoint is not an encoder state_dict")
            if value.is_floating_point() and not torch.isfinite(value).all().item():
                raise GateError(f"{name} checkpoint contains non-finite tensors")
        checkpoints.append(state)
    initial, last = checkpoints
    if tuple(initial) != tuple(last) or any(
        initial[key].shape != last[key].shape
        or initial[key].dtype != last[key].dtype
        for key in initial
    ):
        raise GateError("initial and last encoder checkpoint contracts differ")


def _validate_training_state(path, expected_contract, history):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise GateError("train_state.pt must contain a state dictionary")
    if not _exact_contract(state.get("contract"), expected_contract):
        raise GateError("pretraining resume contract drifted")
    if (
        not isinstance(state.get("epoch"), int)
        or isinstance(state.get("epoch"), bool)
        or state["epoch"] != OFFICIAL_EPOCHS - 1
        or not _exact_contract(state.get("history"), history)
        or not isinstance(state.get("model"), dict)
        or not state["model"]
        or not isinstance(state.get("optimizer"), dict)
    ):
        raise GateError("pretraining train state is incomplete or inconsistent")
    return state


def _validate_metric_row(reported, expected, name):
    _require_keys(reported, ("accuracy", "macro_f1"), name)
    for metric in ("accuracy", "macro_f1"):
        value = reported[metric]
        if expected[metric] is None:
            if value is not None:
                raise GateError(f"{name}.{metric} does not reproduce")
        else:
            _same_number(value, expected[metric], f"{name}.{metric}")


def _subject_ids(sequence_index, rows):
    expected = np.full(rows, "", dtype="U3")
    for sequence in protocol_partitions(sequence_index)["selection"]["sequences"]:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        expected[start:stop] = sequence["recording"][:3]
    return expected


def _load_predictions(path, source_labels, expected_subjects):
    required = {
        "artifact_version",
        "target_class_ids",
        "random_predicted_class_ids",
        "pretrained_predicted_class_ids",
        "selection_subject_ids",
    }
    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != required:
            raise GateError("prediction artifact has an unexpected array contract")
        version = np.asarray(values["artifact_version"])
        targets = np.asarray(values["target_class_ids"])
        random_predictions = np.asarray(values["random_predicted_class_ids"])
        pretrained_predictions = np.asarray(values["pretrained_predicted_class_ids"])
        subjects = np.asarray(values["selection_subject_ids"])
    if (
        version.shape != ()
        or version.dtype != np.int64
        or version.item() != ARTIFACT_VERSION
    ):
        raise GateError("prediction artifact version drifted")
    expected_shape = source_labels.shape
    if (
        targets.dtype != np.int64
        or random_predictions.dtype != np.int64
        or pretrained_predictions.dtype != np.int64
        or targets.shape != expected_shape
        or random_predictions.shape != expected_shape
        or pretrained_predictions.shape != expected_shape
        or subjects.shape != expected_shape
        or subjects.dtype.kind != "U"
    ):
        raise GateError("prediction arrays must use the exact aligned dtypes and shapes")
    if not np.array_equal(targets, source_labels):
        raise GateError("prediction targets do not match train.npz row order")
    if not np.array_equal(subjects, expected_subjects):
        raise GateError("selection subject ids do not match the frozen row contract")
    class_count = int(source_labels.max(initial=-1)) + 1
    if class_count < 1 or any(
        np.any((predictions < 0) | (predictions >= class_count))
        for predictions in (random_predictions, pretrained_predictions)
    ):
        raise GateError("prediction class ids violate the source class contract")
    return random_predictions, pretrained_predictions


def gate_checks(deltas):
    """Apply the registered frozen-probe promotion thresholds."""

    subjects = _require_keys(
        deltas.get("per_subject_selection_accuracy"),
        SUBJECTS,
        "deltas.per_subject_selection_accuracy",
    )
    checks = {
        "selection_accuracy_delta_at_least_0_01": deltas["selection_accuracy"]
        >= THRESHOLDS["selection_accuracy"] - TOLERANCE,
        "selection_macro_f1_delta_at_least_0_02": deltas["selection_macro_f1"]
        >= THRESHOLDS["selection_macro_f1"] - TOLERANCE,
        "selection_accuracy_nonnegative_on_both_subjects": all(
            subjects[subject]
            >= THRESHOLDS["per_subject_selection_accuracy"] - TOLERANCE
            for subject in SUBJECTS
        ),
    }
    passes = all(checks.values())
    return {
        "artifact_version": ARTIFACT_VERSION,
        "seed": SEED,
        "thresholds": {
            "selection_accuracy_delta": THRESHOLDS["selection_accuracy"],
            "selection_macro_f1_delta": THRESHOLDS["selection_macro_f1"],
            "per_subject_selection_accuracy_delta": THRESHOLDS[
                "per_subject_selection_accuracy"
            ],
        },
        "deltas": deltas,
        "checks": checks,
        "passes": passes,
        "decision": "continue_to_paired_endpoint" if passes else "stop_mamp_branch",
    }


def evaluate_report(report_path):
    """Validate a probe report and recompute its complete metric evidence."""

    report_path = Path(report_path).resolve(strict=True)
    report = json.loads(report_path.read_text())
    _require_keys(
        report,
        (
            "artifact_version",
            "protocol",
            "seed",
            "variants",
            "deltas",
            "pretraining",
            "provenance",
            "prediction_artifact",
        ),
        "report",
    )
    if (
        not isinstance(report["artifact_version"], int)
        or isinstance(report["artifact_version"], bool)
        or report["artifact_version"] != ARTIFACT_VERSION
        or not isinstance(report["seed"], int)
        or isinstance(report["seed"], bool)
        or report["seed"] != SEED
    ):
        raise GateError("probe artifact version or seed drifted")

    provenance = _require_keys(
        report["provenance"],
        (
            "source_data",
            "train_sha256",
            "sequence_index_sha256",
            "normalization_sha256",
            "fit_indices_sha256",
        ),
        "provenance",
    )
    source_data = _absolute_resolved_directory(
        provenance["source_data"], "provenance.source_data"
    )
    train_path = _safe_child(source_data, "train.npz")
    index_path = _safe_child(source_data, "sequence_index.json")
    if (
        _require_hash(provenance["train_sha256"], "provenance.train_sha256")
        != sha256_file(train_path)
        or _require_hash(
            provenance["sequence_index_sha256"],
            "provenance.sequence_index_sha256",
        )
        != sha256_file(index_path)
    ):
        raise GateError("source data or sequence index changed")
    sequence_index = json.loads(index_path.read_text())
    protocol = protocol_contract(sequence_index)
    train_streams = [
        _safe_indexed_stream(source_data, row.get("stream"))
        for row in sequence_index["splits"]["train"]
    ]
    protected_streams = {
        _safe_indexed_stream(source_data, row.get("stream"))
        for row in sequence_index["splits"]["val"]
    }
    if (
        len(set(train_streams)) != len(train_streams)
        or protected_streams.intersection(train_streams)
    ):
        raise GateError("train streams alias duplicate or protected-final recordings")
    if (
        not _exact_contract(report["protocol"], protocol)
        or protocol["final_used_for_training_or_checkpointing"] is not False
    ):
        raise GateError("probe protocol does not match the clean frozen contract")

    pretraining = _require_keys(
        report["pretraining"],
        (
            "run",
            "official_recipe",
            "epochs",
            "checkpoint_selection_used",
            "fit_only",
            "protected_final_arrays_opened",
            "final_split_cached",
            "config_sha256",
            "initial_checkpoint_sha256",
            "last_checkpoint_sha256",
            "history_sha256",
            "train_state_sha256",
            "model_contract",
        ),
        "pretraining",
    )
    if (
        pretraining["official_recipe"] is not True
        or not isinstance(pretraining["epochs"], int)
        or isinstance(pretraining["epochs"], bool)
        or pretraining["epochs"] != OFFICIAL_EPOCHS
        or pretraining["checkpoint_selection_used"] is not False
        or pretraining["fit_only"] is not True
        or pretraining["protected_final_arrays_opened"] is not False
        or pretraining["final_split_cached"] is not False
        or not _exact_contract(pretraining["model_contract"], mamp_model_contract())
    ):
        raise GateError("pretraining did not follow the fit-only official recipe")
    run = _absolute_resolved_directory(pretraining["run"], "pretraining.run")
    hashed_run_files = {
        "config_sha256": _safe_child(run, "config.json"),
        "initial_checkpoint_sha256": _safe_child(run, "initial.pt"),
        "last_checkpoint_sha256": _safe_child(run, "last.pt"),
        "normalization_sha256": _safe_child(run, "normalization.npz"),
        "fit_indices_sha256": _safe_child(run, "fit_indices.npy"),
        "history_sha256": _safe_child(run, "history.json"),
        "train_state_sha256": _safe_child(run, "train_state.pt"),
    }
    expected_hashes = {
        "config_sha256": pretraining["config_sha256"],
        "initial_checkpoint_sha256": pretraining["initial_checkpoint_sha256"],
        "last_checkpoint_sha256": pretraining["last_checkpoint_sha256"],
        "normalization_sha256": provenance["normalization_sha256"],
        "fit_indices_sha256": provenance["fit_indices_sha256"],
        "history_sha256": pretraining["history_sha256"],
        "train_state_sha256": pretraining["train_state_sha256"],
    }
    for name, path in hashed_run_files.items():
        if _require_hash(expected_hashes[name], name) != sha256_file(path):
            raise GateError(f"pretraining artifact changed: {path.name}")
    fit_indices = np.load(hashed_run_files["fit_indices_sha256"], allow_pickle=False)
    expected_fit = protocol_partitions(sequence_index)["fit"]["indices"]
    if (
        not isinstance(fit_indices, np.ndarray)
        or fit_indices.dtype != np.int64
        or not np.array_equal(fit_indices, expected_fit)
        or len(fit_indices) != OPTIMIZER_ROWS
    ):
        raise GateError("pretraining fit indices do not match the frozen fit subjects")
    fit_source_rows_sha256 = _source_row_sha256(fit_indices)

    with np.load(
        hashed_run_files["normalization_sha256"], allow_pickle=False
    ) as values:
        if set(values.files) != {"mean", "std"}:
            raise GateError("pretraining normalization contract drifted")
        mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
    if (
        mean.dtype != np.float32
        or std.dtype != np.float32
        or mean.shape != (6,)
        or std.shape != (6,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise GateError("pretraining normalization statistics are invalid")

    config = json.loads(hashed_run_files["config_sha256"].read_text())
    config_provenance = {
        "source_data": str(source_data),
        "train_sha256": provenance["train_sha256"],
        "sequence_index_sha256": provenance["sequence_index_sha256"],
        "fit_indices_sha256": provenance["fit_indices_sha256"],
        "fit_source_rows_sha256": fit_source_rows_sha256,
        "normalization_sha256": provenance["normalization_sha256"],
    }
    required_config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase20_mamp_fit_only",
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol,
        "seed": SEED,
        "epochs": OFFICIAL_EPOCHS,
        "completed_epochs": OFFICIAL_EPOCHS,
        "official_recipe": True,
        "promotion_eligible": True,
        "checkpoint_selection_used": False,
        "checkpoint_policy": "fixed_last_epoch",
        "fit_only": True,
        "optimizer_rows": OPTIMIZER_ROWS,
        "protected_final_arrays_opened": False,
        "final_split_cached": False,
        "development_train_artifact_opened": True,
        "train_archive_physically_contains_reserved_rows": True,
        "train_npz_keys_accessed": ["X"],
        "labels_accessed": False,
        "calibration_or_selection_rows_used_by_optimizer": False,
        "model_contract": mamp_model_contract(),
        "recipe": FROZEN_RECIPE,
        "provenance": config_provenance,
    }
    if not isinstance(config, dict) or any(
        not _exact_contract(config.get(name), value)
        for name, value in required_config.items()
    ):
        raise GateError("live pretraining config drifted from the official recipe")
    if (
        not isinstance(config.get("parameter_count"), int)
        or isinstance(config.get("parameter_count"), bool)
        or config["parameter_count"] < 1
        or config.get("device_type") not in {"cpu", "mps"}
    ):
        raise GateError("live pretraining model or device provenance is invalid")
    for name in (
        "initial_checkpoint_sha256",
        "last_checkpoint_sha256",
        "history_sha256",
        "train_state_sha256",
    ):
        if config.get(name) != sha256_file(hashed_run_files[name]):
            raise GateError(f"live config hash drifted for {name}")

    _validate_encoder_checkpoints(
        hashed_run_files["initial_checkpoint_sha256"],
        hashed_run_files["last_checkpoint_sha256"],
    )
    history = _validate_history(
        hashed_run_files["history_sha256"], fit_source_rows_sha256
    )
    expected_state_contract = {
        "artifact_version": ARTIFACT_VERSION,
        "protocol_id": PROTOCOL_ID,
        "data": str(source_data),
        "out": str(run),
        "seed": SEED,
        "epochs": OFFICIAL_EPOCHS,
        "batch_size": FROZEN_RECIPE["batch_size"],
        "accumulation_steps": FROZEN_RECIPE["accumulation_steps"],
        "lr": FROZEN_RECIPE["peak_lr"],
        "min_lr": FROZEN_RECIPE["min_lr"],
        "warmup_epochs": FROZEN_RECIPE["warmup_epochs"],
        "weight_decay": FROZEN_RECIPE["weight_decay"],
        "betas": FROZEN_RECIPE["betas"],
        "mask_ratio": FROZEN_RECIPE["mask_ratio"],
        "mask_temperature": FROZEN_RECIPE["mask_temperature"],
        "train_sha256": provenance["train_sha256"],
        "sequence_index_sha256": provenance["sequence_index_sha256"],
        "fit_indices_sha256": provenance["fit_indices_sha256"],
        "fit_source_rows_sha256": fit_source_rows_sha256,
        "normalization_sha256": provenance["normalization_sha256"],
        "official_recipe": True,
        "device_type": config["device_type"],
        "model_contract": mamp_model_contract(),
    }
    _validate_training_state(
        hashed_run_files["train_state_sha256"], expected_state_contract, history
    )

    with np.load(train_path, allow_pickle=False) as values:
        if "y" not in values:
            raise GateError("train.npz is missing class targets")
        source_labels = np.asarray(values["y"])
    expected_rows = int(sequence_index["splits"]["train"][-1]["stop"])
    if (
        source_labels.dtype != np.int64
        or source_labels.shape != (expected_rows,)
        or np.any(source_labels < 0)
    ):
        raise GateError("train targets do not match the indexed source rows")

    prediction_contract = _require_keys(
        report["prediction_artifact"], ("path", "sha256"), "prediction_artifact"
    )
    prediction_path = _safe_prediction_path(report_path, prediction_contract["path"])
    if (
        _require_hash(prediction_contract["sha256"], "prediction_artifact.sha256")
        != sha256_file(prediction_path)
    ):
        raise GateError("prediction artifact changed")
    subject_ids = _subject_ids(sequence_index, len(source_labels))
    random_predictions, pretrained_predictions = _load_predictions(
        prediction_path, source_labels, subject_ids
    )

    partitions = protocol_partitions(sequence_index)
    masks = {}
    for role in ("fit", "selection"):
        mask = np.zeros(len(source_labels), dtype=bool)
        mask[partitions[role]["indices"]] = True
        masks[role] = mask
    class_count = int(source_labels.max()) + 1
    variants = _require_keys(report["variants"], ("random", "pretrained"), "variants")
    computed = {}
    for name, predictions in (
        ("random", random_predictions),
        ("pretrained", pretrained_predictions),
    ):
        reported = _require_keys(
            variants[name],
            ("fit", "selection", "per_subject_selection_accuracy"),
            f"variants.{name}",
        )
        computed[name] = {
            role: endpoint_subset_metrics(
                source_labels, predictions, masks[role], class_count
            )
            for role in ("fit", "selection")
        }
        for role in ("fit", "selection"):
            _validate_metric_row(
                reported[role], computed[name][role], f"variants.{name}.{role}"
            )
        reported_subjects = _require_keys(
            reported["per_subject_selection_accuracy"],
            SUBJECTS,
            f"variants.{name}.per_subject_selection_accuracy",
        )
        computed[name]["per_subject_selection_accuracy"] = {}
        for subject in SUBJECTS:
            selected = subject_ids == subject
            accuracy = float(np.mean(source_labels[selected] == predictions[selected]))
            computed[name]["per_subject_selection_accuracy"][subject] = accuracy
            _same_number(
                reported_subjects[subject],
                accuracy,
                f"variants.{name}.per_subject_selection_accuracy.{subject}",
            )

    deltas = {
        "selection_accuracy": computed["pretrained"]["selection"]["accuracy"]
        - computed["random"]["selection"]["accuracy"],
        "selection_macro_f1": computed["pretrained"]["selection"]["macro_f1"]
        - computed["random"]["selection"]["macro_f1"],
        "per_subject_selection_accuracy": {
            subject: computed["pretrained"]["per_subject_selection_accuracy"][subject]
            - computed["random"]["per_subject_selection_accuracy"][subject]
            for subject in SUBJECTS
        },
    }
    reported_deltas = _require_keys(
        report["deltas"],
        ("selection_accuracy", "selection_macro_f1", "per_subject_selection_accuracy"),
        "deltas",
    )
    _same_number(
        reported_deltas["selection_accuracy"],
        deltas["selection_accuracy"],
        "deltas.selection_accuracy",
    )
    _same_number(
        reported_deltas["selection_macro_f1"],
        deltas["selection_macro_f1"],
        "deltas.selection_macro_f1",
    )
    reported_subject_deltas = _require_keys(
        reported_deltas["per_subject_selection_accuracy"],
        SUBJECTS,
        "deltas.per_subject_selection_accuracy",
    )
    for subject in SUBJECTS:
        _same_number(
            reported_subject_deltas[subject],
            deltas["per_subject_selection_accuracy"][subject],
            f"deltas.per_subject_selection_accuracy.{subject}",
        )
    return gate_checks(deltas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        result = evaluate_report(args.report)
    except (OSError, json.JSONDecodeError, GateError, ValueError) as exc:
        print(f"FAIL: invalid Phase 20 MAMP probe evidence: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 20 MAMP frozen probe did not pass")
    print("PASS: Phase 20 MAMP frozen probe")


if __name__ == "__main__":
    main()
