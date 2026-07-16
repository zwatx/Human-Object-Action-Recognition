#!/usr/bin/env python3
"""Evaluate the fixed Phase 20 subject-invariance pair on clean development rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import phase19_eval_encoder as phase19
import phase20_train_subject_adversarial as training
from har.graph import Graph
from har.model import STGCN
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.subject_adversarial import ClassConditionedSubjectHead, grl_schedule


ARTIFACT_VERSION = 1
EXPERIMENT = "phase20_class_conditioned_subject_adversarial"
NUM_CLASSES = 14
FIT_ROWS = 18156
BATCH_SIZE = 32
OPTIMIZER_EPOCHS = 45
SCHEDULER_HORIZON_EPOCHS = 60
HISTORICAL_RUN = Path("outputs/checkpoints/checkpoint_a_endpoint_smoke")
HISTORICAL_EVAL = Path("outputs/phase19/endpoint_eval_stgcn_s0")
HISTORICAL_METRIC_TOLERANCE = 0.01
HISTORICAL_PREDICTION_AGREEMENT = 0.90
HISTORICAL_EPOCH0_LOSS_TOLERANCE = 1e-6


def _json_sha256(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _state_dict_equal(left: dict, right: dict) -> bool:
    return list(left) == list(right) and all(
        left[name].shape == right[name].shape
        and left[name].dtype == right[name].dtype
        and torch.equal(left[name].cpu(), right[name].cpu())
        for name in left
    )


def _state_dict_max_abs_difference(left: dict, right: dict) -> float:
    if list(left) != list(right):
        raise ValueError("historical and control checkpoint fields differ")
    maximum = 0.0
    for name in left:
        if left[name].shape != right[name].shape or left[name].dtype != right[name].dtype:
            raise ValueError(f"historical and control tensor schema differs at {name}")
        if left[name].is_floating_point():
            difference = float(
                (left[name].cpu() - right[name].cpu()).abs().max().item()
            )
        else:
            difference = 0.0 if torch.equal(left[name].cpu(), right[name].cpu()) else math.inf
        maximum = max(maximum, difference)
    return maximum


def _finite_state(state: dict, name: str) -> None:
    for key, value in state.items():
        if torch.is_tensor(value) and value.is_floating_point():
            if not torch.isfinite(value).all():
                raise ValueError(f"{name}.{key} contains non-finite values")


def _finite_tree(value, name: str) -> None:
    if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
    elif isinstance(value, dict):
        for key, child in value.items():
            _finite_tree(child, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _finite_tree(child, f"{name}[{index}]")


def _expected_lr(epoch: int) -> float:
    return 0.05 * (1.0 + math.cos(math.pi * (epoch + 1) / 60.0)) / 2.0


def _expected_grl(arm: str, step: int, total_steps: int) -> float:
    if arm == "control":
        return 0.0
    return grl_schedule(step / (total_steps - 1), gamma=10.0, maximum=1.0)


def validate_run(run: Path, arm: str, data: Path, protocol: dict) -> tuple[dict, list]:
    run = run.resolve()
    config_path, history_path = run / "config.json", run / "history.json"
    config = json.loads(config_path.read_text())
    history = json.loads(history_path.read_text())
    required = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "arm": arm,
        "seed": 0,
        "protocol_id": PROTOCOL_ID,
        "optimizer_epochs": OPTIMIZER_EPOCHS,
        "scheduler_horizon_epochs": SCHEDULER_HORIZON_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": 0.05,
        "weight_decay": 1e-4,
        "momentum": 0.9,
        "nesterov": True,
        "spatial_operator": "stgcn",
        "checkpoint_policy": "fixed_epoch_44",
        "optimizer_rows": FIT_ROWS,
        "selection_rows_used_by_optimizer": False,
        "calibration_rows_used_by_optimizer": False,
        "selection_metrics_used_for_checkpointing": False,
        "protected_final_arrays_opened": False,
        "official_recipe": True,
        "promotion_eligible": True,
        "completed_epochs": OPTIMIZER_EPOCHS,
    }
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f"{arm} config field {key} violates the frozen contract")
    if Path(config.get("out", "")).resolve() != run:
        raise ValueError(f"{arm} output path drifted")
    if Path(config.get("data", "")).resolve() != data or config.get("protocol") != protocol:
        raise ValueError(f"{arm} source or protocol drifted")
    current_sources = {
        "train": sha256_file(data / "train.npz"),
        "sequence_index": sha256_file(data / "sequence_index.json"),
        "classes": sha256_file(data / "classes.json"),
        "parents": sha256_file(data / "parents.json"),
    }
    if config.get("source_sha256") != current_sources:
        raise ValueError(f"{arm} source hashes drifted")
    sequence_index = json.loads((data / "sequence_index.json").read_text())
    fit_indices, subject_targets, subject_map = training.subject_targets_from_protocol(
        sequence_index
    )
    if config.get("subject_map") != subject_map:
        raise ValueError(f"{arm} subject map drifted")
    if config.get("fit_indices_sha256") != training._array_sha256(fit_indices):
        raise ValueError(f"{arm} fit-index contract drifted")
    if config.get("fit_subject_targets_sha256") != training._array_sha256(
        subject_targets
    ):
        raise ValueError(f"{arm} subject-target contract drifted")
    saved_fit = np.load(run / "fit_indices.npy", allow_pickle=False)
    saved_subjects = np.load(run / "fit_subject_targets.npy", allow_pickle=False)
    if not np.array_equal(saved_fit, fit_indices) or not np.array_equal(
        saved_subjects, subject_targets
    ):
        raise ValueError(f"{arm} persisted fit rows or subject targets drifted")
    expected_static_hashes = {
        "initial_checkpoint": sha256_file(run / "initial.pt"),
        "fit_indices": sha256_file(run / "fit_indices.npy"),
        "fit_subject_targets": sha256_file(run / "fit_subject_targets.npy"),
    }
    if config.get("static_artifact_hashes") != expected_static_hashes:
        raise ValueError(f"{arm} static artifact hashes drifted")
    initial = torch.load(run / "initial.pt", map_location="cpu", weights_only=True)
    if set(initial) != {"action_model", "subject_head"}:
        raise ValueError(f"{arm} initial checkpoint schema drifted")
    parents = json.loads((data / "parents.json").read_text())
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    action_schema = STGCN(NUM_CLASSES, graph.A, spatial_operator="stgcn")
    subject_schema = ClassConditionedSubjectHead()
    try:
        action_schema.load_state_dict(initial["action_model"], strict=True)
        subject_schema.load_state_dict(initial["subject_head"], strict=True)
    except RuntimeError as exc:
        raise ValueError(f"{arm} initial checkpoint tensor schema drifted") from exc
    expected_parameter_counts = {
        "action_parameter_count": sum(
            parameter.numel() for parameter in action_schema.parameters()
        ),
        "subject_head_parameter_count": sum(
            parameter.numel() for parameter in subject_schema.parameters()
        ),
    }
    if any(config.get(key) != value for key, value in expected_parameter_counts.items()):
        raise ValueError(f"{arm} parameter-count contract drifted")
    if training._state_dict_sha256(initial["action_model"]) != config.get(
        "initial_action_state_sha256"
    ) or training._state_dict_sha256(initial["subject_head"]) != config.get(
        "initial_subject_state_sha256"
    ):
        raise ValueError(f"{arm} initial checkpoint tensors drifted")
    if config.get("subject_head") != {
        "conditioning": "true_endpoint_class",
        "feature_dim": 256,
        "num_classes": 14,
        "num_subjects": 8,
        "background_included": True,
        "loss": "unweighted_cross_entropy",
    }:
        raise ValueError(f"{arm} subject-head contract drifted")
    expected_maximum = 0.0 if arm == "control" else 1.0
    if config.get("grl") != {
        "control": "zero",
        "treatment": "2/(1+exp(-gamma*progress))-1",
        "gamma": 10.0,
        "maximum": expected_maximum,
        "progress": "global_optimizer_step/(45*num_batches-1)",
    }:
        raise ValueError(f"{arm} GRL contract drifted")
    if not isinstance(history, list) or len(history) != OPTIMIZER_EPOCHS:
        raise ValueError(f"{arm} history is incomplete")
    batches = math.ceil(FIT_ROWS / BATCH_SIZE)
    total_steps = OPTIMIZER_EPOCHS * batches
    row_keys = {
        "epoch",
        "action_loss",
        "action_accuracy",
        "subject_loss",
        "subject_accuracy",
        "grl_first",
        "grl_last",
        "lr",
        "rows",
        "fit_order_sha256",
        "seconds",
    }
    for epoch, row in enumerate(history):
        if set(row) != row_keys or row["epoch"] != epoch or row["rows"] != FIT_ROWS:
            raise ValueError(f"{arm} history row {epoch} violates its schema")
        if not all(
            math.isfinite(float(row[name]))
            for name in (
                "action_loss",
                "action_accuracy",
                "subject_loss",
                "subject_accuracy",
                "grl_first",
                "grl_last",
                "lr",
                "seconds",
            )
        ):
            raise ValueError(f"{arm} history row {epoch} is non-finite")
        first_step, last_step = epoch * batches, (epoch + 1) * batches - 1
        if abs(row["grl_first"] - _expected_grl(arm, first_step, total_steps)) > 1e-12:
            raise ValueError(f"{arm} first GRL coefficient drifted at epoch {epoch}")
        if abs(row["grl_last"] - _expected_grl(arm, last_step, total_steps)) > 1e-12:
            raise ValueError(f"{arm} last GRL coefficient drifted at epoch {epoch}")
        if abs(row["lr"] - _expected_lr(epoch)) > 1e-12:
            raise ValueError(f"{arm} learning rate drifted at epoch {epoch}")
        if not isinstance(row["fit_order_sha256"], str) or len(row["fit_order_sha256"]) != 64:
            raise ValueError(f"{arm} fit-order hash is invalid at epoch {epoch}")
    for file_name, config_name in (
        ("history.json", "history_sha256"),
        ("train_state.pt", "train_state_sha256"),
        ("initial.pt", "initial_checkpoint_sha256"),
        ("last.pt", "last_checkpoint_sha256"),
        ("endpoint.pt", "endpoint_checkpoint_sha256"),
    ):
        if sha256_file(run / file_name) != config.get(config_name):
            raise ValueError(f"{arm} {file_name} hash drifted")
    endpoint = torch.load(run / "endpoint.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    state = torch.load(run / "train_state.pt", map_location="cpu", weights_only=False)
    _finite_state(endpoint, f"{arm}.endpoint")
    _finite_state(last["subject_head"], f"{arm}.subject_head")
    _finite_tree(state.get("optimizer"), f"{arm}.optimizer")
    if not _state_dict_equal(endpoint, last["action_model"]):
        raise ValueError(f"{arm} endpoint does not match last action model")
    if not _state_dict_equal(endpoint, state["action_model"]):
        raise ValueError(f"{arm} endpoint does not match resumable action model")
    if not _state_dict_equal(last["subject_head"], state["subject_head"]):
        raise ValueError(f"{arm} subject head does not match resumable state")
    if training._state_dict_sha256(endpoint) != config.get(
        "final_action_state_sha256"
    ) or training._state_dict_sha256(last["subject_head"]) != config.get(
        "final_subject_state_sha256"
    ):
        raise ValueError(f"{arm} final state digest drifted")
    if state.get("epoch") != 44 or state.get("history") != history:
        raise ValueError(f"{arm} final resume state is not epoch 44")
    expected_state_keys = {
        "contract",
        "epoch",
        "global_steps",
        "action_model",
        "subject_head",
        "optimizer",
        "scheduler",
        "history",
        "order_generator_state",
        "torch_rng_state",
        "numpy_rng_state",
    } | ({"mps_rng_state"} if config.get("device_type") == "mps" else set())
    if set(state) != expected_state_keys:
        raise ValueError(f"{arm} resume state fields drifted")
    expected_contract = training._contract(
        data,
        run,
        arm,
        torch.device(config["device_type"]),
        protocol,
        subject_map,
        fit_indices,
        subject_targets,
        config["initial_action_state_sha256"],
        config["initial_subject_state_sha256"],
        config["action_parameter_count"],
        config["subject_head_parameter_count"],
        expected_static_hashes,
    )
    if state.get("contract") != expected_contract:
        raise ValueError(f"{arm} resume contract drifted")
    if state.get("global_steps") != OPTIMIZER_EPOCHS * math.ceil(
        FIT_ROWS / BATCH_SIZE
    ):
        raise ValueError(f"{arm} final global step drifted")
    return config, history


def _load_endpoint(run: Path, data: Path, device: torch.device) -> STGCN:
    parents = json.loads((data / "parents.json").read_text())
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    model = STGCN(NUM_CLASSES, graph.A, spatial_operator="stgcn").to(device)
    state = torch.load(run / "endpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def _class_recall(labels: np.ndarray, predictions: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
    result = {}
    for class_id in range(NUM_CLASSES):
        selected = mask & (labels == class_id)
        result[str(class_id)] = (
            None
            if not selected.any()
            else float(np.mean(predictions[selected] == class_id))
        )
    return result


def _direction_confusions(labels: np.ndarray, predictions: np.ndarray, mask: np.ndarray) -> dict:
    return {
        "class_4_support": int(np.count_nonzero(mask & (labels == 4))),
        "class_5_support": int(np.count_nonzero(mask & (labels == 5))),
        "true_4_predicted_5": int(np.count_nonzero(mask & (labels == 4) & (predictions == 5))),
        "true_5_predicted_4": int(np.count_nonzero(mask & (labels == 5) & (predictions == 4))),
    }


def evaluate_pair(
    data: Path,
    control_run: Path,
    adversarial_run: Path,
    out: Path,
    device: torch.device,
    batch_size: int = 128,
) -> dict:
    data, control_run, adversarial_run, out = (
        Path(data).resolve(),
        Path(control_run).resolve(),
        Path(adversarial_run).resolve(),
        Path(out).resolve(),
    )
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"evaluation output directory is not empty: {out}")
    sequence_index = json.loads((data / "sequence_index.json").read_text())
    protocol = protocol_contract(sequence_index)
    partitions = protocol_partitions(sequence_index)
    control_config, control_history = validate_run(control_run, "control", data, protocol)
    adversarial_config, adversarial_history = validate_run(
        adversarial_run, "adversarial", data, protocol
    )
    if control_config["initial_action_state_sha256"] != adversarial_config["initial_action_state_sha256"]:
        raise ValueError("paired action-model initializations differ")
    if control_config["initial_subject_state_sha256"] != adversarial_config["initial_subject_state_sha256"]:
        raise ValueError("paired subject-head initializations differ")
    control_initial = torch.load(
        control_run / "initial.pt", map_location="cpu", weights_only=True
    )
    adversarial_initial = torch.load(
        adversarial_run / "initial.pt", map_location="cpu", weights_only=True
    )
    if not _state_dict_equal(
        control_initial["action_model"], adversarial_initial["action_model"]
    ) or not _state_dict_equal(
        control_initial["subject_head"], adversarial_initial["subject_head"]
    ):
        raise ValueError("paired initial checkpoint tensors differ")
    if [row["fit_order_sha256"] for row in control_history] != [
        row["fit_order_sha256"] for row in adversarial_history
    ]:
        raise ValueError("paired fit-row orders differ")

    historical_checkpoint_path = HISTORICAL_RUN.resolve() / "best.pt"
    historical_checkpoint = torch.load(
        historical_checkpoint_path, map_location="cpu", weights_only=True
    )
    control_endpoint = torch.load(
        control_run / "endpoint.pt", map_location="cpu", weights_only=True
    )
    historical_tensor_exact = _state_dict_equal(
        control_endpoint, historical_checkpoint
    )
    historical_tensor_max_abs_difference = _state_dict_max_abs_difference(
        control_endpoint, historical_checkpoint
    )
    historical_history = json.loads(
        (HISTORICAL_RUN.resolve() / "history.json").read_text()
    )
    if not isinstance(historical_history, list) or len(historical_history) <= 44:
        raise ValueError("historical control history is incomplete")

    train_path = data / "train.npz"
    with np.load(train_path, allow_pickle=False) as values:
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"], dtype=np.int64)
    if len(windows) != int(sequence_index["splits"]["train"][-1]["stop"]):
        raise ValueError("development arrays do not match the sequence index")
    control_model = _load_endpoint(control_run, data, device)
    adversarial_model = _load_endpoint(adversarial_run, data, device)
    control_probabilities = phase19._infer_probabilities(
        control_model, windows, device, batch_size
    )
    adversarial_probabilities = phase19._infer_probabilities(
        adversarial_model, windows, device, batch_size
    )
    probabilities = {
        "control": control_probabilities,
        "adversarial": adversarial_probabilities,
    }
    predictions = {name: value.argmax(1) for name, value in probabilities.items()}
    historical_predictions_path = HISTORICAL_EVAL.resolve() / "endpoint_predictions.npz"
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
        historical_probabilities = np.asarray(
            values["class_probabilities"], dtype=np.float32
        )
        historical_predictions = np.asarray(values["predicted_class_ids"], dtype=np.int64)
        historical_targets = np.asarray(values["target_class_ids"], dtype=np.int64)
        historical_selection_mask = np.asarray(values["selection_mask"])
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

    fit_mask = np.zeros(len(labels), dtype=bool)
    fit_mask[partitions["fit"]["indices"]] = True
    selection_mask = np.zeros(len(labels), dtype=bool)
    selection_mask[partitions["selection"]["indices"]] = True
    if (
        historical_probabilities.shape != (len(labels), NUM_CLASSES)
        or historical_predictions.shape != labels.shape
        or not np.array_equal(historical_targets, labels)
        or historical_selection_mask.dtype != bool
        or not np.array_equal(historical_selection_mask, selection_mask)
        or historical_protocol_id != PROTOCOL_ID
        or historical_train_sha256 != sha256_file(train_path)
        or historical_index_sha256 != sha256_file(data / "sequence_index.json")
        or historical_checkpoint_sha256 != sha256_file(historical_checkpoint_path)
    ):
        raise ValueError("historical prediction alignment or provenance drifted")
    protected_streams = frozenset(
        phase19._safe_stream_path(data, row["stream"])
        for row in sequence_index["splits"]["val"]
    )
    mixed_mask, action_mask, source_streams = phase19._context_masks(
        data, sequence_index["splits"]["train"], labels, protected_streams
    )
    selection_subject_ids = np.full(len(labels), "", dtype="U3")
    for sequence in partitions["selection"]["sequences"]:
        selection_subject_ids[int(sequence["start"]):int(sequence["stop"])] = sequence["recording"][:3]
    variants = {}
    for name in ("control", "adversarial"):
        pred, prob = predictions[name], probabilities[name]
        variants[name] = {
            "metrics": {
                "fit": phase19._subset_metrics(labels, prob, fit_mask),
                "selection": phase19._subset_metrics(labels, prob, selection_mask),
                "mixed_window": phase19._subset_metrics(
                    labels, prob, selection_mask & mixed_mask
                ),
                "action_to_action": phase19._subset_metrics(
                    labels, prob, selection_mask & action_mask
                ),
            },
            "per_subject_selection_accuracy": {
                subject: float(
                    np.mean(labels[selection_subject_ids == subject] == pred[selection_subject_ids == subject])
                )
                for subject in ("P15", "P16")
            },
            "selection_class_recall": _class_recall(labels, pred, selection_mask),
            "selection_direction_confusions": _direction_confusions(
                labels, pred, selection_mask
            ),
            "final_fit_subject_loss": (
                control_history if name == "control" else adversarial_history
            )[-1]["subject_loss"],
            "final_fit_subject_accuracy": (
                control_history if name == "control" else adversarial_history
            )[-1]["subject_accuracy"],
        }
    historical_selection_metrics = phase19._subset_metrics(
        labels, historical_probabilities, selection_mask
    )
    control_selection_metrics = variants["control"]["metrics"]["selection"]
    historical_prediction_agreement = float(
        np.mean(
            predictions["control"][selection_mask]
            == historical_predictions[selection_mask]
        )
    )
    historical_epoch0 = historical_history[0]
    current_epoch0 = control_history[0]
    historical_compatibility_checks = {
        "epoch0_accuracy_exact": current_epoch0["action_accuracy"]
        == historical_epoch0["train_acc"],
        "epoch0_loss_within_1e_6": abs(
            current_epoch0["action_loss"] - historical_epoch0["train_loss"]
        )
        <= HISTORICAL_EPOCH0_LOSS_TOLERANCE,
        "selection_accuracy_within_0_01": abs(
            control_selection_metrics["accuracy"]
            - historical_selection_metrics["accuracy"]
        )
        <= HISTORICAL_METRIC_TOLERANCE,
        "selection_macro_f1_within_0_01": abs(
            control_selection_metrics["macro_f1"]
            - historical_selection_metrics["macro_f1"]
        )
        <= HISTORICAL_METRIC_TOLERANCE,
        "selection_prediction_agreement_at_least_0_90": (
            historical_prediction_agreement >= HISTORICAL_PREDICTION_AGREEMENT
        ),
    }
    historical_compatibility = {
        "amendment": "fit_only_paired_control_historical_compatibility_v1",
        "checkpoint_path": str(historical_checkpoint_path),
        "checkpoint_sha256": sha256_file(historical_checkpoint_path),
        "checkpoint_tensor_exact_diagnostic": historical_tensor_exact,
        "checkpoint_max_abs_difference_diagnostic": historical_tensor_max_abs_difference,
        "prediction_path": str(historical_predictions_path),
        "prediction_sha256": sha256_file(historical_predictions_path),
        "historical_epoch0": {
            "action_loss": historical_epoch0["train_loss"],
            "action_accuracy": historical_epoch0["train_acc"],
        },
        "control_epoch0": {
            "action_loss": current_epoch0["action_loss"],
            "action_accuracy": current_epoch0["action_accuracy"],
        },
        "historical_selection": {
            "accuracy": historical_selection_metrics["accuracy"],
            "macro_f1": historical_selection_metrics["macro_f1"],
        },
        "control_selection": {
            "accuracy": control_selection_metrics["accuracy"],
            "macro_f1": control_selection_metrics["macro_f1"],
        },
        "selection_prediction_agreement": historical_prediction_agreement,
        "checks": historical_compatibility_checks,
        "passes": all(historical_compatibility_checks.values()),
    }
    deltas = {
        "selection_accuracy": variants["adversarial"]["metrics"]["selection"]["accuracy"]
        - variants["control"]["metrics"]["selection"]["accuracy"],
        "selection_macro_f1": variants["adversarial"]["metrics"]["selection"]["macro_f1"]
        - variants["control"]["metrics"]["selection"]["macro_f1"],
        "per_subject_selection_accuracy": {
            subject: variants["adversarial"]["per_subject_selection_accuracy"][subject]
            - variants["control"]["per_subject_selection_accuracy"][subject]
            for subject in ("P15", "P16")
        },
        "directional_class_recall": {
            str(class_id): variants["adversarial"]["selection_class_recall"][str(class_id)]
            - variants["control"]["selection_class_recall"][str(class_id)]
            for class_id in (4, 5)
        },
    }

    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / "endpoint_predictions.npz"
    temporary = out / ".endpoint_predictions.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            target_class_ids=labels,
            control_class_probabilities=control_probabilities,
            adversarial_class_probabilities=adversarial_probabilities,
            control_predicted_class_ids=predictions["control"].astype(np.int64),
            adversarial_predicted_class_ids=predictions["adversarial"].astype(np.int64),
            fit_mask=fit_mask,
            selection_mask=selection_mask,
            mixed_window_mask=mixed_mask,
            action_to_action_mask=action_mask,
            selection_subject_ids=selection_subject_ids,
            protocol_id=np.asarray(PROTOCOL_ID),
            train_npz_sha256=np.asarray(sha256_file(train_path)),
            sequence_index_sha256=np.asarray(sha256_file(data / "sequence_index.json")),
            control_config_sha256=np.asarray(sha256_file(control_run / "config.json")),
            adversarial_config_sha256=np.asarray(sha256_file(adversarial_run / "config.json")),
            control_endpoint_sha256=np.asarray(sha256_file(control_run / "endpoint.pt")),
            adversarial_endpoint_sha256=np.asarray(sha256_file(adversarial_run / "endpoint.pt")),
        )
    temporary.replace(prediction_path)
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "seed": 0,
        "protocol": protocol,
        "variants": variants,
        "deltas": deltas,
        "historical_control_compatibility": historical_compatibility,
        "runs": {
            name: {
                "path": str(run),
                "config_sha256": sha256_file(run / "config.json"),
                "history_sha256": sha256_file(run / "history.json"),
                "train_state_sha256": sha256_file(run / "train_state.pt"),
                "endpoint_sha256": sha256_file(run / "endpoint.pt"),
            }
            for name, run in (
                ("control", control_run),
                ("adversarial", adversarial_run),
            )
        },
        "prediction_artifact": {
            "path": str(prediction_path),
            "sha256": sha256_file(prediction_path),
            "updates": int(len(labels)),
        },
        "provenance": {
            "train_sha256": sha256_file(train_path),
            "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
            "classes_sha256": sha256_file(data / "classes.json"),
            "source_stream_manifest_sha256": _json_sha256(source_streams),
            "protected_final_arrays_opened": False,
            "selection_rows_used_by_optimizer": False,
        },
    }
    atomic_write_json(out / "endpoint_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--control-run", required=True)
    parser.add_argument("--adversarial-run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = (
        torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    try:
        report = evaluate_pair(
            Path(args.data),
            Path(args.control_run),
            Path(args.adversarial_run),
            Path(args.out),
            device,
            args.batch_size,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["deltas"], indent=2))


if __name__ == "__main__":
    main()
