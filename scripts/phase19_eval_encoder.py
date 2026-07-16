#!/usr/bin/env python3
"""Evaluate a completed Phase 19 endpoint encoder on clean development folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import endpoint_targets, transition_events, window_context_buckets
from har.evaluate import load_model
from har.model import SPATIAL_OPERATORS
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import endpoint_subset_metrics
from har.train import get_device


ARTIFACT_VERSION = 1
BACKGROUND_ID = 13
NUM_CLASSES = 14


def _json_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _safe_stream_path(data: Path, relative: str) -> Path:
    path = (data / relative).resolve()
    if data != path and data not in path.parents:
        raise ValueError(f"source stream escapes the data root: {relative}")
    return path


def validate_source_run(run: Path, data: Path, sequence_index: dict) -> tuple[dict, list]:
    """Fail closed unless ``run`` is a complete clean-development endpoint run."""

    config_path = run / "config.json"
    history_path = run / "history.json"
    config = json.loads(config_path.read_text())
    history = json.loads(history_path.read_text())
    expected_protocol = protocol_contract(sequence_index)
    operator = config.get("spatial_operator", "stgcn")
    if Path(config.get("data", "")).resolve() != data:
        raise ValueError("endpoint run was trained on different source data")
    if config.get("development_protocol") is not True:
        raise ValueError("endpoint run did not use the development protocol")
    if config.get("protocol") != expected_protocol:
        raise ValueError("endpoint run protocol does not match the frozen contract")
    if operator not in SPATIAL_OPERATORS:
        raise ValueError(f"unsupported spatial operator: {operator}")
    if any(
        config.get(name)
        for name in (
            "rgb_features",
            "skeleton_streams",
            "factorized_head",
            "progress_head",
            "adaptive_graph",
        )
    ):
        raise ValueError("Phase 19 endpoint comparison must be skeleton-only")
    if config["protocol"].get("final_used_for_training_or_checkpointing") is not False:
        raise ValueError("protected final subjects were used by the endpoint run")
    epochs = config.get("epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("endpoint run has an invalid epoch contract")
    if not isinstance(history, list) or len(history) != epochs:
        raise ValueError("endpoint run is incomplete")
    for expected_epoch, row in enumerate(history):
        required = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")
        if row.get("epoch") != expected_epoch or any(name not in row for name in required):
            raise ValueError("endpoint history is incomplete or out of order")
        if not all(np.isfinite(float(row[name])) for name in required[1:]):
            raise ValueError("endpoint history contains non-finite metrics")
    if not (run / "best.pt").is_file() or not (run / "last.pt").is_file():
        raise ValueError("completed endpoint run requires best.pt and last.pt")
    parameter_count = config.get("parameter_count")
    seed = config.get("seed")
    if (
        not isinstance(parameter_count, int)
        or isinstance(parameter_count, bool)
        or parameter_count < 1
        or not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise ValueError("endpoint run is missing seed or parameter provenance")
    return config, history


def _infer_probabilities(model, windows: np.ndarray, device, batch_size: int) -> np.ndarray:
    parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            logits = model(batch)
            if logits.shape != (len(batch), NUM_CLASSES):
                raise ValueError(f"endpoint logits have unexpected shape {tuple(logits.shape)}")
            parts.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not parts:
        raise ValueError("development training arrays are empty")
    probabilities = np.concatenate(parts).astype(np.float32, copy=False)
    if not np.isfinite(probabilities).all():
        raise ValueError("endpoint probabilities contain non-finite values")
    return probabilities


def _subset_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    mask: np.ndarray,
    require_nonempty: bool = True,
) -> dict:
    predictions = probabilities.argmax(axis=1)
    result = endpoint_subset_metrics(labels, predictions, mask, NUM_CLASSES)
    selected = np.flatnonzero(mask)
    if not len(selected):
        if require_nonempty:
            raise ValueError("registered endpoint metric subset is empty")
        result["loss"] = None
        return result
    result["loss"] = float(
        -np.log(
            np.clip(probabilities[selected, labels[selected]], 1e-12, 1.0)
        ).mean()
    )
    return result


def _context_masks(
    data: Path,
    sequences: list[dict],
    labels: np.ndarray,
    protected_streams: frozenset[Path],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    mixed = np.zeros(len(labels), dtype=bool)
    action_to_action = np.zeros(len(labels), dtype=bool)
    sources = []
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        path = _safe_stream_path(data, sequence["stream"])
        if path in protected_streams:
            raise ValueError(f"{sequence['recording']}: train entry references final stream")
        with np.load(path, allow_pickle=False) as values:
            gt = np.asarray(values["gt"], dtype=np.int64)
            ends = np.asarray(values["ends"], dtype=np.int64)
            if "recording" not in values or "split" not in values:
                raise ValueError(f"{sequence['recording']}: stream identity is incomplete")
            stream_recording = str(np.asarray(values["recording"]).item())
            if stream_recording != sequence["recording"]:
                raise ValueError(f"{sequence['recording']}: stream recording drifted")
            if str(np.asarray(values["split"]).item()) != "train":
                raise ValueError(f"{sequence['recording']}: protected final stream referenced")
        expected, _ = endpoint_targets(gt, ends, BACKGROUND_ID)
        if len(expected) != stop - start or not np.array_equal(labels[start:stop], expected):
            raise ValueError(f"{sequence['recording']}: endpoint targets drifted")
        context = window_context_buckets(gt, ends)
        mixed[start:stop] = np.isin(
            context, ("background_plus_action", "multiple_action")
        )
        local_action = np.zeros(stop - start, dtype=bool)
        for event in transition_events(gt, ends):
            update = int(event["update"])
            if (
                event["kind"] == "action_to_action"
                and update < len(local_action)
                and expected[update] == int(event["after"])
            ):
                local_action[update] = True
        action_to_action[start:stop] = local_action
        sources.append(
            {
                "recording": sequence["recording"],
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )
    return mixed, action_to_action, sources


def _history_overfit(history: list[dict]) -> dict:
    selection_accuracy = np.asarray([row["val_acc"] for row in history], dtype=float)
    checkpoint_index = int(np.argmax(selection_accuracy))
    checkpoint = history[checkpoint_index]
    last = history[-1]
    last_five_median = float(np.median(selection_accuracy[-5:]))
    return {
        "best_selection_accuracy": float(checkpoint["val_acc"]),
        "last_five_median_accuracy": last_five_median,
        "late_decay": float(checkpoint["val_acc"] - last_five_median),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_fit_accuracy": float(checkpoint["train_acc"]),
        "checkpoint_selection_accuracy": float(checkpoint["val_acc"]),
        "checkpoint_fit_minus_selection_accuracy": float(
            checkpoint["train_acc"] - checkpoint["val_acc"]
        ),
        "last_epoch": int(last["epoch"]),
        "last_fit_accuracy": float(last["train_acc"]),
        "last_selection_accuracy": float(last["val_acc"]),
        "last_fit_minus_selection_accuracy": float(last["train_acc"] - last["val_acc"]),
        "selection_accuracy_drop_from_peak": float(
            checkpoint["val_acc"] - last["val_acc"]
        ),
        "checkpoint_selection_loss": float(checkpoint["val_loss"]),
        "last_selection_loss": float(last["val_loss"]),
    }


def evaluate_encoder(
    data: Path, run: Path, out: Path, batch_size: int = 128, device=None
) -> dict:
    data, run, out = Path(data).resolve(), Path(run).resolve(), Path(out).resolve()
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    index_path = data / "sequence_index.json"
    sequence_index = json.loads(index_path.read_text())
    protocol = protocol_contract(sequence_index)
    partitions = protocol_partitions(sequence_index)
    config, history = validate_source_run(run, data, sequence_index)
    train_streams = [
        _safe_stream_path(data, row["stream"])
        for row in sequence_index["splits"]["train"]
    ]
    protected_streams = frozenset(
        _safe_stream_path(data, row["stream"])
        for row in sequence_index["splits"]["val"]
    )
    overlap = protected_streams.intersection(train_streams)
    if overlap:
        raise ValueError(
            "train sequence index references protected final streams: "
            + ", ".join(str(path) for path in sorted(overlap, key=str))
        )
    if len(set(train_streams)) != len(train_streams):
        raise ValueError("train sequence index reuses a source stream path")

    # This is deliberately the only development split array opened here. The val
    # array is the protected final fold under the frozen subject protocol.
    train_path = data / "train.npz"
    with np.load(train_path, allow_pickle=False) as values:
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"], dtype=np.int64)
    expected_rows = int(sequence_index["splits"]["train"][-1]["stop"])
    if windows.shape[0] != expected_rows or labels.shape != (expected_rows,):
        raise ValueError("train arrays do not match complete indexed recordings")
    if labels.min(initial=0) < 0 or labels.max(initial=-1) >= NUM_CLASSES:
        raise ValueError("endpoint targets violate the 14-class contract")

    device = get_device() if device is None else torch.device(device)
    model, classes, loaded_config = load_model(run, data, device)
    if len(classes) != NUM_CLASSES or classes[-1].get("label") != "background":
        raise ValueError("Phase 19 requires 13 actions plus final background")
    if (
        loaded_config.get("protocol") != protocol
        or loaded_config.get("spatial_operator", "stgcn")
        != config.get("spatial_operator", "stgcn")
    ):
        raise ValueError("loaded endpoint model provenance drifted")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != config["parameter_count"]:
        raise ValueError("recorded endpoint parameter count does not match the model")
    probabilities = _infer_probabilities(model, windows, device, batch_size)

    fit_mask = np.zeros(len(labels), dtype=bool)
    fit_mask[partitions["fit"]["indices"]] = True
    selection_mask = np.zeros(len(labels), dtype=bool)
    selection_mask[partitions["selection"]["indices"]] = True
    mixed_mask, action_mask, source_streams = _context_masks(
        data,
        sequence_index["splits"]["train"],
        labels,
        protected_streams,
    )
    selection_mixed = selection_mask & mixed_mask
    selection_action = selection_mask & action_mask
    metrics = {
        "fit": _subset_metrics(labels, probabilities, fit_mask),
        "selection": _subset_metrics(labels, probabilities, selection_mask),
        "mixed_window": _subset_metrics(
            labels, probabilities, selection_mixed, require_nonempty=False
        ),
        "action_to_action": _subset_metrics(
            labels, probabilities, selection_action, require_nonempty=False
        ),
    }

    selection_sequences = partitions["selection"]["sequences"]
    per_recording = []
    for sequence in selection_sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        row_mask = np.zeros(len(labels), dtype=bool)
        row_mask[start:stop] = True
        per_recording.append(
            {
                "recording": sequence["recording"],
                "source_start": start,
                "source_stop": stop,
                "metrics": {
                    "all": _subset_metrics(labels, probabilities, row_mask),
                    "mixed_window": _subset_metrics(
                        labels, probabilities, row_mask & mixed_mask
                    )
                    if np.any(row_mask & mixed_mask)
                    else {"updates": 0, "accuracy": None, "macro_f1": None, "loss": None},
                    "action_to_action": _subset_metrics(
                        labels, probabilities, row_mask & action_mask
                    )
                    if np.any(row_mask & action_mask)
                    else {"updates": 0, "accuracy": None, "macro_f1": None, "loss": None},
                },
            }
        )

    provenance = {
        "run_config": {
            "path": str(run / "config.json"),
            "sha256": sha256_file(run / "config.json"),
        },
        "history": {"path": str(run / "history.json"), "sha256": sha256_file(run / "history.json")},
        "checkpoint": {"path": str(run / "best.pt"), "sha256": sha256_file(run / "best.pt")},
        "train_arrays": {"path": str(train_path), "sha256": sha256_file(train_path)},
        "sequence_index": {"path": str(index_path), "sha256": sha256_file(index_path)},
        "source_streams": source_streams,
        "source_stream_manifest_sha256": _json_sha256(source_streams),
        "protocol_sha256": _json_sha256(protocol),
    }
    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / "endpoint_predictions.npz"
    temporary = out / ".endpoint_predictions.npz.tmp"
    selection_starts = np.asarray([row["start"] for row in selection_sequences], dtype=np.int64)
    selection_stops = np.asarray([row["stop"] for row in selection_sequences], dtype=np.int64)
    local_starts = np.cumsum(
        [0] + [int(row["stop"]) - int(row["start"]) for row in selection_sequences[:-1]],
        dtype=np.int64,
    )
    local_stops = local_starts + (selection_stops - selection_starts)
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            class_probabilities=probabilities,
            predicted_class_ids=probabilities.argmax(axis=1).astype(np.int64),
            target_class_ids=labels,
            fit_mask=fit_mask,
            selection_mask=selection_mask,
            mixed_window_mask=mixed_mask,
            action_to_action_mask=action_mask,
            selection_sequence_starts=selection_starts,
            selection_sequence_stops=selection_stops,
            selection_local_starts=local_starts,
            selection_local_stops=local_stops,
            selection_sequence_recordings=np.asarray(
                [row["recording"] for row in selection_sequences], dtype="U"
            ),
            protocol_id=np.asarray(PROTOCOL_ID),
            train_npz_sha256=np.asarray(provenance["train_arrays"]["sha256"]),
            sequence_index_sha256=np.asarray(provenance["sequence_index"]["sha256"]),
            source_config_sha256=np.asarray(provenance["run_config"]["sha256"]),
            source_checkpoint_sha256=np.asarray(provenance["checkpoint"]["sha256"]),
            source_stream_manifest_sha256=np.asarray(
                provenance["source_stream_manifest_sha256"]
            ),
        )
    temporary.replace(prediction_path)

    report = {
        "artifact_version": ARTIFACT_VERSION,
        "seed": config["seed"],
        "spatial_operator": config.get("spatial_operator", "stgcn"),
        "parameter_count": parameter_count,
        "protocol": protocol,
        "metrics": metrics,
        "generalization_gap": (
            metrics["fit"]["accuracy"] - metrics["selection"]["accuracy"]
        ),
        "generalization_gap_details": {
            "accuracy": metrics["fit"]["accuracy"] - metrics["selection"]["accuracy"],
            "macro_f1": metrics["fit"]["macro_f1"] - metrics["selection"]["macro_f1"],
            "loss": metrics["selection"]["loss"] - metrics["fit"]["loss"],
        },
        "overfit": _history_overfit(history),
        "per_recording": per_recording,
        "prediction_artifact": {
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": int(len(labels)),
            "alignment": "complete train.npz row order",
        },
        "provenance": provenance,
    }
    atomic_write_json(out / "endpoint_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = None if args.device == "auto" else args.device
    report = evaluate_encoder(args.data, args.run, args.out, args.batch_size, device)
    print(json.dumps(report["metrics"], indent=2))
    print("wrote", Path(args.out) / "endpoint_report.json")


if __name__ == "__main__":
    main()
