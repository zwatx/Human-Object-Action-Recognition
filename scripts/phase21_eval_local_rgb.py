#!/usr/bin/env python3
"""Run the single registered selection evaluation for one Phase 21 RGB arm."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from har.causal_seg import boundary_aware_decode
from har.local_rgb_expert import (
    ARMS,
    LocalRGBContextDataset,
    TRANSFORM_CONTRACT,
    build_arm_features,
    input_hashes,
    load_local_rgb_dataset,
)
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import (
    atomic_write_json,
    audit_stream_predictions,
    sha256_file,
)
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions, endpoint_subset_metrics
from har.train import get_device
from check_phase21_local_rgb_gate import validate_training_history
from phase18_train_temporal_rgb import ContextRGB, run_model


ARTIFACT_VERSION = 1


def localize_sequences(sequences: list[dict]) -> list[dict]:
    localized, cursor = [], 0
    for sequence in sequences:
        length = int(sequence["stop"]) - int(sequence["start"])
        localized.append(
            {
                **sequence,
                "source_start": int(sequence["start"]),
                "source_stop": int(sequence["stop"]),
                "start": cursor,
                "stop": cursor + length,
            }
        )
        cursor += length
    return localized


def select_rows(values: np.ndarray, sequences: list[dict]) -> np.ndarray:
    return np.concatenate(
        [values[int(row["start"]) : int(row["stop"])] for row in sequences]
    )


def _load_normalized_features(dataset, arm: str, run: Path, config: dict):
    features, contexts = build_arm_features(dataset, arm)
    normalization_path = run / "normalization.npz"
    with np.load(normalization_path, allow_pickle=False) as values:
        if set(values.files) != {"mean", "std"}:
            raise ValueError("normalization artifact contains unexpected arrays")
        mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
    if (
        config.get("normalization_sha256") != sha256_file(normalization_path)
        or mean.shape != (features.shape[1],)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise ValueError("training normalization provenance drifted")
    normalized = ((features - mean) / std).astype(np.float32, copy=False)
    if not np.isfinite(normalized).all():
        raise ValueError("normalized selection features are not finite")
    return normalized, contexts


def predict_selection(dataset, run: Path, config: dict, batch_size: int | None = None):
    """Reproduce selection logits from the frozen checkpoint without scoring them."""

    arm = str(config.get("arm"))
    if arm not in ARMS:
        raise ValueError("training run has an unknown RGB arm")
    normalized, contexts = _load_normalized_features(dataset, arm, run, config)
    partitions = protocol_partitions(dataset.sequence_index)
    selection = partitions["selection"]["indices"]
    model = ContextRGB(
        normalized.shape[1],
        14,
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    checkpoint_path = run / "best.pt"
    if config.get("best_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("best checkpoint provenance drifted")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    device = get_device()
    model = model.to(device).eval()
    loader = DataLoader(
        LocalRGBContextDataset(
            normalized,
            dataset.labels,
            dataset.boundaries,
            selection,
            contexts,
        ),
        batch_size=batch_size or int(config["batch_size"]),
        shuffle=False,
    )
    with torch.no_grad():
        outputs = run_model(model, loader, device, boundary_pos_weight=1.0)
    return {
        "class_probabilities": torch.softmax(outputs["class_logits"], dim=1).numpy(),
        "boundary_probabilities": torch.sigmoid(outputs["boundary_logits"]).numpy(),
        "labels": dataset.labels[selection],
        "boundaries": dataset.boundaries[selection],
        "selection_sequences": partitions["selection"]["sequences"],
    }


def _validate_input_manifest(config: dict) -> None:
    local_rgb = Path(config["local_rgb"]).resolve()
    embeddings = Path(config["embeddings"]).resolve()
    if config.get("input_hashes") != input_hashes(local_rgb, embeddings):
        raise ValueError("training input byte manifest drifted before selection")


def _validate_frozen_run_artifacts(run: Path, config: dict) -> None:
    """Reject training-artifact drift before consuming the one-shot claim."""

    history_path = run / "history.json"
    history = json.loads(history_path.read_text())
    validate_training_history(history, config, run)
    if config.get("history_sha256") != sha256_file(history_path):
        raise ValueError("training history hash drifted before selection")

    feature_dim = int(config["feature_dim"])
    normalization_path = run / "normalization.npz"
    if config.get("normalization_sha256") != sha256_file(normalization_path):
        raise ValueError("normalization hash drifted before selection")
    with np.load(normalization_path, allow_pickle=False) as values:
        if set(values.files) != {"mean", "std"}:
            raise ValueError("normalization artifact contains unexpected arrays")
        mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
    if (
        mean.shape != (feature_dim,)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise ValueError("normalization artifact is incompatible with the run")

    checkpoint_path = run / "best.pt"
    if config.get("best_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("best checkpoint hash drifted before selection")
    model = ContextRGB(
        feature_dim,
        14,
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)


def _validate_run(run: Path, config: dict, dataset) -> None:
    history_path = run / "history.json"
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != "phase21_isolated_local_rgb"
        or config.get("registered_run") is not True
        or config.get("epochs") != 60
        or config.get("batch_size") != 256
        or config.get("learning_rate") != 1e-3
        or config.get("weight_decay") != 1e-4
        or config.get("hidden_dim") != 128
        or config.get("dropout") != 0.2
        or config.get("context_updates") != 13
        or config.get("seed") not in (0, 1)
        or config.get("checkpoint_metric") != "calibration_endpoint_macro_f1"
        or config.get("checkpoint_tie_break") != "earliest_epoch"
        or config.get("transform_contract")
        != TRANSFORM_CONTRACT.get(config.get("arm"))
        or config.get("protocol") != protocol_contract(dataset.sequence_index)
        or config.get("feature_provenance") != dataset.provenance
        or config.get("history_sha256") != sha256_file(history_path)
    ):
        raise ValueError("training run is outside the registered N3 contract")
    role = config.get("n3_role_contract", {})
    if (
        role.get("checkpoint_role") != "calibration"
        or role.get("selection_rows_used_for_optimizer_or_checkpointing") is not False
        or role.get("protected_final_arrays_opened") is not False
    ):
        raise ValueError("training run role contract drifted")
    _validate_input_manifest(config)
    _validate_frozen_run_artifacts(run, config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    local_rgb = Path(config["local_rgb"]).resolve()
    embeddings = Path(config["embeddings"]).resolve()

    out.mkdir(parents=True, exist_ok=True)
    outputs = (
        out / "selection_predictions.npz",
        out / "selection_report.json",
        out / "selection_audit.json",
        out / "selection_evaluation_receipt.json",
    )
    lock = out / ".selection_evaluation.lock"
    claim = run / "selection_evaluation_claim.json"
    if claim.exists():
        raise ValueError("this training run already claimed its selection evaluation")
    if any(path.exists() for path in outputs) or lock.exists():
        raise ValueError("selection evaluation already exists or is in progress")
    lock.open("x").close()
    complete = False
    claim_created = False
    try:
        dataset = load_local_rgb_dataset(local_rgb, embeddings)
        _validate_run(run, config, dataset)
        with claim.open("x") as handle:
            json.dump(
                {
                    "artifact_version": ARTIFACT_VERSION,
                    "status": "claimed",
                    "run_config_sha256": sha256_file(config_path),
                    "output": str(out),
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        claim_created = True
        prediction = predict_selection(dataset, run, config)
        selection_sequences = list(prediction["selection_sequences"])
        localized = localize_sequences(selection_sequences)
        probabilities = prediction["class_probabilities"]
        boundary_probabilities = prediction["boundary_probabilities"]
        labels = prediction["labels"]
        boundary_targets = prediction["boundaries"]
        if probabilities.shape != (3357, 14) or boundary_probabilities.shape != (3357,):
            raise ValueError("selection predictions do not match the frozen 3,357-row grid")

        embedding_config = json.loads((embeddings / "embedding_config.json").read_text())
        source_data = Path(embedding_config["source_data"])
        if not source_data.is_absolute():
            source_data = Path(__file__).resolve().parents[1] / source_data
        source_data = source_data.resolve()
        classes = json.loads((embeddings / "classes.json").read_text())
        background_id = len(classes) - 1
        family_of = load_family_map(source_data, classes[:-1])
        class_sequences = [
            probabilities[row["start"] : row["stop"]] for row in localized
        ]
        boundary_sequences = [
            boundary_probabilities[row["start"] : row["stop"]] for row in localized
        ]
        metrics, per_recording = aggregate_stream_predictions(
            source_data,
            localized,
            class_sequences,
            boundary_sequences,
            boundary_targets,
            background_id,
            family_of,
            background_id,
        )
        decoded = np.concatenate(
            [
                boundary_aware_decode(classes_, boundaries_)
                for classes_, boundaries_ in zip(class_sequences, boundary_sequences)
            ]
        )
        prediction_path = outputs[0]
        temporary_prediction = out / ".selection_predictions.npz.tmp"
        with temporary_prediction.open("wb") as handle:
            np.savez_compressed(
                handle,
                artifact_version=np.int64(ARTIFACT_VERSION),
                class_probabilities=probabilities.astype(np.float32, copy=False),
                boundary_probabilities=boundary_probabilities.astype(np.float32, copy=False),
                decoded_class_ids=decoded.astype(np.int64, copy=False),
                target_class_ids=labels.astype(np.int64, copy=False),
                boundary_targets=boundary_targets.astype(np.float32, copy=False),
                sequence_starts=np.asarray([row["start"] for row in localized]),
                sequence_stops=np.asarray([row["stop"] for row in localized]),
                source_sequence_starts=np.asarray(
                    [row["source_start"] for row in localized]
                ),
                source_sequence_stops=np.asarray(
                    [row["source_stop"] for row in localized]
                ),
                sequence_recordings=np.asarray(
                    [row["recording"] for row in localized]
                ),
                background_id=np.int64(background_id),
            )
        os.replace(temporary_prediction, prediction_path)

        endpoint = endpoint_subset_metrics(
            labels,
            probabilities.argmax(1),
            np.ones(len(labels), dtype=bool),
            len(classes),
        )
        report = {
            "artifact_version": ARTIFACT_VERSION,
            "experiment": "phase21_isolated_local_rgb",
            "arm": config["arm"],
            "seed": config["seed"],
            "split": "train_subject_selection",
            "protocol_id": PROTOCOL_ID,
            "protocol": protocol_contract(dataset.sequence_index),
            "n3_role_contract": config["n3_role_contract"],
            "run": str(run),
            "data": str(source_data),
            "window": 45,
            "stride": 15,
            "decoder_sustain": 2,
            "boundary_threshold": 0.5,
            "decoder_refractory_updates": 1,
            "boundary_source": "local_rgb_expert",
            "recordings": len(localized),
            "selection_policy": {
                "selection_inference_count": 1,
                "selection_metrics_used_for_training_or_checkpointing": False,
                "selection_metrics_used_for_hyperparameter_choice": False,
                "protected_final_arrays_opened": False,
            },
            "provenance": {
                "config_sha256": sha256_file(config_path),
                "history_sha256": sha256_file(run / "history.json"),
                "checkpoint_sha256": sha256_file(run / "best.pt"),
                "normalization_sha256": sha256_file(run / "normalization.npz"),
                "cache_config_sha256": sha256_file(local_rgb / "cache_config.json"),
                "sequence_index": {
                    "path": str(embeddings / "sequence_index.json"),
                    "sha256": sha256_file(embeddings / "sequence_index.json"),
                },
                "feature_provenance": dataset.provenance,
            },
            "prediction_artifact": {
                "artifact_version": ARTIFACT_VERSION,
                "path": prediction_path.name,
                "sha256": sha256_file(prediction_path),
                "updates": len(labels),
            },
            "endpoint_metrics": endpoint,
            "metrics": [metrics],
            "per_recording": per_recording,
        }
        report_path = outputs[1]
        atomic_write_json(report_path, report)
        audit = audit_stream_predictions(
            prediction_path,
            report_path,
            embeddings / "sequence_index.json",
            source_data,
            bootstrap_samples=2000,
            seed=int(config["seed"]),
        )
        atomic_write_json(outputs[2], audit)
        receipt = {
            "artifact_version": ARTIFACT_VERSION,
            "arm": config["arm"],
            "seed": config["seed"],
            "selection_inference_count": 1,
            "recordings": [row["recording"] for row in localized],
            "updates": len(labels),
            "run_config_sha256": sha256_file(config_path),
            "report_sha256": sha256_file(report_path),
            "prediction_sha256": sha256_file(prediction_path),
            "audit_sha256": sha256_file(outputs[2]),
        }
        with outputs[3].open("x") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
        atomic_write_json(
            claim,
            {
                "artifact_version": ARTIFACT_VERSION,
                "status": "complete",
                "run_config_sha256": sha256_file(config_path),
                "output": str(out),
                "selection_inference_count": 1,
                "receipt_sha256": sha256_file(outputs[3]),
                "report_sha256": sha256_file(report_path),
                "prediction_sha256": sha256_file(prediction_path),
            },
        )
        complete = True
        print(json.dumps({"endpoint": endpoint, "stream": metrics}, indent=2))
        print("wrote", out)
    finally:
        lock.unlink(missing_ok=True)
        if not complete:
            for path in outputs:
                path.unlink(missing_ok=True)
            (out / ".selection_predictions.npz.tmp").unlink(missing_ok=True)
            if claim_created:
                atomic_write_json(
                    claim,
                    {
                        "artifact_version": ARTIFACT_VERSION,
                        "status": "failed_after_claim",
                        "run_config_sha256": sha256_file(config_path),
                        "output": str(out),
                        "selection_retry_allowed": False,
                    },
                )


if __name__ == "__main__":
    main()
