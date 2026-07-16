#!/usr/bin/env python3
"""Train one frozen temporal-token pooling head on the clean subject protocol."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from har.causal_seg import (
    TRANSITION_KINDS,
    endpoint_targets,
    transition_events,
    window_context_buckets,
)
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import (
    calibration_metrics,
    endpoint_subset_metrics,
    summarize_transition_recovery,
    transition_recovery_events,
)
from har.temporal_pooling import TemporalPoolingHead
from har.train import get_device


ARTIFACT_VERSION = 1
VARIANTS = ("global", "endpoint", "endpoint_global", "recency_attention")
CONTEXT_BUCKETS = (
    "background_only",
    "single_action_only",
    "background_plus_action",
    "multiple_action",
)
MASK_NAMES = (
    "all",
    "stable_interior",
    "mixed_window",
    "strict_multiple_action",
    "background_plus_action",
    "background_only",
    "action_to_action",
)


def load_artifact(data: Path):
    config = json.loads((data / "embedding_config.json").read_text())
    index_path = data / "sequence_index.json"
    index = json.loads(index_path.read_text())
    expected_protocol = protocol_contract(index)
    if (
        config.get("artifact_kind") != "har_temporal_tokens"
        or config.get("protocol") != expected_protocol
        or config.get("final_split_cached") is not False
        or config.get("sequence_index_sha256") != sha256_file(index_path)
    ):
        raise ValueError("temporal-token artifact does not satisfy the clean protocol")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        if int(np.asarray(values["artifact_version"]).item()) != ARTIFACT_VERSION:
            raise ValueError("unsupported temporal-token artifact version")
        tokens = np.asarray(values["temporal_tokens"], dtype=np.float32)
        labels = np.asarray(values["y"], dtype=np.int64)
        boundaries = np.asarray(values["boundary"], dtype=np.float32)
        classifier_weight = np.asarray(
            values["source_classifier_weight"], dtype=np.float32
        )
        classifier_bias = np.asarray(
            values["source_classifier_bias"], dtype=np.float32
        )
    if tokens.shape != (len(labels), 12, 256) or boundaries.shape != labels.shape:
        raise ValueError("temporal-token arrays are misaligned")
    if classifier_weight.shape != (14, 256) or classifier_bias.shape != (14,):
        raise ValueError("source classifier arrays are incompatible")
    partitions = protocol_partitions(index)
    return (
        config,
        index,
        partitions,
        tokens,
        labels,
        boundaries,
        classifier_weight,
        classifier_bias,
    )


def selection_masks(
    sequences: list[dict], source_data: Path, labels: np.ndarray, background_id: int
):
    contexts = []
    action_to_action = []
    local_sequences = []
    recovery = {kind: [] for kind in TRANSITION_KINDS}
    cursor = 0
    for sequence in sequences:
        expected = int(sequence["stop"]) - int(sequence["start"])
        stream_path = source_data / sequence["stream"]
        with np.load(stream_path, allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"], dtype=np.int64)
            ends = np.asarray(stream["ends"], dtype=np.int64)
            frame_time = float(np.asarray(stream["bvh_frame_time_seconds"]).item())
            decimation = int(np.asarray(stream["bvh_decimation_step"]).item())
        if len(ends) != expected:
            raise ValueError(f"{sequence['recording']}: source update count drifted")
        local_labels, _ = endpoint_targets(gt, ends, background_id)
        if not np.array_equal(labels[cursor : cursor + expected], local_labels):
            raise ValueError(f"{sequence['recording']}: cached labels drifted")
        context = window_context_buckets(gt, ends)
        action_mask = np.zeros(expected, dtype=bool)
        for event in transition_events(gt, ends):
            update = int(event["update"])
            if (
                event["kind"] == "action_to_action"
                and update < expected
                and local_labels[update] == int(event["after"])
            ):
                action_mask[update] = True
        contexts.append(context)
        action_to_action.append(action_mask)
        local_sequences.append(
            {
                "recording": sequence["recording"],
                "start": cursor,
                "stop": cursor + expected,
                "source_start": int(sequence["start"]),
                "source_stop": int(sequence["stop"]),
                "gt": gt,
                "ends": ends,
                "fps": 1.0 / (frame_time * decimation),
            }
        )
        cursor += expected
    return np.concatenate(contexts), np.concatenate(action_to_action), local_sequences, recovery


def build_masks(context: np.ndarray, action_to_action: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "all": np.ones(len(context), dtype=bool),
        "stable_interior": context == "single_action_only",
        "mixed_window": np.isin(
            context, ("background_plus_action", "multiple_action")
        ),
        "strict_multiple_action": context == "multiple_action",
        "background_plus_action": context == "background_plus_action",
        "background_only": context == "background_only",
        "action_to_action": action_to_action,
    }


def evaluate_logits(model, tokens: torch.Tensor, device, batch_size: int) -> torch.Tensor:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(tokens), batch_size):
            outputs.append(model(tokens[start : start + batch_size].to(device)).cpu())
    return torch.cat(outputs)


def report_selection(
    probabilities: np.ndarray,
    labels: np.ndarray,
    context: np.ndarray,
    action_mask: np.ndarray,
    sequences: list[dict],
    background_id: int,
) -> dict:
    predictions = probabilities.argmax(axis=1)
    masks = build_masks(context, action_mask)
    per_recording = []
    recovery = {kind: [] for kind in TRANSITION_KINDS}
    for sequence in sequences:
        start, stop = sequence["start"], sequence["stop"]
        row = {"recording": sequence["recording"], "metrics": {}}
        for name, mask in masks.items():
            local = mask[start:stop]
            correct = int(np.count_nonzero(predictions[start:stop][local] == labels[start:stop][local]))
            total = int(np.count_nonzero(local))
            row["metrics"][name] = {
                "correct": correct,
                "total": total,
                "accuracy": correct / total if total else None,
            }
        current = transition_recovery_events(
            sequence["gt"],
            sequence["ends"],
            predictions[start:stop],
            background_id,
            sequence["fps"],
            sustain=2,
        )
        for kind in TRANSITION_KINDS:
            recovery[kind].extend(current[kind])
        per_recording.append(row)
    return {
        "metrics": {
            name: endpoint_subset_metrics(labels, predictions, mask, probabilities.shape[1])
            for name, mask in masks.items()
        },
        "calibration": calibration_metrics(probabilities, labels),
        "transition_recovery_sustain_2": summarize_transition_recovery(recovery),
        "per_recording": per_recording,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (
        embedding_config,
        index,
        partitions,
        tokens,
        labels,
        _boundaries,
        classifier_weight,
        classifier_bias,
    ) = load_artifact(data)
    fit_indices = partitions["fit"]["indices"]
    selection_indices = partitions["selection"]["indices"]
    fit_tokens = torch.from_numpy(tokens[fit_indices])
    fit_labels = torch.from_numpy(labels[fit_indices])
    selection_tokens = torch.from_numpy(tokens[selection_indices])
    selection_labels = torch.from_numpy(labels[selection_indices])

    model = TemporalPoolingHead(args.variant, num_classes=14)
    model.initialize_from_classifier(
        torch.from_numpy(classifier_weight), torch.from_numpy(classifier_bias)
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count > 100_000:
        raise ValueError(f"pooling head exceeds 100K parameters: {parameter_count}")
    device = get_device()
    model = model.to(device)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(fit_tokens, fit_labels),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()
    initial_logits = evaluate_logits(model, selection_tokens, device, args.batch_size)
    best_accuracy = float(
        (initial_logits.argmax(1) == selection_labels).float().mean()
    )
    best_epoch = -1
    history = [
        {
            "epoch": -1,
            "initialization": "source_classifier",
            "selection_loss": float(criterion(initial_logits, selection_labels)),
            "selection_accuracy": best_accuracy,
            "seconds": 0.0,
        }
    ]
    torch.save(model.state_dict(), out / "best.pt")
    for epoch in range(args.epochs):
        model.train()
        started = time.time()
        total_loss = total_correct = total = 0
        for batch_tokens, batch_labels in loader:
            batch_tokens = batch_tokens.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_tokens)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(batch_labels)
            total_correct += int((logits.argmax(1) == batch_labels).sum())
            total += len(batch_labels)
        selection_logits = evaluate_logits(
            model, selection_tokens, device, args.batch_size
        )
        selection_loss = float(criterion(selection_logits, selection_labels))
        selection_accuracy = float(
            (selection_logits.argmax(1) == selection_labels).float().mean()
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total,
            "train_accuracy": total_correct / total,
            "selection_loss": selection_loss,
            "selection_accuracy": selection_accuracy,
            "seconds": time.time() - started,
        }
        history.append(row)
        if selection_accuracy > best_accuracy:
            best_accuracy = selection_accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), out / "best.pt")
        atomic_write_json(out / "history.json", history)
        print(
            f"epoch {epoch:02d} train {row['train_accuracy']:.4f} "
            f"selection {selection_accuracy:.4f} best {best_accuracy:.4f} "
            f"{row['seconds']:.1f}s"
        )

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    logits = evaluate_logits(model, selection_tokens, device, args.batch_size)
    probabilities = torch.softmax(logits, dim=1).numpy().astype(np.float32)
    source_data = Path(embedding_config["source_data"])
    selection_labels_np = labels[selection_indices]
    context, action_mask, local_sequences, _ = selection_masks(
        partitions["selection"]["sequences"],
        source_data,
        selection_labels_np,
        background_id=13,
    )
    context_ids = np.asarray(
        [CONTEXT_BUCKETS.index(value) for value in context], dtype=np.uint8
    )
    temporary = out / ".selection_predictions.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            class_probabilities=probabilities,
            predicted_class_ids=probabilities.argmax(axis=1).astype(np.int64),
            target_class_ids=selection_labels_np,
            context_bucket_ids=context_ids,
            action_to_action_mask=action_mask,
            sequence_starts=np.asarray([row["start"] for row in local_sequences]),
            sequence_stops=np.asarray([row["stop"] for row in local_sequences]),
            source_sequence_starts=np.asarray(
                [row["source_start"] for row in local_sequences]
            ),
            source_sequence_stops=np.asarray(
                [row["source_stop"] for row in local_sequences]
            ),
            sequence_recordings=np.asarray(
                [row["recording"] for row in local_sequences]
            ),
            background_id=np.int64(13),
        )
    temporary.replace(out / "selection_predictions.npz")

    config = {
        **vars(args),
        "data": str(data),
        "protocol": protocol_contract(index),
        "embedding_config": embedding_config,
        "token_artifact_sha256": sha256_file(data / "train.npz"),
        "parameter_count": parameter_count,
        "checkpoint_metric": "selection_endpoint_accuracy",
        "best_epoch": best_epoch,
        "best_selection_accuracy": best_accuracy,
        "device": str(device),
    }
    atomic_write_json(out / "config.json", config)
    selection_report = {
        "artifact_version": ARTIFACT_VERSION,
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol_contract(index),
        "variant": args.variant,
        "seed": args.seed,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "prediction_artifact": {
            "path": "selection_predictions.npz",
            "sha256": sha256_file(out / "selection_predictions.npz"),
            "updates": len(selection_labels_np),
        },
        "provenance": {
            "token_artifact": {
                "path": str(data / "train.npz"),
                "sha256": sha256_file(data / "train.npz"),
            },
            "source_checkpoint_sha256": embedding_config[
                "source_checkpoint_sha256"
            ],
            "sequence_index_sha256": embedding_config[
                "sequence_index_sha256"
            ],
        },
        **report_selection(
            probabilities,
            selection_labels_np,
            context,
            action_mask,
            local_sequences,
            background_id=13,
        ),
    }
    atomic_write_json(out / "selection_report.json", selection_report)
    print("wrote", out)


if __name__ == "__main__":
    main()
