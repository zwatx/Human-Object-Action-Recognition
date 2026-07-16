#!/usr/bin/env python3
"""Train the non-causal dense-token recording diagnostic for Checkpoint B."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from har.protocol import PROTOCOL_ID, protocol_contract
from har.stream_audit import atomic_write_json, sha256_file
from har.temporal_pooling import OfflineDenseTokenUpperBound
from har.train import get_device
from phase17_train_pooling_probe import (
    ARTIFACT_VERSION,
    CONTEXT_BUCKETS,
    load_artifact,
    report_selection,
    selection_masks,
)


def recording_tensors(tokens, labels, sequences):
    return [
        (
            torch.from_numpy(tokens[int(row["start"]) : int(row["stop"])]),
            torch.from_numpy(labels[int(row["start"]) : int(row["stop"])]),
        )
        for row in sequences
    ]


def evaluate_recordings(model, recordings, device):
    logits = []
    model.eval()
    with torch.no_grad():
        for tokens, _labels in recordings:
            logits.append(model(tokens.to(device)).cpu())
    return torch.cat(logits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--global-report")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")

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
        _classifier_weight,
        _classifier_bias,
    ) = load_artifact(data)
    fit_recordings = recording_tensors(
        tokens, labels, partitions["fit"]["sequences"]
    )
    selection_recordings = recording_tensors(
        tokens, labels, partitions["selection"]["sequences"]
    )
    selection_labels = torch.cat([row[1] for row in selection_recordings])

    device = get_device()
    model = OfflineDenseTokenUpperBound(num_classes=14).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()
    generator = np.random.default_rng(args.seed)
    best_accuracy = -1.0
    best_epoch = -1
    history = []
    for epoch in range(args.epochs):
        model.train()
        started = time.time()
        loss_sum = correct = updates = 0
        for index_in_fit in generator.permutation(len(fit_recordings)):
            recording_tokens, recording_labels = fit_recordings[index_in_fit]
            recording_tokens = recording_tokens.to(device)
            recording_labels = recording_labels.to(device)
            optimizer.zero_grad()
            logits = model(recording_tokens)
            loss = criterion(logits, recording_labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(recording_labels)
            correct += int((logits.argmax(1) == recording_labels).sum())
            updates += len(recording_labels)
        selection_logits = evaluate_recordings(model, selection_recordings, device)
        selection_loss = float(criterion(selection_logits, selection_labels))
        selection_accuracy = float(
            (selection_logits.argmax(1) == selection_labels).float().mean()
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / updates,
            "train_accuracy": correct / updates,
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
    probabilities = torch.softmax(
        evaluate_recordings(model, selection_recordings, device), dim=1
    ).numpy().astype(np.float32)
    selection_labels_np = selection_labels.numpy()
    source_data = Path(embedding_config["source_data"])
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
            sequence_recordings=np.asarray(
                [row["recording"] for row in local_sequences]
            ),
            background_id=np.int64(13),
        )
    temporary.replace(out / "selection_predictions.npz")

    metrics = report_selection(
        probabilities,
        selection_labels_np,
        context,
        action_mask,
        local_sequences,
        background_id=13,
    )
    global_delta = None
    if args.global_report:
        global_report = json.loads(Path(args.global_report).read_text())
        expected_provenance = {
            "token": sha256_file(data / "train.npz"),
            "checkpoint": embedding_config["source_checkpoint_sha256"],
            "index": embedding_config["sequence_index_sha256"],
        }
        actual_provenance = {
            "token": global_report.get("provenance", {})
            .get("token_artifact", {})
            .get("sha256"),
            "checkpoint": global_report.get("provenance", {}).get(
                "source_checkpoint_sha256"
            ),
            "index": global_report.get("provenance", {}).get(
                "sequence_index_sha256"
            ),
        }
        if (
            global_report.get("variant") != "global"
            or global_report.get("seed") != args.seed
            or global_report.get("protocol") != protocol_contract(index)
            or actual_provenance != expected_provenance
        ):
            raise ValueError("global headroom report does not match this diagnostic")
        global_delta = (
            metrics["metrics"]["mixed_window"]["accuracy"]
            - global_report["metrics"]["mixed_window"]["accuracy"]
        )
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol_contract(index),
        "variant": "offline_dense_token_upper_bound",
        "seed": args.seed,
        "diagnostic_oracle": True,
        "causal": False,
        "future_context_used": True,
        "promotion_eligible": False,
        "recording_boundaries_preserved": True,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch,
        "headroom_gate": {
            "metric": "mixed_window_accuracy_delta_vs_global",
            "value": global_delta,
            "required": 0.03,
            "passes": None if global_delta is None else global_delta >= 0.03,
        },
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
        **metrics,
    }
    atomic_write_json(out / "selection_report.json", report)
    atomic_write_json(
        out / "config.json",
        {
            **vars(args),
            "data": str(data),
            "protocol": protocol_contract(index),
            "diagnostic_oracle": True,
            "causal": False,
            "future_context_used": True,
            "promotion_eligible": False,
            "checkpoint_metric": "selection_endpoint_accuracy",
            "best_epoch": best_epoch,
            "device": str(device),
        },
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
