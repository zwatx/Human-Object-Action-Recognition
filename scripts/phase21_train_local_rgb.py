#!/usr/bin/env python3
"""Train the registered Phase 21 isolated localized-RGB arms."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from har.local_rgb_expert import (
    ARMS,
    LocalRGBContextDataset,
    TRANSFORM_CONTRACT,
    build_arm_features,
    fit_normalization,
    input_hashes,
    load_local_rgb_dataset,
)
from har.protocol import protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import endpoint_subset_metrics
from har.train import get_device
from phase18_train_temporal_rgb import ContextRGB, run_model


ARTIFACT_VERSION = 1
EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 128
DROPOUT = 0.2


def _atomic_torch_save(value, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _calibration_macro_f1(logits: torch.Tensor, labels: np.ndarray) -> float:
    predictions = logits.argmax(1).numpy()
    return endpoint_subset_metrics(
        labels,
        predictions,
        np.ones(len(labels), dtype=bool),
        logits.shape[1],
    )["macro_f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-rgb", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    local_rgb = Path(args.local_rgb).resolve()
    embeddings = Path(args.embeddings).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"training output must be empty: {out}")

    dataset = load_local_rgb_dataset(local_rgb, embeddings)
    partitions = protocol_partitions(dataset.sequence_index)
    fit = partitions["fit"]["indices"]
    calibration = partitions["calibration"]["indices"]
    features, contexts = build_arm_features(dataset, args.arm)
    normalized, mean, std = fit_normalization(features, fit)
    normalization_path = out / "normalization.npz"
    with (out / ".normalization.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, mean=mean, std=std)
    (out / ".normalization.npz.tmp").replace(normalization_path)

    fit_boundaries = dataset.boundaries[fit]
    positives = float(fit_boundaries.sum())
    if positives <= 0:
        raise ValueError("fit subjects have no boundary targets")
    boundary_pos_weight = (len(fit_boundaries) - positives) / positives
    generator = torch.Generator().manual_seed(args.seed)
    fit_loader = DataLoader(
        LocalRGBContextDataset(
            normalized, dataset.labels, dataset.boundaries, fit, contexts
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    calibration_loader = DataLoader(
        LocalRGBContextDataset(
            normalized, dataset.labels, dataset.boundaries, calibration, contexts
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = get_device()
    model = ContextRGB(
        normalized.shape[1], 14, hidden_dim=HIDDEN_DIM, dropout=DROPOUT
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    best = None
    history = []
    for epoch in range(args.epochs):
        started = time.time()
        fit_row = run_model(
            model, fit_loader, device, boundary_pos_weight, optimizer
        )
        with torch.no_grad():
            calibration_row = run_model(
                model, calibration_loader, device, boundary_pos_weight
            )
        macro_f1 = _calibration_macro_f1(
            calibration_row["class_logits"], dataset.labels[calibration]
        )
        row = {
            "epoch": epoch,
            "fit_loss": fit_row["loss"],
            "fit_class_loss": fit_row["class_loss"],
            "fit_boundary_loss": fit_row["boundary_loss"],
            "fit_accuracy": fit_row["accuracy"],
            "calibration_loss": calibration_row["loss"],
            "calibration_class_loss": calibration_row["class_loss"],
            "calibration_boundary_loss": calibration_row["boundary_loss"],
            "calibration_accuracy": calibration_row["accuracy"],
            "calibration_endpoint_macro_f1": macro_f1,
            "seconds": time.time() - started,
        }
        history.append(row)
        if best is None or macro_f1 > best["score"] + 1e-12:
            _atomic_torch_save(model.state_dict(), out / "best.pt")
            best = {"score": macro_f1, "epoch": epoch, "row": row.copy()}
        atomic_write_json(out / "history.json", history)
        print(
            f"epoch {epoch:02d} fit={row['fit_loss']:.4f} "
            f"cal={row['calibration_loss']:.4f} "
            f"cal_macro_f1={macro_f1:.4f} {row['seconds']:.1f}s"
        )

    if best is None:
        raise AssertionError("training produced no checkpoint")
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase21_isolated_local_rgb",
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "context_updates": 13,
        "feature_dim": int(normalized.shape[1]),
        "transform_contract": TRANSFORM_CONTRACT[args.arm],
        "local_rgb": str(local_rgb),
        "embeddings": str(embeddings),
        "protocol": protocol_contract(dataset.sequence_index),
        "n3_role_contract": {
            "fit_subjects": sorted(partitions["fit"]["subjects"]),
            "checkpoint_role": "calibration",
            "checkpoint_subjects": sorted(partitions["calibration"]["subjects"]),
            "one_shot_selection_subjects": sorted(partitions["selection"]["subjects"]),
            "selection_rows_used_for_optimizer_or_checkpointing": False,
            "protected_final_arrays_opened": False,
        },
        "checkpoint_metric": "calibration_endpoint_macro_f1",
        "checkpoint_tie_break": "earliest_epoch",
        "best_epoch": best["epoch"],
        "best_calibration_endpoint_macro_f1": best["row"][
            "calibration_endpoint_macro_f1"
        ],
        "device": str(device),
        "normalization_sha256": sha256_file(normalization_path),
        "best_checkpoint_sha256": sha256_file(out / "best.pt"),
        "history_sha256": sha256_file(out / "history.json"),
        "input_hashes": input_hashes(local_rgb, embeddings),
        "feature_provenance": dataset.provenance,
        "registered_run": (
            args.epochs == EPOCHS
            and args.batch_size == BATCH_SIZE
            and args.seed in (0, 1)
        ),
    }
    atomic_write_json(out / "config.json", config)
    print("wrote", out)


if __name__ == "__main__":
    main()
