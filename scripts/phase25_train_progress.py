#!/usr/bin/env python3
"""Train a small causal progress head using FIT subjects only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from har.action_progress import (
    ARTIFACT_VERSION,
    CausalProgressHead,
    PROGRESS_HIDDEN_DIM,
    PROGRESS_INPUT_DIM,
    progress_head_loss,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)
from har.train import get_device


INTERNAL_HOLDOUT_SUBJECTS = frozenset({"P11", "P12"})
INTERNAL_TRAIN_SUBJECTS = FIT_SUBJECTS - INTERNAL_HOLDOUT_SUBJECTS
FORBIDDEN_CACHE_FILES = ("selection.npz", "final.npz", "val.npz")
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
EPOCHS = 60


def validate_cache(data: Path) -> tuple[dict, dict]:
    """Require the exact FIT/calibration-only cache contract."""

    data = Path(data)
    config = json.loads((data / "config.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    protocol = config.get("protocol", {})
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != "phase25_causal_action_progress"
        or set(config.get("cached_roles", [])) != {"fit", "calibration"}
        or set(config.get("excluded_roles", [])) != {"selection", "final"}
        or protocol.get("protocol_id") != PROTOCOL_ID
        or set(protocol.get("fit_subjects", [])) != set(FIT_SUBJECTS)
        or set(protocol.get("calibration_subjects", []))
        != set(CALIBRATION_SUBJECTS)
        or set(protocol.get("selection_subjects", []))
        != set(SELECTION_SUBJECTS)
        or set(protocol.get("final_subjects", [])) != set(FINAL_SUBJECTS)
        or protocol.get("final_used_for_training_or_checkpointing") is not False
    ):
        raise ValueError("Phase 25 cache protocol drifted")
    if set(index.get("roles", {})) != {"fit", "calibration"}:
        raise ValueError("Phase 25 cache must contain only fit and calibration roles")
    if any((data / name).exists() for name in FORBIDDEN_CACHE_FILES):
        raise ValueError("Phase 25 cache contains selection or final arrays")
    for role in ("fit", "calibration"):
        if not (data / f"{role}.npz").is_file():
            raise ValueError(f"Phase 25 cache is missing {role}.npz")
        subjects = {row.get("subject") for row in index["roles"][role]}
        expected = FIT_SUBJECTS if role == "fit" else CALIBRATION_SUBJECTS
        if subjects != set(expected):
            raise ValueError(f"Phase 25 {role} subjects drifted")
    return config, index


def load_fit_arrays(data: Path) -> dict[str, np.ndarray | int]:
    """Load only the FIT artifact; calibration is intentionally not opened."""

    with np.load(Path(data) / "fit.npz", allow_pickle=False) as values:
        required = {
            "artifact_version",
            "features",
            "target_progress",
            "target_remaining_seconds",
            "active_mask",
            "completion_targets",
            "sequence_starts",
            "sequence_stops",
            "sequence_recordings",
            "background_id",
        }
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"FIT progress cache is missing arrays: {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != ARTIFACT_VERSION:
        raise ValueError("FIT progress artifact version drifted")
    features = arrays["features"]
    rows = len(features)
    if features.shape != (rows, PROGRESS_INPUT_DIM) or not np.isfinite(features).all():
        raise ValueError("FIT progress features are invalid")
    for name in (
        "target_progress",
        "target_remaining_seconds",
        "active_mask",
        "completion_targets",
    ):
        if arrays[name].shape != (rows,):
            raise ValueError(f"FIT {name} does not align with features")
    active = arrays["active_mask"].astype(bool)
    if (
        not active.any()
        or not np.isfinite(arrays["target_progress"][active]).all()
        or not np.isfinite(arrays["target_remaining_seconds"][active]).all()
        or not np.isin(arrays["completion_targets"], (0.0, 1.0)).all()
    ):
        raise ValueError("FIT progress targets are invalid")
    starts = arrays["sequence_starts"].astype(np.int64)
    stops = arrays["sequence_stops"].astype(np.int64)
    recordings = arrays["sequence_recordings"].astype(str)
    if (
        starts.shape != stops.shape
        or starts.shape != recordings.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != rows
        or not np.array_equal(starts[1:], stops[:-1])
        or np.any(stops <= starts)
    ):
        raise ValueError("FIT recording slices are invalid")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def subject_row_mask(arrays: dict, subjects: frozenset[str]) -> np.ndarray:
    mask = np.zeros(len(arrays["features"]), dtype=bool)
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        if str(recording)[:3] in subjects:
            mask[int(start) : int(stop)] = True
    return mask


def make_loader(arrays: dict, row_mask: np.ndarray, batch_size: int,
                shuffle: bool, generator: torch.Generator) -> DataLoader:
    indices = np.flatnonzero(row_mask)
    if not len(indices):
        raise ValueError("progress split has no rows")
    dataset = TensorDataset(
        torch.from_numpy(arrays["features"][indices].astype(np.float32)),
        torch.from_numpy(arrays["target_progress"][indices].astype(np.float32)),
        torch.from_numpy(
            arrays["target_remaining_seconds"][indices].astype(np.float32)
        ),
        torch.from_numpy(arrays["active_mask"][indices].astype(bool)),
        torch.from_numpy(arrays["completion_targets"][indices].astype(np.float32)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def run_epoch(model, loader, device, completion_pos_weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {
        name: 0.0
        for name in (
            "loss",
            "progress_loss",
            "remaining_loss",
            "interval_loss",
            "completion_loss",
        )
    }
    rows = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            features, progress, remaining, active, completion = (
                value.to(device) for value in batch
            )
            if training:
                optimizer.zero_grad()
            losses = progress_head_loss(
                model(features),
                progress,
                remaining,
                active,
                completion,
                completion_pos_weight,
            )
            if training:
                losses["loss"].backward()
                optimizer.step()
            count = len(features)
            for name in totals:
                totals[name] += float(losses[name].detach()) * count
            rows += count
    if not rows:
        raise ValueError("progress epoch has no rows")
    return {name: value / rows for name, value in totals.items()}


def _atomic_torch_save(value, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train_progress(data: Path, out: Path, seed: int, epochs: int = EPOCHS,
                   batch_size: int = BATCH_SIZE, device=None) -> dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    data, out = Path(data).resolve(), Path(out).resolve()
    cache_config, index = validate_cache(data)
    arrays = load_fit_arrays(data)
    indexed_recordings = [row["recording"] for row in index["roles"]["fit"]]
    if indexed_recordings != arrays["sequence_recordings"].astype(str).tolist():
        raise ValueError("FIT artifact and sequence index recording order drifted")
    train_mask = subject_row_mask(arrays, INTERNAL_TRAIN_SUBJECTS)
    holdout_mask = subject_row_mask(arrays, INTERNAL_HOLDOUT_SUBJECTS)
    if np.any(train_mask & holdout_mask) or not np.all(train_mask | holdout_mask):
        raise ValueError("FIT internal train and holdout rows do not partition the cache")

    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = make_loader(arrays, train_mask, batch_size, True, generator)
    holdout_loader = make_loader(arrays, holdout_mask, batch_size, False, generator)
    train_completion = arrays["completion_targets"][train_mask]
    positives = float(train_completion.sum())
    if positives <= 0 or positives >= len(train_completion):
        raise ValueError("internal FIT training rows need positive and negative completions")
    completion_pos_weight = (len(train_completion) - positives) / positives
    selected_device = torch.device(device) if device else get_device()
    model = CausalProgressHead().to(selected_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    out.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = -1
    history = []
    for epoch in range(epochs):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, selected_device, completion_pos_weight, optimizer
        )
        holdout_metrics = run_epoch(
            model, holdout_loader, selected_device, completion_pos_weight
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "fit_internal_holdout": holdout_metrics,
            "seconds": time.time() - started,
        }
        history.append(row)
        if holdout_metrics["loss"] < best_loss:
            best_loss = holdout_metrics["loss"]
            best_epoch = epoch
            _atomic_torch_save(model.state_dict(), out / "best.pt")
        atomic_write_json(out / "history.json", history)

    config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase25_causal_action_progress",
        "data": str(data),
        "seed": seed,
        "input_dim": PROGRESS_INPUT_DIM,
        "hidden_dim": PROGRESS_HIDDEN_DIM,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": batch_size,
        "epochs": epochs,
        "checkpoint_metric": "fit_internal_holdout_total_loss",
        "checkpoint_role": "fit_internal_holdout",
        "internal_train_subjects": sorted(INTERNAL_TRAIN_SUBJECTS),
        "internal_holdout_subjects": sorted(INTERNAL_HOLDOUT_SUBJECTS),
        "best_epoch": best_epoch,
        "best_holdout_loss": best_loss,
        "completion_pos_weight": completion_pos_weight,
        "protocol": cache_config["protocol"],
        "calibration_used_for_training_or_checkpointing": False,
        "selection_or_final_opened": False,
        "cache_config_sha256": sha256_file(data / "config.json"),
        "cache_sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "fit_artifact_sha256": sha256_file(data / "fit.npz"),
        "device": str(selected_device),
    }
    atomic_write_json(out / "config.json", config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase25_progress_dev_s0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = train_progress(
        Path(args.data), Path(args.out), args.seed, args.epochs,
        args.batch_size, args.device,
    )
    print(json.dumps({
        "seed": config["seed"],
        "best_epoch": config["best_epoch"],
        "best_holdout_loss": config["best_holdout_loss"],
    }, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
