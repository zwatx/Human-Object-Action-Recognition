#!/usr/bin/env python3
"""Train clean-protocol RGB controls and calibrated class-only fusion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from har.causal_seg import CausalTCN
from har.protocol import protocol_contract, protocol_partitions, validate_split_array_lengths
from har.stream_audit import atomic_write_json, sha256_file
from har.temporal_rgb import (
    calibrated_probability_fusion,
    shuffled_temporal_rgb_features,
    temporal_rgb_features,
)
from har.train import get_device
from phase16_train_fusion import fit_temperature


ARTIFACT_VERSION = 1
CONTEXT_UPDATES = 13
VARIANTS = (
    "stateless",
    "ordered_raw",
    "endpoint_preserving_history_shuffle",
    "temporal_augmented",
    "derived_history_shuffle",
)


def endpoint_context_indices(sequences, length, *, shuffle_history=False, seed=0):
    """Return right-aligned causal 13-update contexts with the endpoint fixed last."""

    indices = np.full((length, CONTEXT_UPDATES), -1, dtype=np.int64)
    cursor = 0
    rng = np.random.default_rng(seed)
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start != cursor or stop <= start or stop > length:
            raise ValueError("recording slices must contiguously cover the feature rows")
        for current in range(start, stop):
            history = np.arange(max(start, current - 12), current, dtype=np.int64)
            if shuffle_history and len(history) > 1:
                history = rng.permutation(history)
            context = np.concatenate((history, np.asarray([current], dtype=np.int64)))
            indices[current, -len(context) :] = context
        cursor = stop
    if cursor != length:
        raise ValueError("recording slices must cover every feature row")
    return indices


def normalize_from_fit(features, fit_indices, binary_tail=0):
    """Z-score from frozen fit rows only, leaving optional binary tail columns raw."""

    features = np.asarray(features, dtype=np.float32)
    fit_indices = np.asarray(fit_indices, dtype=np.int64)
    if features.ndim != 2 or not len(fit_indices) or not np.isfinite(features).all():
        raise ValueError("normalization requires finite 2-D features and fit rows")
    mean = features[fit_indices].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features[fit_indices].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    if binary_tail:
        if binary_tail > features.shape[1]:
            raise ValueError("binary tail exceeds the feature dimension")
        mean[-binary_tail:] = 0.0
        std[-binary_tail:] = 1.0
    normalized = (features - mean) / std
    if not np.isfinite(normalized).all():
        raise ValueError("normalized RGB features are not finite")
    return normalized.astype(np.float32, copy=False), mean, std


def build_variant_features(variant, rgb, sequences, availability, fresh, fit_indices, seed):
    if variant not in VARIANTS:
        raise ValueError(f"unknown RGB variant {variant!r}")
    if variant in ("temporal_augmented", "derived_history_shuffle"):
        builder = (
            temporal_rgb_features
            if variant == "temporal_augmented"
            else lambda *values: shuffled_temporal_rgb_features(*values, seed=seed)
        )
        features = builder(rgb, sequences, availability, fresh)
        binary_tail = 2
    else:
        features = np.asarray(rgb, dtype=np.float32)
        binary_tail = 0
    normalized, mean, std = normalize_from_fit(features, fit_indices, binary_tail)
    contexts = None
    if variant != "stateless":
        contexts = endpoint_context_indices(
            sequences,
            len(features),
            shuffle_history=variant == "endpoint_preserving_history_shuffle",
            seed=seed,
        )
    return normalized, contexts, mean, std


class RGBEndpointDataset(Dataset):
    def __init__(self, features, labels, boundaries, rows, contexts=None):
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.boundaries = torch.from_numpy(np.asarray(boundaries, dtype=np.float32))
        self.rows = np.asarray(rows, dtype=np.int64)
        self.contexts = None if contexts is None else np.asarray(contexts, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        row = int(self.rows[item])
        if self.contexts is None:
            features = self.features[row]
        else:
            source = self.contexts[row]
            valid = source >= 0
            features = torch.zeros(CONTEXT_UPDATES, self.features.shape[1])
            features[torch.from_numpy(valid)] = self.features[torch.from_numpy(source[valid])]
        return features, self.labels[row], self.boundaries[row]


class StatelessRGB(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.class_head = nn.Linear(hidden_dim, num_classes)
        self.boundary_head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        encoded = self.encoder(features)
        return self.class_head(encoded), self.boundary_head(encoded).squeeze(1)


class ContextRGB(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.temporal = CausalTCN(
            num_classes=num_classes,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, contexts):
        classes, boundaries = self.temporal(contexts)
        return classes[:, -1], boundaries[:, -1]


def run_model(model, loader, device, boundary_pos_weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    class_outputs, boundary_outputs = [], []
    total_loss = total_class_loss = total_boundary_loss = correct = rows = 0
    for features, labels, boundaries in loader:
        features, labels, boundaries = (
            features.to(device), labels.to(device), boundaries.to(device)
        )
        if training:
            optimizer.zero_grad()
        class_logits, boundary_logits = model(features)
        class_loss = F.cross_entropy(class_logits, labels)
        boundary_loss = F.binary_cross_entropy_with_logits(
            boundary_logits,
            boundaries,
            pos_weight=torch.as_tensor(boundary_pos_weight, device=device),
        )
        loss = class_loss + boundary_loss
        if training:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach()) * len(labels)
        total_class_loss += float(class_loss.detach()) * len(labels)
        total_boundary_loss += float(boundary_loss.detach()) * len(labels)
        correct += int((class_logits.argmax(1) == labels).sum())
        rows += len(labels)
        class_outputs.append(class_logits.detach().cpu())
        boundary_outputs.append(boundary_logits.detach().cpu())
    return {
        "loss": total_loss / rows,
        "class_loss": total_class_loss / rows,
        "boundary_loss": total_boundary_loss / rows,
        "accuracy": correct / rows,
        "rows": rows,
        "class_logits": torch.cat(class_outputs),
        "boundary_logits": torch.cat(boundary_outputs),
    }


def calibrated_fusion(skeleton, rgb, availability, weight):
    boundaries = np.zeros(len(skeleton), dtype=np.float32)
    fused, _ = calibrated_probability_fusion(
        skeleton,
        rgb,
        boundaries,
        boundaries,
        availability,
        rgb_weight=weight,
    )
    return fused


def select_fusion_weight(skeleton, rgb, labels, availability, grid_size=101):
    if grid_size < 2:
        raise ValueError("fusion grid needs at least two weights")
    best_weight, best_loss = 0.0, float("inf")
    labels = np.asarray(labels, dtype=np.int64)
    for weight in np.linspace(0.0, 1.0, grid_size):
        fused = calibrated_fusion(skeleton, rgb, availability, float(weight))
        loss = float(-np.log(fused[np.arange(len(labels)), labels].clip(1e-12)).mean())
        if loss < best_loss - 1e-12:
            best_weight, best_loss = float(weight), loss
    return best_weight, best_loss


def load_cache(data: Path):
    config_path = data / "fusion_config.json"
    index_path = data / "sequence_index.json"
    config = json.loads(config_path.read_text())
    index = json.loads(index_path.read_text())
    expected = protocol_contract(index)
    if (
        config.get("protocol") != expected
        or config.get("final_split_cached") is not False
        or config.get("protected_final_arrays_opened") is not False
        or config.get("sequence_index_sha256") != sha256_file(index_path)
        or config.get("train_cache_sha256") != sha256_file(data / "train.npz")
    ):
        raise ValueError("RGB cache does not satisfy the clean development protocol")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        arrays = {name: np.asarray(values[name]) for name in (
            "skeleton_logits", "boundary_logits", "rgb_features",
            "availability", "fresh_detection", "y", "boundary",
        )}
        version = int(np.asarray(values["artifact_version"]).item())
    rows = len(arrays["y"])
    if (
        version != 1
        or arrays["skeleton_logits"].shape != (rows, 14)
        or arrays["boundary_logits"].shape != (rows,)
        or arrays["rgb_features"].ndim != 2
        or arrays["rgb_features"].shape[0] != rows
        or arrays["availability"].shape != (rows,)
        or arrays["fresh_detection"].shape != (rows,)
        or arrays["boundary"].shape != (rows,)
        or not all(
            np.isfinite(arrays[name]).all()
            for name in ("skeleton_logits", "boundary_logits", "rgb_features", "boundary")
        )
        or not np.isin(arrays["availability"], (0, 1)).all()
        or not np.isin(arrays["fresh_detection"], (0, 1)).all()
        or not np.isin(arrays["boundary"], (0.0, 1.0)).all()
        or np.any((arrays["y"] < 0) | (arrays["y"] >= 14))
    ):
        raise ValueError("unsupported RGB cache artifact")
    validate_split_array_lengths(index["splits"]["train"], arrays.values(), "train")
    if arrays["rgb_features"].shape[1] != config.get("rgb_dim"):
        raise ValueError("RGB feature dimension disagrees with cache config")
    return config, index, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data, out = Path(args.data).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_config, index, arrays = load_cache(data)
    partitions = protocol_partitions(index)
    fit = partitions["fit"]["indices"]
    calibration = partitions["calibration"]["indices"]
    selection = partitions["selection"]["indices"]
    features, contexts, mean, std = build_variant_features(
        args.variant,
        arrays["rgb_features"],
        index["splits"]["train"],
        arrays["availability"],
        arrays["fresh_detection"],
        fit,
        args.seed,
    )
    with (out / ".normalization.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, mean=mean, std=std)
    (out / ".normalization.npz.tmp").replace(out / "normalization.npz")

    fit_boundaries = arrays["boundary"][fit]
    positives = float(fit_boundaries.sum())
    if positives <= 0:
        raise ValueError("fit subjects have no boundary targets")
    boundary_pos_weight = (len(fit_boundaries) - positives) / positives
    fit_loader = DataLoader(
        RGBEndpointDataset(features, arrays["y"], arrays["boundary"], fit, contexts),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    selection_loader = DataLoader(
        RGBEndpointDataset(
            features, arrays["y"], arrays["boundary"], selection, contexts
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    model = (
        StatelessRGB(features.shape[1], 14)
        if args.variant == "stateless"
        else ContextRGB(features.shape[1], 14)
    )
    device = get_device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        started = time.time()
        train_row = run_model(model, fit_loader, device, boundary_pos_weight, optimizer)
        with torch.no_grad():
            selection_row = run_model(model, selection_loader, device, boundary_pos_weight)
        row = {
            "epoch": epoch,
            "fit_loss": train_row["loss"],
            "fit_class_loss": train_row["class_loss"],
            "fit_boundary_loss": train_row["boundary_loss"],
            "fit_accuracy": train_row["accuracy"],
            "selection_loss": selection_row["loss"],
            "selection_class_loss": selection_row["class_loss"],
            "selection_boundary_loss": selection_row["boundary_loss"],
            "selection_accuracy": selection_row["accuracy"],
            "seconds": time.time() - started,
        }
        history.append(row)
        if row["selection_class_loss"] < best_loss:
            best_loss = row["selection_class_loss"]
            torch.save(model.state_dict(), out / "best.pt")
        atomic_write_json(out / "history.json", history)
        print(
            f"epoch {epoch:02d} fit {row['fit_loss']:.4f} "
            f"selection {row['selection_loss']:.4f} {row['seconds']:.1f}s"
        )

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    all_loader = DataLoader(
        RGBEndpointDataset(
            features, arrays["y"], arrays["boundary"], np.arange(len(features)), contexts
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    with torch.no_grad():
        outputs = run_model(model, all_loader, device, boundary_pos_weight)
    logits = outputs["class_logits"]
    labels = torch.from_numpy(arrays["y"]).long()
    rgb_temperature = fit_temperature(
        logits[calibration].to(device), labels[calibration].to(device)
    )
    rgb_probabilities = torch.softmax(logits / rgb_temperature, dim=1).numpy()
    skeleton_probabilities = torch.softmax(
        torch.from_numpy(arrays["skeleton_logits"]), dim=1
    ).numpy()
    fusion_weight, fusion_calibration_nll = select_fusion_weight(
        skeleton_probabilities[calibration],
        rgb_probabilities[calibration],
        arrays["y"][calibration],
        arrays["availability"][calibration],
    )
    prediction_path = out / "train_predictions.npz"
    with (out / ".train_predictions.npz.tmp").open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            rgb_class_probabilities=rgb_probabilities.astype(np.float32, copy=False),
            rgb_boundary_probabilities=torch.sigmoid(
                outputs["boundary_logits"]
            ).numpy().astype(np.float32, copy=False),
        )
    (out / ".train_predictions.npz.tmp").replace(prediction_path)
    config = {
        **vars(args),
        "data": str(data),
        "protocol": protocol_contract(index),
        "final_used_for_training_calibration_or_selection": False,
        "feature_dim": int(features.shape[1]),
        "context_updates": None if contexts is None else CONTEXT_UPDATES,
        "checkpoint_metric": "P15/P16 RGB class cross-entropy",
        "boundary_loss_role": "fit-only auxiliary; fused evaluation preserves skeleton boundaries",
        "normalization_fit_subjects": sorted(partitions["fit"]["subjects"]),
        "checkpoint_subjects": sorted(partitions["selection"]["subjects"]),
        "calibration_subjects": sorted(partitions["calibration"]["subjects"]),
        "rgb_temperature": rgb_temperature,
        "skeleton_temperature": 1.0,
        "fusion_weight": fusion_weight,
        "fusion_calibration_nll": fusion_calibration_nll,
        "fusion_boundary_source": "frozen_skeleton_tcn",
        "source_temporal_checkpoint_sha256": cache_config[
            "source_temporal_checkpoint_sha256"
        ],
        "cache_artifact_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "normalization_sha256": sha256_file(out / "normalization.npz"),
        "best_checkpoint_sha256": sha256_file(out / "best.pt"),
        "prediction_artifact": {
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": len(features),
        },
        "device": str(device),
    }
    atomic_write_json(out / "config.json", config)
    print("wrote", out)


if __name__ == "__main__":
    main()
