#!/usr/bin/env python3
"""Train clean factorized fusion with calibration-only checkpointing."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from phase16_train_fusion import (
    fit_temperature,
    fusion_families,
    gate_loss_and_accuracy,
    probabilities,
)
from har.protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS, sequence_indices
from har.reliability_fusion import RGBExpert, ReliabilityFusionGate
from har.train import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rgb-epochs", type=int, default=30)
    parser.add_argument("--gate-epochs", type=int, default=60)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.rgb_epochs, args.gate_epochs) < 1:
        raise ValueError("training epochs must be positive")
    if not 0 <= args.modality_dropout < 1:
        raise ValueError("modality dropout must be in [0,1)")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_config = json.loads((data / "fusion_config.json").read_text())
    if cache_config.get("protocol", {}).get("checkpoint_role") != "calibration":
        raise ValueError("Phase 35 requires the clean calibration protocol")
    classes = json.loads((data / "classes.json").read_text())
    sequences = json.loads((data / "sequence_index.json").read_text())["splits"]["train"]
    families = fusion_families(Path(cache_config["source_data"]), classes)
    with np.load(data / "train.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"])
        boundary_logits = np.asarray(values["boundary_logits"])
        rgb_features = np.asarray(values["rgb_features"])
        availability = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
        labels = np.asarray(values["y"])
    fit = sequence_indices(sequences, FIT_SUBJECTS)
    calibration = sequence_indices(sequences, CALIBRATION_SUBJECTS)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    rgb_model = RGBExpert(cache_config["rgb_dim"], len(classes)).to(device)
    counts = np.bincount(labels[fit], minlength=len(classes)).clip(min=1)
    weights = torch.from_numpy(np.sqrt(counts.sum() / counts)).float().to(device)
    weights /= weights.mean()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(rgb_features[fit]), torch.from_numpy(labels[fit])
        ),
        batch_size=256,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(rgb_model.parameters(), lr=1e-3, weight_decay=1e-4)
    rgb_history = []
    for epoch in range(args.rgb_epochs):
        rgb_model.train()
        total = correct = rows = 0
        started = time.time()
        for features, current_labels in loader:
            features = features.to(device)
            current_labels = current_labels.to(device)
            optimizer.zero_grad()
            logits = rgb_model(features)
            loss = F.cross_entropy(logits, current_labels, weight=weights)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(features)
            correct += int((logits.argmax(1) == current_labels).sum())
            rows += len(features)
        rgb_history.append(
            {
                "epoch": epoch,
                "loss": total / rows,
                "accuracy": correct / rows,
                "seconds": time.time() - started,
            }
        )
    torch.save(rgb_model.state_dict(), out / "rgb.pt")
    rgb_logits = probabilities(rgb_model, rgb_features, device)
    skeleton_logits = torch.from_numpy(skeleton_logits)
    labels_cpu = torch.from_numpy(labels).long()
