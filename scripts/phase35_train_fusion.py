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
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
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
    calibration_tensor = torch.from_numpy(calibration)
    rgb_temperature = fit_temperature(
        rgb_logits[calibration_tensor].to(device),
        labels_cpu[calibration_tensor].to(device),
    )
    skeleton_temperature = fit_temperature(
        skeleton_logits[calibration_tensor].to(device),
        labels_cpu[calibration_tensor].to(device),
    )
    skeleton_raw = skeleton_logits.softmax(1).to(device)
    skeleton_reliability = (skeleton_logits / skeleton_temperature).softmax(1).to(device)
    rgb_probabilities = (rgb_logits / rgb_temperature).softmax(1).to(device)
    boundary_probabilities = torch.from_numpy(boundary_logits).sigmoid().to(device)
    availability_tensor = torch.from_numpy(availability).bool()
    fresh_tensor = torch.from_numpy(fresh).bool().to(device)
    labels_tensor = labels_cpu.to(device)
    family_classes = {value for family in families for value in family}
    fit_family = torch.as_tensor(
        [index for index in fit if labels[index] in family_classes], dtype=torch.long
    )
    calibration_family = torch.as_tensor(
        [index for index in calibration if labels[index] in family_classes],
        dtype=torch.long,
    )
    gate = ReliabilityFusionGate(families).to(device)
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    best_calibration = float("inf")
    gate_history = []
    for epoch in range(args.gate_epochs):
        fit_row = gate_loss_and_accuracy(
            gate, skeleton_raw, skeleton_reliability, rgb_probabilities,
            boundary_probabilities, availability_tensor, fresh_tensor, labels_tensor,
            fit_family, device, 512, gate_optimizer, args.modality_dropout, generator,
        )
        calibration_row = gate_loss_and_accuracy(
            gate, skeleton_raw, skeleton_reliability, rgb_probabilities,
            boundary_probabilities, availability_tensor, fresh_tensor, labels_tensor,
            calibration_family, device, 1024,
        )
        gate_history.append(
            {"epoch": epoch, "fit": fit_row, "calibration": calibration_row}
        )
        if calibration_row["loss"] < best_calibration:
            best_calibration = calibration_row["loss"]
            torch.save(gate.state_dict(), out / "gate_best.pt")
    torch.save(gate.state_dict(), out / "gate_last.pt")
    config = {
        "model": "phase35_factorized_causal_fusion",
        "data": args.data,
        "seed": args.seed,
        "families": [list(family) for family in families],
        "rgb_dim": cache_config["rgb_dim"],
        "num_classes": len(classes),
        "rgb_hidden_dim": 256,
        "gate_hidden_dim": 16,
        "rgb_epochs": args.rgb_epochs,
        "gate_epochs": args.gate_epochs,
        "modality_dropout": args.modality_dropout,
        "rgb_temperature": rgb_temperature,
        "skeleton_temperature_for_reliability": skeleton_temperature,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "checkpoint_role": "calibration",
        "selection_used_for_training_or_checkpointing": False,
        "protected_final_used": False,
        "source_temporal_checkpoint_sha256": cache_config["source_temporal_checkpoint_sha256"],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "history.json").write_text(
        json.dumps({"rgb": rgb_history, "gate": gate_history}, indent=2)
    )


if __name__ == "__main__":
    main()
