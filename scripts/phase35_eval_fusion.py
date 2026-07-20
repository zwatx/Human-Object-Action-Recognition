#!/usr/bin/env python3
"""Evaluate clean factorized fusion and its causal controls on selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import boundary_aware_decode
from har.domain_video import shuffle_past_features
from har.evidence import sha256_file
from har.protocol import SELECTION_SUBJECTS
from har.reliability_fusion import RGBExpert, ReliabilityFusionGate
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("skeleton", "gated"), default="gated")
    parser.add_argument("--shuffle-video", action="store_true")
    parser.add_argument("--force-missing-video", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=3501)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.mode == "skeleton" and (args.shuffle_video or args.force_missing_video):
        parser.error("video controls require gated mode")
    data, run, out = map(Path, (args.data, args.run, args.out))
    out.mkdir(parents=True, exist_ok=True)
    cache_config = json.loads((data / "fusion_config.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if Path(config.get("data", "")).resolve() != data.resolve():
        raise ValueError("fusion run was trained on different cached experts")
    if config.get("checkpoint_role") != "calibration":
        raise ValueError("Phase 35 run was not checkpointed on calibration")
    if config.get("selection_used_for_training_or_checkpointing") is not False:
        raise ValueError("Phase 35 run used selection during training")
    classes = json.loads((data / "classes.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    all_sequences = index["splits"]["train"]
    sequences = [
        row for row in all_sequences if row["recording"][:3] in SELECTION_SUBJECTS
    ]
    if {row["recording"][:3] for row in sequences} != set(SELECTION_SUBJECTS):
        raise ValueError("selection split is incomplete")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"])
        boundary_logits = np.asarray(values["boundary_logits"])
        rgb_features = np.asarray(values["rgb_features"])
        availability = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])
    if args.shuffle_video:
        rgb_features = shuffle_past_features(
            rgb_features, all_sequences, args.shuffle_seed
        )
    if args.force_missing_video:
        availability = np.zeros_like(availability, dtype=bool)
        fresh = np.zeros_like(fresh, dtype=bool)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    rgb_model = RGBExpert(
        config["rgb_dim"], config["num_classes"], config["rgb_hidden_dim"]
    ).to(device)
    rgb_model.load_state_dict(torch.load(run / "rgb.pt", map_location=device))
    rgb_model.eval()
    gate = ReliabilityFusionGate(
        config["families"], hidden_dim=config["gate_hidden_dim"]
    ).to(device)
    gate.load_state_dict(torch.load(run / "gate_best.pt", map_location=device))
    gate.eval()
    class_sequences, boundary_sequences, gate_weights = [], [], []
    missing_exact = True
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            current_logits = torch.from_numpy(skeleton_logits[start:stop]).to(device)
            skeleton = current_logits.softmax(1)
            skeleton_reliability = (
                current_logits / config["skeleton_temperature_for_reliability"]
            ).softmax(1)
            rgb_logits = rgb_model(torch.from_numpy(rgb_features[start:stop]).to(device))
            rgb = (rgb_logits / config["rgb_temperature"]).softmax(1)
            boundaries = torch.from_numpy(boundary_logits[start:stop]).to(device).sigmoid()
            current_available = torch.from_numpy(availability[start:stop]).to(device).bool()
            current_fresh = torch.from_numpy(fresh[start:stop]).to(device).bool()
            if args.mode == "skeleton":
                fused = skeleton
                weights = torch.zeros((stop - start, len(config["families"])), device=device)
            else:
                fused, weights = gate(
                    skeleton,
                    rgb,
                    boundaries,
