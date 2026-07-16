"""Evaluate reliability-gated RGB/skeleton fusion and its controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import boundary_aware_decode
from har.protocol import SELECTION_SUBJECTS
from har.reliability_fusion import (
    RGBExpert,
    ReliabilityFusionGate,
    factorized_fusion,
    full_class_fusion,
)
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device
from phase16_train_fusion import delay_rgb


def validate_eval_options(mode, fixed_weight, force_missing_rgb):
    if not 0.0 <= fixed_weight <= 1.0:
        raise ValueError("fixed weight must be between zero and one")
    if force_missing_rgb and mode != "gated":
        raise ValueError("forced missing RGB is defined only for gated fusion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--mode",
        choices=("skeleton", "rgb", "full-fixed", "factorized-fixed", "gated"),
        default="gated",
    )
    parser.add_argument("--split", choices=("selection", "final"), default="selection")
    parser.add_argument("--fixed-weight", type=float, default=0.5)
    parser.add_argument("--rgb-delay-updates", type=int)
    parser.add_argument("--force-missing-rgb", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    validate_eval_options(args.mode, args.fixed_weight, args.force_missing_rgb)

    data, run, out = Path(args.data), Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_config = json.loads((data / "fusion_config.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if Path(config.get("data", "")).resolve() != data.resolve():
        raise ValueError("fusion run was trained on different cached experts")
    if config["source_temporal_checkpoint_sha256"] != cache_config["source_temporal_checkpoint_sha256"]:
        raise ValueError("fusion run and cache use different temporal checkpoints")
    classes = json.loads((data / "classes.json").read_text())
    source_data = Path(cache_config["source_data"])
    source_split = "train" if args.split == "selection" else "val"
    all_sequences = json.loads((data / "sequence_index.json").read_text())["splits"][source_split]
    sequences = (
        [row for row in all_sequences if row["recording"][:3] in SELECTION_SUBJECTS]
        if args.split == "selection" else all_sequences
    )
    if args.split == "selection" and {row["recording"][:3] for row in sequences} != set(SELECTION_SUBJECTS):
        raise ValueError("selection split is missing P15 or P16")
    with np.load(data / f"{source_split}.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"])
        boundary_logits = np.asarray(values["boundary_logits"])
        rgb_features = np.asarray(values["rgb_features"])
        availability = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])
    delay = config["rgb_delay_updates"] if args.rgb_delay_updates is None else args.rgb_delay_updates
    rgb_features, availability, fresh = delay_rgb(
        rgb_features, availability, fresh, all_sequences, delay
    )
    if args.force_missing_rgb:
        availability[:] = False
        fresh[:] = False
    device = get_device() if args.device == "auto" else torch.device(args.device)
    rgb_model = RGBExpert(
        config["rgb_dim"], config["num_classes"], hidden_dim=config["rgb_hidden_dim"]
    ).to(device)
    rgb_model.load_state_dict(torch.load(run / "rgb.pt", map_location=device))
    rgb_model.eval()
    gate = ReliabilityFusionGate(config["families"], hidden_dim=config["gate_hidden_dim"]).to(device)
    gate.load_state_dict(torch.load(run / "gate_best.pt", map_location=device))
    gate.eval()

    class_sequences, boundary_sequences, gate_weights = [], [], []
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            skeleton_current_logits = torch.from_numpy(skeleton_logits[start:stop]).to(device)
            skeleton_raw = skeleton_current_logits.softmax(1)
            skeleton_reliability = (
                skeleton_current_logits / config["skeleton_temperature_for_reliability"]
            ).softmax(1)
            rgb_logits = rgb_model(torch.from_numpy(rgb_features[start:stop]).to(device))
            rgb_probabilities = (rgb_logits / config["rgb_temperature"]).softmax(1)
            boundary_probabilities = torch.from_numpy(boundary_logits[start:stop]).to(device).sigmoid()
            current_availability = torch.from_numpy(availability[start:stop]).to(device).bool()
            current_fresh = torch.from_numpy(fresh[start:stop]).to(device).bool()
            if args.mode == "skeleton":
                fused = skeleton_raw
                weights = torch.zeros((stop - start, len(config["families"])), device=device)
            elif args.mode == "rgb":
                fused = rgb_probabilities
                weights = torch.ones((stop - start, len(config["families"])), device=device)
            elif args.mode == "full-fixed":
                fused = full_class_fusion(
                    skeleton_raw, rgb_probabilities, args.fixed_weight
                )
                weights = torch.full((stop - start, len(config["families"])), args.fixed_weight, device=device)
            elif args.mode == "factorized-fixed":
                weights = torch.full((stop - start, len(config["families"])), args.fixed_weight, device=device)
                weights = torch.where(current_availability[:, None], weights, torch.zeros_like(weights))
                fused = factorized_fusion(skeleton_raw, rgb_probabilities, config["families"], weights)
            else:
                fused, weights = gate(
                    skeleton_raw,
                    rgb_probabilities,
                    boundary_probabilities,
                    current_availability,
                    current_fresh,
                    reliability_skeleton_probabilities=skeleton_reliability,
                    reliability_rgb_probabilities=rgb_probabilities,
                )
                if args.force_missing_rgb and not torch.equal(fused, skeleton_raw):
                    raise AssertionError("missing-RGB gated fusion did not exactly reproduce skeleton")
            class_sequences.append(fused.cpu().numpy())
            boundary_sequences.append(boundary_probabilities.cpu().numpy())
            gate_weights.append(weights.cpu().numpy())

    family_of = load_family_map(source_data, classes[:-1])
    metrics, per_recording = aggregate_stream_predictions(
        source_data, sequences, class_sequences, boundary_sequences, boundary_targets,
        len(classes) - 1, family_of, len(classes) - 1,
    )
    flat_classes = np.concatenate(class_sequences)
    flat_boundaries = np.concatenate(boundary_sequences)
    flat_weights = np.concatenate(gate_weights)
    selected_labels = np.concatenate([labels[int(row["start"]):int(row["stop"])] for row in sequences])
    selected_boundaries = np.concatenate([boundary_targets[int(row["start"]):int(row["stop"])] for row in sequences])
    metrics["fusion_weight_mean"] = float(flat_weights.mean())
    metrics["rgb_available_fraction"] = float(
        np.concatenate([availability[int(row["start"]):int(row["stop"])] for row in sequences]).mean()
    )
    lengths = [int(row["stop"]) - int(row["start"]) for row in sequences]
    prediction_path = out / "stream_predictions.npz"
    np.savez_compressed(
        prediction_path,
        artifact_version=np.int64(1),
        class_probabilities=flat_classes.astype(np.float32, copy=False),
        boundary_probabilities=flat_boundaries.astype(np.float32, copy=False),
        fusion_weights=flat_weights.astype(np.float32, copy=False),
        decoded_class_ids=np.concatenate([
            boundary_aware_decode(classes_, boundaries)
            for classes_, boundaries in zip(class_sequences, boundary_sequences)
        ]).astype(np.int64, copy=False),
        target_class_ids=selected_labels.astype(np.int64, copy=False),
        boundary_targets=selected_boundaries.astype(np.float32, copy=False),
        sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
        sequence_stops=np.cumsum(lengths, dtype=np.int64),
        sequence_recordings=np.asarray([row["recording"] for row in sequences], dtype="U"),
        background_id=np.int64(len(classes) - 1),
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": cache_config["source_data"],
        "fusion_data": args.data,
        "split": "train_subject_selection" if args.split == "selection" else "xsubject",
        "window": 45,
        "stride": cache_config["stride"],
        "model": "reliability_factorized_fusion",
        "mode": args.mode,
        "fixed_weight": args.fixed_weight,
        "rgb_delay_updates": delay,
        "force_missing_rgb": args.force_missing_rgb,
        "boundary_source": cache_config["source_temporal_run"],
        "recordings": len(sequences),
        "prediction_artifact": {"artifact_version": 1, "path": prediction_path.name, "updates": len(selected_labels)},
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    path = out / "stream_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
