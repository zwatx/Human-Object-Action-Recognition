#!/usr/bin/env python3
"""Evaluate clean factorized fusion and its causal controls on selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import boundary_aware_decode
from har.domain_video import shuffle_past_features
from har.evidence import sha256_file, write_once_json
from har.protocol import FINAL_SUBJECTS, SELECTION_SUBJECTS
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
    parser.add_argument("--protected-final-freeze")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    final_evaluation = args.protected_final_freeze is not None
    if args.mode == "skeleton" and (args.shuffle_video or args.force_missing_video):
        parser.error("video controls require gated mode")
    if final_evaluation and (
        args.mode != "gated" or args.shuffle_video or args.force_missing_video
    ):
        parser.error("protected final permits only the frozen gated candidate")
    data, run, out = map(Path, (args.data, args.run, args.out))
    out.mkdir(parents=True, exist_ok=True)
    cache_config = json.loads((data / "fusion_config.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if final_evaluation:
        freeze_path = Path(args.protected_final_freeze)
        freeze = json.loads(freeze_path.read_text())
        if not freeze.get("protected_final_authorized"):
            raise ValueError("protected final is not authorized")
        if cache_config.get("phase37_freeze_sha256") != sha256_file(freeze_path):
            raise ValueError("final cache belongs to a different freeze")
        if Path(cache_config.get("source_phase35_run", "")).resolve() != run.resolve():
            raise ValueError("final cache belongs to a different Phase 35 run")
        if cache_config.get("source_phase35_run_config_sha256") != sha256_file(
            run / "config.json"
        ):
            raise ValueError("frozen Phase 35 config drifted")
        if cache_config.get("rgb_dim") != config.get("rgb_dim"):
            raise ValueError("final video feature dimension drifted")
    elif Path(config.get("data", "")).resolve() != data.resolve():
        raise ValueError("fusion run was trained on different cached experts")
    if config.get("checkpoint_role") != "calibration":
        raise ValueError("Phase 35 run was not checkpointed on calibration")
    if config.get("selection_used_for_training_or_checkpointing") is not False:
        raise ValueError("Phase 35 run used selection during training")
    classes = json.loads((data / "classes.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    split = "val" if final_evaluation else "train"
    all_sequences = index["splits"][split]
    subjects = FINAL_SUBJECTS if final_evaluation else SELECTION_SUBJECTS
    sequences = [row for row in all_sequences if row["recording"][:3] in subjects]
    if {row["recording"][:3] for row in sequences} != set(subjects):
        raise ValueError("evaluation subject split is incomplete")
    if final_evaluation:
        claim_path = freeze_path.with_name(
            f"{freeze_path.stem}_evaluation_claim.json"
        )
        write_once_json(
            claim_path,
            {
                "artifact_version": 1,
                "status": "claimed",
                "phase37_freeze_sha256": sha256_file(freeze_path),
                "allowed_evaluations": 1,
            },
        )
    with np.load(data / f"{split}.npz", allow_pickle=False) as values:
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
                    current_available,
                    current_fresh,
                    reliability_skeleton_probabilities=skeleton_reliability,
                    reliability_rgb_probabilities=rgb,
                )
                if args.force_missing_video:
                    missing_exact &= torch.equal(fused, skeleton)
            class_sequences.append(fused.cpu().numpy())
            boundary_sequences.append(boundaries.cpu().numpy())
            gate_weights.append(weights.cpu().numpy())
    source_data = Path(cache_config["source_data"])
    family_of = load_family_map(source_data, classes[:-1])
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_sequences,
        boundary_sequences,
        boundary_targets,
        len(classes) - 1,
        family_of,
        len(classes) - 1,
        update_stride=cache_config["stride"],
        sustain=cache_config["decoder_sustain_updates"],
        boundary_tolerance_updates=cache_config["boundary_tolerance_updates"],
        decoder_refractory_updates=cache_config["decoder_refractory_updates"],
    )
    flat_classes = np.concatenate(class_sequences)
    flat_boundaries = np.concatenate(boundary_sequences)
    lengths = [row["stop"] - row["start"] for row in sequences]
    selected_labels = np.concatenate([labels[row["start"] : row["stop"]] for row in sequences])
    prediction_path = out / "stream_predictions.npz"
    with prediction_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(1),
            class_probabilities=flat_classes.astype(np.float32),
            boundary_probabilities=flat_boundaries.astype(np.float32),
            fusion_weights=np.concatenate(gate_weights).astype(np.float32),
            decoded_class_ids=np.concatenate(
                [
                    boundary_aware_decode(
                        c,
                        b,
                        sustain=cache_config["decoder_sustain_updates"],
                        refractory_updates=cache_config["decoder_refractory_updates"],
                    )
                    for c, b in zip(class_sequences, boundary_sequences)
                ]
            ).astype(np.int64),
            target_class_ids=selected_labels.astype(np.int64),
            sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
            sequence_stops=np.cumsum(lengths, dtype=np.int64),
            sequence_recordings=np.asarray([row["recording"] for row in sequences]),
        )
    report = {
        "artifact_version": 1,
        "experiment": "phase35_factorized_causal_fusion",
        "mode": args.mode,
        "shuffle_video": args.shuffle_video,
        "force_missing_video": args.force_missing_video,
        "missing_video_exact_skeleton": missing_exact,
        "split": "protected_final" if final_evaluation else "train_subject_selection",
        "selection_subjects": [] if final_evaluation else sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS) if final_evaluation else [],
        "protected_final_opened": final_evaluation,
        "evaluation_count": 1 if final_evaluation else 0,
        "prediction_sha256": sha256_file(prediction_path),
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    (out / "stream_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
