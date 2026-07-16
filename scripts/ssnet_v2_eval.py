"""Evaluate discrete cumulative-scale SSNet-v2 on Phase16 streams."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.adaptive_context import DiscreteScaleContextHead, fuse_class_probabilities
from har.causal_seg import boundary_aware_decode
from har.protocol import SELECTION_SUBJECTS
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device
from ssnet_eval import load_tcn_predictions


def evaluation_sequences(index, split):
    if split == "final":
        return "val", index["splits"]["val"]
    if split != "selection":
        raise ValueError(f"unknown evaluation split: {split}")
    sequences = [
        row for row in index["splits"]["train"]
        if row["recording"][:3] in SELECTION_SUBJECTS
    ]
    if {row["recording"][:3] for row in sequences} != set(SELECTION_SUBJECTS):
        raise ValueError("selection split is missing P15 or P16 recordings")
    return "train", sequences


def flattened_sequence_offsets(sequences):
    lengths = [int(row["stop"]) - int(row["start"]) for row in sequences]
    if any(length <= 0 for length in lengths):
        raise ValueError("evaluation sequences must be non-empty")
    return (
        np.cumsum([0] + lengths[:-1], dtype=np.int64),
        np.cumsum(lengths, dtype=np.int64),
    )


def resolve_temperature(requested, configured):
    temperature = configured if requested is None else requested
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return temperature


def validate_prediction_artifact(path, expected_updates):
    with np.load(path, allow_pickle=False) as values:
        for key in (
            "class_probabilities", "boundary_probabilities", "decoded_class_ids",
            "target_class_ids", "boundary_targets",
        ):
            if len(values[key]) != expected_updates:
                raise ValueError(f"prediction artifact {key} length differs")
        for key in ("adaptive_class_probabilities", "temporal_class_probabilities"):
            if key in values and len(values[key]) != expected_updates:
                raise ValueError(f"prediction artifact {key} length differs")
        starts = np.asarray(values["sequence_starts"])
        stops = np.asarray(values["sequence_stops"])
        if not len(starts) or starts[0] != 0 or stops[-1] != expected_updates:
            raise ValueError("prediction artifact sequence offsets do not cover updates")
        if not np.array_equal(starts[1:], stops[:-1]) or np.any(stops <= starts):
            raise ValueError("prediction artifact sequence offsets are not contiguous")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--split", choices=("selection", "final"), default="selection"
    )
    parser.add_argument(
        "--selection-mode",
        choices=("soft", "hard", "teacher", "fixed15", "fixed30", "fixed45"),
        default="soft",
    )
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--boundary-data")
    parser.add_argument("--boundary-run")
    parser.add_argument("--boundary-prior-strength", type=float, default=0.0)
    parser.add_argument("--temporal-class-weight", type=float, default=0.0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if bool(args.boundary_data) != bool(args.boundary_run):
        raise ValueError("--boundary-data and --boundary-run must be supplied together")
    if args.boundary_prior_strength < 0:
        raise ValueError("--boundary-prior-strength must be nonnegative")
    if not 0.0 <= args.temporal_class_weight <= 1.0:
        raise ValueError("--temporal-class-weight must be between zero and one")
    if (args.boundary_prior_strength or args.temporal_class_weight) and not args.boundary_data:
        raise ValueError("boundary prior and temporal fusion require a temporal model")

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    if config.get("model") != "discrete_scale":
        raise ValueError("run is not a discrete-scale SSNet-v2 checkpoint")
    embedding_config = json.loads((data / "adaptive_embedding_config.json").read_text())
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    action_classes = classes[:-1]
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, action_classes)
    index = json.loads((data / "sequence_index.json").read_text())
    source_split, sequences = evaluation_sequences(index, args.split)
    with np.load(data / f"{source_split}.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])
        scale_targets = np.asarray(values["scale_target"])
        previous_targets = np.asarray(values["previous_y"])
    with np.load(source_data / f"{source_split}.npz", allow_pickle=False) as values:
        source_labels = np.asarray(values["y"])
        source_boundaries = np.asarray(values["boundary"])
    if not np.array_equal(labels, source_labels):
        raise ValueError("adaptive cache and source class targets differ")
    if not np.array_equal(boundary_targets, source_boundaries):
        raise ValueError("adaptive cache and source boundary targets differ")
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start < 0 or stop > len(labels) or stop <= start:
            raise ValueError(f"invalid evaluation sequence slice: {sequence}")

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = DiscreteScaleContextHead(
        config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        scales=config["context_scales"],
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()
    temperature = resolve_temperature(args.temperature, config["temperature"])

    temporal_classes = temporal_boundaries = None
    if args.boundary_data:
        temporal_classes, temporal_boundaries = load_tcn_predictions(
            args.boundary_data,
            args.boundary_run,
            sequences,
            device,
            embedding_config["source_checkpoint_sha256"],
            split=source_split,
            labels=labels,
            boundary_targets=boundary_targets,
        )

    class_probabilities = []
    adaptive_probability_sequences = []
    boundary_probability_sequences = []
    scale_counts = np.zeros(len(config["context_scales"]), dtype=np.int64)
    scale_correct = previous_correct = previous_count = 0
    gate_entropies = []
    with torch.no_grad():
        for sequence_index, sequence in enumerate(sequences):
            start, stop = int(sequence["start"]), int(sequence["stop"])
            batch = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            if args.selection_mode == "teacher":
                mode = "teacher"
                indices = torch.from_numpy(scale_targets[start:stop]).unsqueeze(0).to(device)
            elif args.selection_mode.startswith("fixed"):
                mode = "fixed"
                scale = int(args.selection_mode.removeprefix("fixed"))
                scale_index = config["context_scales"].index(scale)
                indices = torch.full(
                    (1, stop - start), scale_index, dtype=torch.long, device=device
                )
            else:
                mode = args.selection_mode
                indices = None
            boundary_prior = (
                temporal_boundaries[sequence_index]
                if args.boundary_prior_strength
                else None
            )
            outputs = model(
                batch,
                selection_mode=mode,
                temperature=temperature,
                scale_indices=indices,
                boundary_prior=boundary_prior,
                boundary_prior_strength=args.boundary_prior_strength,
            )
            adaptive_probabilities = outputs[0].softmax(-1)
            adaptive_probability_sequences.append(adaptive_probabilities[0].cpu().numpy())
            if args.temporal_class_weight:
                fused = fuse_class_probabilities(
                    adaptive_probabilities,
                    temporal_classes[sequence_index],
                    args.temporal_class_weight,
                )
            else:
                fused = adaptive_probabilities
            class_probabilities.append(fused[0].cpu().numpy())
            boundaries = (
                temporal_boundaries[sequence_index]
                if temporal_boundaries is not None
                else outputs[1].sigmoid()
            )
            boundary_probability_sequences.append(boundaries[0].cpu().numpy())
            selected = outputs[-1].argmax(-1)[0].cpu().numpy()
            scale_counts += np.bincount(selected, minlength=len(scale_counts))
            scale_correct += int(np.count_nonzero(selected == scale_targets[start:stop]))
            previous_prediction = outputs[3].argmax(-1)[0].cpu().numpy()
            previous_mask = previous_targets[start:stop] != -100
            previous_correct += int(
                np.count_nonzero(
                    previous_prediction[previous_mask]
                    == previous_targets[start:stop][previous_mask]
                )
            )
            previous_count += int(previous_mask.sum())
            weights = outputs[-1][0].clamp_min(1e-12)
            gate_entropies.extend((-(weights * weights.log()).sum(-1)).cpu().tolist())

    selected_labels = np.concatenate(
        [labels[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    selected_boundary_targets = np.concatenate(
        [boundary_targets[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_probabilities,
        boundary_probability_sequences,
        boundary_targets,
        len(action_classes),
        family_of,
        background_id,
    )
    total_scales = int(scale_counts.sum())
    metrics.update(
        {
            "scale_accuracy": scale_correct / len(selected_labels),
            "scale_entropy_mean": float(np.mean(gate_entropies)),
            "context_scale_counts": {
                str(scale): int(count)
                for scale, count in zip(config["context_scales"], scale_counts)
            },
            "context_scale_fractions": {
                str(scale): float(count / total_scales)
                for scale, count in zip(config["context_scales"], scale_counts)
            },
            "previous_accuracy": previous_correct / previous_count if previous_count else None,
            "previous_targets": previous_count,
        }
    )
    flat_classes = np.concatenate(class_probabilities)
    flat_boundaries = np.concatenate(boundary_probability_sequences)
    decoded = np.concatenate(
        [
            boundary_aware_decode(classes_, boundaries)
            for classes_, boundaries in zip(
                class_probabilities, boundary_probability_sequences
            )
        ]
    )
    prediction_path = out / "stream_predictions.npz"
    sequence_starts, sequence_stops = flattened_sequence_offsets(sequences)
    artifact = {
        "artifact_version": np.int64(1),
        "class_probabilities": flat_classes.astype(np.float32, copy=False),
        "adaptive_class_probabilities": np.concatenate(
            adaptive_probability_sequences
        ).astype(np.float32, copy=False),
        "boundary_probabilities": flat_boundaries.astype(np.float32, copy=False),
        "decoded_class_ids": decoded.astype(np.int64, copy=False),
        "target_class_ids": selected_labels.astype(np.int64, copy=False),
        "boundary_targets": selected_boundary_targets.astype(np.float32, copy=False),
        "sequence_starts": sequence_starts,
        "sequence_stops": sequence_stops,
        "source_sequence_starts": np.asarray(
            [row["start"] for row in sequences], dtype=np.int64
        ),
        "source_sequence_stops": np.asarray(
            [row["stop"] for row in sequences], dtype=np.int64
        ),
        "sequence_recordings": np.asarray([row["recording"] for row in sequences], dtype="U"),
        "background_id": np.int64(background_id),
    }
    if temporal_classes is not None:
        artifact["temporal_class_probabilities"] = torch.cat(
            temporal_classes, dim=1
        )[0].cpu().numpy().astype(np.float32, copy=False)
    np.savez_compressed(prediction_path, **artifact)
    validate_prediction_artifact(prediction_path, len(selected_labels))
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": embedding_config["source_data"],
        "embedding_data": args.data,
        "split": "train_subject_selection" if args.split == "selection" else "xsubject",
        "window": max(config["context_scales"]),
        "context_scales": config["context_scales"],
        "stride": embedding_config["stride"],
        "adaptive_context": True,
        "model": "discrete_scale",
        "selection_mode": args.selection_mode,
        "temperature": temperature,
        "boundary_source": args.boundary_run or "discrete_scale_head",
        "boundary_prior_strength": args.boundary_prior_strength,
        "temporal_class_source": args.boundary_run if args.temporal_class_weight else None,
        "temporal_class_weight": args.temporal_class_weight,
        "diagnostic_oracle": args.selection_mode == "teacher",
        "sustain": 2,
        "thresholds": [0.0],
        "boundary_threshold": 0.5,
        "recordings": len(sequences),
        "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "prediction_artifact": {
            "artifact_version": 1,
            "path": prediction_path.name,
            "updates": int(len(selected_labels)),
            "experts": ["adaptive"] + (["temporal"] if temporal_classes is not None else []),
            "alignment": f"flattened sequence_index {source_split} slices in listed order",
        },
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    path = out / "stream_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
