"""Evaluate the adaptive-context head on the Phase16 continuous streams."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.adaptive_context import (
    AdaptiveContextHead,
    adaptive_fusion_weight,
    fuse_class_probabilities,
)
from har.causal_seg import CausalTCN
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device


def validate_tcn_alignment(
    temporal_sequences,
    sequences,
    temporal_labels,
    labels,
    temporal_boundaries,
    boundary_targets,
    temporal_checkpoint_sha256,
    source_checkpoint_sha256,
):
    if temporal_checkpoint_sha256 != source_checkpoint_sha256:
        raise ValueError("adaptive and temporal embeddings use different encoders")
    available = {
        (row["recording"], int(row["start"]), int(row["stop"]))
        for row in temporal_sequences
    }
    for sequence in sequences:
        key = (sequence["recording"], int(sequence["start"]), int(sequence["stop"]))
        if key not in available:
            raise ValueError("adaptive and temporal embedding sequence grids differ")
        start, stop = key[1:]
        if labels is not None and not np.array_equal(
            temporal_labels[start:stop], labels[start:stop]
        ):
            raise ValueError("adaptive and temporal class targets differ")
        if boundary_targets is not None and not np.array_equal(
            temporal_boundaries[start:stop], boundary_targets[start:stop]
        ):
            raise ValueError("adaptive and temporal boundary targets differ")


def load_tcn_predictions(
    data,
    run,
    sequences,
    device,
    source_checkpoint_sha256,
    *,
    split="val",
    labels=None,
    boundary_targets=None,
):
    data = Path(data)
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    temporal_index = json.loads((data / "sequence_index.json").read_text())
    temporal_sequences = temporal_index["splits"][split]
    with np.load(data / f"{split}.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        temporal_labels = np.asarray(values["y"])
        temporal_boundaries = np.asarray(values["boundary"])
    validate_tcn_alignment(
        temporal_sequences,
        sequences,
        temporal_labels,
        labels,
        temporal_boundaries,
        boundary_targets,
        embedding_config.get("source_checkpoint_sha256"),
        source_checkpoint_sha256,
    )
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()
    class_probabilities = []
    boundary_probabilities = []
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            batch = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            class_logits, boundary_logits = model(batch)
            class_probabilities.append(class_logits.softmax(-1))
            boundary_probabilities.append(boundary_logits.sigmoid())
    return class_probabilities, boundary_probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--selection-mode",
        choices=("predicted", "predicted-no-reset", "fixed15", "fixed30", "fixed45", "teacher"),
        default="predicted",
    )
    parser.add_argument("--boundary-data")
    parser.add_argument("--boundary-run")
    parser.add_argument("--temporal-class-weight", type=float, default=0.0)
    parser.add_argument(
        "--fusion-mode",
        choices=("none", "fixed", "age", "boundary", "age-boundary"),
        default="none",
    )
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    embedding_config = json.loads((data / "adaptive_embedding_config.json").read_text())
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    action_classes = classes[:-1]
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, action_classes)
    index = json.loads((data / "sequence_index.json").read_text())
    sequences = index["splits"]["val"]
    with np.load(data / "val.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        boundary_targets = np.asarray(values["boundary"])
        scale_targets = np.asarray(values["scale_target"])

    device = get_device()
    model = AdaptiveContextHead(
        config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        scales=config["context_scales"],
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()
    if bool(args.boundary_data) != bool(args.boundary_run):
        raise ValueError("--boundary-data and --boundary-run must be supplied together")
    if not 0.0 <= args.temporal_class_weight <= 1.0:
        raise ValueError("--temporal-class-weight must be between zero and one")
    fusion_mode = args.fusion_mode
    if fusion_mode == "none" and args.temporal_class_weight:
        fusion_mode = "fixed"
    if fusion_mode == "fixed" and not args.temporal_class_weight:
        raise ValueError("fixed fusion requires a positive --temporal-class-weight")
    external_classes = external_boundaries = None
    if args.boundary_data:
        external_classes, external_boundaries = load_tcn_predictions(
            args.boundary_data,
            args.boundary_run,
            sequences,
            device,
            embedding_config["source_checkpoint_sha256"],
            labels=None,
            boundary_targets=boundary_targets,
        )
    elif fusion_mode != "none":
        raise ValueError("temporal class fusion requires --boundary-data and --boundary-run")
    class_probabilities, boundary_probabilities = [], []
    adaptive_weights = []
    scale_counts = np.zeros(len(config["context_scales"]), dtype=np.int64)
    age_errors = []
    with np.load(data / "val.npz", allow_pickle=False) as values:
        age_targets = np.asarray(values["age"])
    with torch.no_grad():
        for sequence_index, sequence in enumerate(sequences):
            start, stop = int(sequence["start"]), int(sequence["stop"])
            batch = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            all_logits, internal_boundary_logits, ages = model.all_outputs(batch)
            reset_probabilities = (
                external_boundaries[sequence_index]
                if external_boundaries is not None
                else internal_boundary_logits.sigmoid()
            )
            if args.selection_mode.startswith("predicted"):
                logits, _, ages, selected = model.predict_sequence(
                    batch,
                    boundary_threshold=config["boundary_threshold"],
                    reset_probabilities=reset_probabilities,
                    reset_enabled=args.selection_mode == "predicted",
                )
            elif args.selection_mode == "teacher":
                selected = torch.from_numpy(scale_targets[start:stop]).unsqueeze(0).to(device)
                logits, _, ages = model(batch, selected)
            else:
                scale = int(args.selection_mode.removeprefix("fixed"))
                scale_index = config["context_scales"].index(scale)
                selected = torch.full(
                    (1, stop - start), scale_index, dtype=torch.long, device=device
                )
                logits = torch.gather(
                    all_logits,
                    2,
                    selected[..., None, None].expand(
                        1, stop - start, 1, config["num_classes"]
                    ),
                ).squeeze(2)
            adaptive_probabilities = logits.softmax(-1)
            if fusion_mode == "fixed":
                temporal_weight = args.temporal_class_weight
            elif fusion_mode in ("age", "age-boundary"):
                adaptive_weight = adaptive_fusion_weight(
                    ages,
                    max(config["context_scales"]),
                    reset_probabilities if fusion_mode == "age-boundary" else None,
                )
                temporal_weight = 1.0 - adaptive_weight
            elif fusion_mode == "boundary":
                adaptive_weight = reset_probabilities.clamp(0.0, 1.0)
                temporal_weight = 1.0 - adaptive_weight
            else:
                temporal_weight = None
            if temporal_weight is not None:
                adaptive_probabilities = fuse_class_probabilities(
                    adaptive_probabilities,
                    external_classes[sequence_index],
                    temporal_weight,
                )
                if isinstance(temporal_weight, torch.Tensor):
                    adaptive_weights.extend((1.0 - temporal_weight)[0].cpu().tolist())
                else:
                    adaptive_weights.extend(
                        [1.0 - temporal_weight] * adaptive_probabilities.shape[1]
                    )
            class_probabilities.append(adaptive_probabilities[0].cpu().numpy())
            boundary_probabilities.append(reset_probabilities[0].cpu().numpy())
            scale_counts += np.bincount(
                selected[0].cpu().numpy(), minlength=len(scale_counts)
            )
            age_errors.extend(
                np.abs(ages[0].cpu().numpy() - age_targets[start:stop]).tolist()
            )

    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_probabilities,
        boundary_probabilities,
        boundary_targets,
        len(action_classes),
        family_of,
        background_id,
        boundary_threshold=config["boundary_threshold"],
    )
    total_scales = int(scale_counts.sum())
    metrics["age_mae_frames"] = float(np.mean(age_errors))
    metrics["context_scale_counts"] = {
        str(scale): int(count)
        for scale, count in zip(config["context_scales"], scale_counts)
    }
    metrics["context_scale_fractions"] = {
        str(scale): float(count / total_scales)
        for scale, count in zip(config["context_scales"], scale_counts)
    }
    metrics["adaptive_class_weight_mean"] = (
        float(np.mean(adaptive_weights)) if adaptive_weights else 1.0
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": embedding_config["source_data"],
        "embedding_data": args.data,
        "split": "xsubject",
        "window": max(config["context_scales"]),
        "context_scales": config["context_scales"],
        "stride": embedding_config["stride"],
        "adaptive_context": True,
        "boundary_reset": config["boundary_reset"],
        "selection_mode": args.selection_mode,
        "boundary_source": args.boundary_run or "adaptive_head",
        "temporal_class_source": args.boundary_run if fusion_mode != "none" else None,
        "temporal_class_weight": args.temporal_class_weight,
        "fusion_mode": fusion_mode,
        "diagnostic_oracle": args.selection_mode == "teacher",
        "sustain": 2,
        "thresholds": [0.0],
        "boundary_threshold": config["boundary_threshold"],
        "recordings": len(sequences),
        "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    path = out / "stream_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
