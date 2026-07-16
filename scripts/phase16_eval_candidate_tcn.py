"""Evaluate the typed-transition Phase16 TCN candidate on final streams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import (
    MEMORY_UPDATES,
    UPDATE_STRIDE,
    WINDOW_FRAMES,
    CausalTCN,
    boundary_aware_decode,
    endpoint_targets,
    typed_transition_targets,
)
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.protocol import SELECTION_SUBJECTS
from har.train import get_device


EVAL_CHUNK_UPDATES = 24


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_candidate_source(config, data, embedding_config):
    if Path(config.get("data", "")).resolve() != Path(data).resolve():
        raise ValueError("candidate checkpoint was trained on different embeddings")
    if config.get("embedding_config") != embedding_config:
        raise ValueError("candidate checkpoint embedding provenance differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=("selection", "final"), default="selection")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    if config.get("model") != "causal_tcn_typed_segment":
        raise ValueError("run is not the typed-transition TCN candidate")
    if config.get("memory_updates") != MEMORY_UPDATES:
        raise ValueError("candidate TCN does not use the registered memory")
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    validate_candidate_source(config, data, embedding_config)
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase16 class contract drifted")
    action_classes = classes[:-1]
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, action_classes)
    source_split = "train" if args.split == "selection" else "val"
    all_sequences = json.loads((data / "sequence_index.json").read_text())["splits"][source_split]
    sequences = (
        [row for row in all_sequences if row["recording"][:3] in SELECTION_SUBJECTS]
        if args.split == "selection" else all_sequences
    )
    if args.split == "selection" and {row["recording"][:3] for row in sequences} != set(SELECTION_SUBJECTS):
        raise ValueError("selection split is missing P15 or P16")
    with np.load(data / f"{source_split}.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
        typed_transitions=True,
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()

    class_sequences = []
    boundary_sequences = []
    typed_sequences = []
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            recording = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            class_parts, boundary_parts, typed_parts = [], [], []
            state = None
            for chunk_start in range(0, recording.shape[1], EVAL_CHUNK_UPDATES):
                outputs = model.forward_stream_with_typed(
                    recording[:, chunk_start : chunk_start + EVAL_CHUNK_UPDATES], state
                )
                class_parts.append(outputs[0])
                boundary_parts.append(outputs[1])
                typed_parts.append(outputs[2])
                state = outputs[3]
            class_sequences.append(torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy())
            boundary_sequences.append(torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy())
            typed_sequences.append(torch.cat(typed_parts, dim=1).sigmoid()[0].cpu().numpy())

    typed_head_trained = config.get("typed_weight", 0.0) > 0.0
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_sequences,
        boundary_sequences,
        boundary_targets,
        len(action_classes),
        family_of,
        background_id,
        typed_transition_probabilities=typed_sequences if typed_head_trained else None,
    )
    flat_classes = np.concatenate(class_sequences)
    flat_boundaries = np.concatenate(boundary_sequences)
    flat_typed = np.concatenate(typed_sequences)
    decoded = np.concatenate(
        [
            boundary_aware_decode(classes_, boundaries)
            for classes_, boundaries in zip(class_sequences, boundary_sequences)
        ]
    )
    expected_labels, expected_boundaries, expected_typed = [], [], []
    for sequence in sequences:
        with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
            current_labels, current_boundaries = endpoint_targets(
                gt, ends, background_id
            )
            current_typed = typed_transition_targets(gt, ends)
        expected_labels.append(current_labels)
        expected_boundaries.append(current_boundaries)
        expected_typed.append(current_typed)
    selected_labels = np.concatenate(
        [labels[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    selected_boundaries = np.concatenate(
        [boundary_targets[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    if not np.array_equal(selected_labels, np.concatenate(expected_labels)):
        raise ValueError("cached endpoint labels disagree with source stream targets")
    if not np.array_equal(selected_boundaries, np.concatenate(expected_boundaries)):
        raise ValueError("cached boundary targets disagree with source stream targets")
    lengths = [int(row["stop"]) - int(row["start"]) for row in sequences]
    prediction_path = out / "stream_predictions.npz"
    artifact = {
        "artifact_version": np.int64(1),
        "class_probabilities": flat_classes.astype(np.float32, copy=False),
        "boundary_probabilities": flat_boundaries.astype(np.float32, copy=False),
        "decoded_class_ids": decoded.astype(np.int64, copy=False),
        "target_class_ids": selected_labels.astype(np.int64, copy=False),
        "boundary_targets": selected_boundaries.astype(np.float32, copy=False),
        "sequence_starts": np.cumsum([0] + lengths[:-1], dtype=np.int64),
        "sequence_stops": np.cumsum(lengths, dtype=np.int64),
        "source_sequence_starts": np.asarray([row["start"] for row in sequences], dtype=np.int64),
        "source_sequence_stops": np.asarray([row["stop"] for row in sequences], dtype=np.int64),
        "sequence_recordings": np.asarray([row["recording"] for row in sequences], dtype="U"),
        "background_id": np.int64(background_id),
    }
    if typed_head_trained:
        artifact["typed_transition_probabilities"] = flat_typed.astype(
            np.float32, copy=False
        )
        artifact["typed_transition_targets"] = np.concatenate(expected_typed).astype(
            np.float32, copy=False
        )
    np.savez_compressed(prediction_path, **artifact)
    history = json.loads((run / "history.json").read_text())
    selected_row = min(
        (row for row in history if row.get("checkpoint_eligible", True)),
        key=lambda row: row["selection"]["loss"],
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": embedding_config["source_data"],
        "embedding_data": args.data,
        "split": "train_subject_selection" if args.split == "selection" else "xsubject",
        "window": WINDOW_FRAMES,
        "stride": UPDATE_STRIDE,
        "causal_memory_updates": MEMORY_UPDATES,
        "model": config["model"],
        "sustain": 2,
        "thresholds": [0.0],
        "boundary_threshold": 0.5,
        "recordings": len(sequences),
        "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "candidate_checkpoint_sha256": sha256(run / "best.pt"),
        "selected_epoch": selected_row["epoch"],
        "typed_head_trained": typed_head_trained,
        "prediction_artifact": {
            "artifact_version": 1,
            "path": prediction_path.name,
            "updates": int(len(selected_labels)),
            "experts": ["temporal"] + (["typed_transition"] if typed_head_trained else []),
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
