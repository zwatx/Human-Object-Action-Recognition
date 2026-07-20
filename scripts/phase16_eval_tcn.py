"""Evaluate the registered Phase 16 temporal model on continuous streams."""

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
)
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.protocol import (
    CLEAN_PROTOCOL_ID,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
    protocol_contract,
)
from har.train import get_device


BOUNDARY_THRESHOLD = 0.5
DECODER_SUSTAIN = 2
DECODER_REFRACTORY = 1
EVAL_CHUNK_UPDATES = 24


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_selection_protocol(config, embedding_config, sequence_index):
    protocol_id = (config.get("protocol") or {}).get("protocol_id")
    expected = (
        clean_protocol_contract(sequence_index)
        if protocol_id == CLEAN_PROTOCOL_ID
        else protocol_contract(sequence_index)
    )
    if config.get("protocol") != expected or embedding_config.get("protocol") != expected:
        raise ValueError("selection evaluation requires a clean development run")
    return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--split", choices=("selection", "final"), default="final"
    )
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    update_stride = int(config.get("update_stride", UPDATE_STRIDE))
    memory_updates = int(config.get("memory_updates", MEMORY_UPDATES))
    window_frames = int(embedding_config.get("window", WINDOW_FRAMES))
    if int(embedding_config.get("stride", UPDATE_STRIDE)) != update_stride:
        raise ValueError("temporal run and embeddings use different update grids")
    boundary_tolerance_updates = max(1, round(15 / update_stride))
    decoder_sustain = int(config.get("decoder_sustain_updates", DECODER_SUSTAIN))
    decoder_refractory = int(
        config.get("decoder_refractory_updates", DECODER_REFRACTORY)
    )
    index = json.loads((data / "sequence_index.json").read_text())
    development_protocol = None
    if args.split == "selection":
        development_protocol = validate_selection_protocol(
            config, embedding_config, index
        )
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase 16 class contract drifted")
    action_classes = classes[:-1]
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, action_classes)
    source_split = "train" if args.split == "selection" else "val"
    all_sequences = index["splits"][source_split]
    sequences = (
        [
            row
            for row in all_sequences
            if row["recording"][:3] in SELECTION_SUBJECTS
        ]
        if args.split == "selection"
        else all_sequences
    )
    if args.split == "selection" and {
        row["recording"][:3] for row in sequences
    } != set(SELECTION_SUBJECTS):
        raise ValueError("selection split is missing P15 or P16")
    with np.load(data / f"{source_split}.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])

    device = get_device()
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
        expected_memory_updates=memory_updates,
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()

    class_probability_sequences = []
    boundary_probability_sequences = []

    with torch.no_grad():
        for sequence in sequences:
            start, stop = sequence["start"], sequence["stop"]
            recording_embeddings = torch.from_numpy(
                embeddings[start:stop]
            ).unsqueeze(0).to(device)
            class_parts = []
            boundary_parts = []
            state = None
            for chunk_start in range(0, recording_embeddings.shape[1], EVAL_CHUNK_UPDATES):
                chunk = recording_embeddings[
                    :, chunk_start : chunk_start + EVAL_CHUNK_UPDATES
                ]
                class_logits, boundary_logits, state = model.forward_stream(chunk, state)
                class_parts.append(class_logits)
                boundary_parts.append(boundary_logits)
            class_probabilities = torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy()
            boundary_probabilities = torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy()

            class_probability_sequences.append(class_probabilities)
            boundary_probability_sequences.append(boundary_probabilities)

    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_probability_sequences,
        boundary_probability_sequences,
        boundary_targets,
        len(action_classes),
        family_of,
        background_id,
        update_stride=update_stride,
        sustain=decoder_sustain,
        boundary_threshold=BOUNDARY_THRESHOLD,
        boundary_tolerance_updates=boundary_tolerance_updates,
        decoder_refractory_updates=decoder_refractory,
    )

    flat_class_probabilities = np.concatenate(class_probability_sequences)
    flat_boundary_probabilities = np.concatenate(boundary_probability_sequences)
    decoded = np.concatenate(
        [
            boundary_aware_decode(
                class_probabilities,
                boundary_probabilities,
                sustain=decoder_sustain,
                boundary_threshold=BOUNDARY_THRESHOLD,
                refractory_updates=decoder_refractory,
            )
            for class_probabilities, boundary_probabilities in zip(
                class_probability_sequences, boundary_probability_sequences
            )
        ]
    )
    selected_labels = np.concatenate(
        [labels[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    selected_boundaries = np.concatenate(
        [
            boundary_targets[int(row["start"]):int(row["stop"])]
            for row in sequences
        ]
    )
    if not (
        len(flat_class_probabilities)
        == len(flat_boundary_probabilities)
        == len(decoded)
        == len(selected_labels)
        == len(selected_boundaries)
    ):
        raise ValueError("prediction artifact arrays are not aligned")
    expected_labels = []
    expected_boundaries = []
    for sequence in sequences:
        with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
            stream_labels, stream_boundaries = endpoint_targets(
                np.asarray(stream["gt"]), np.asarray(stream["ends"]), background_id
            )
        expected_labels.append(stream_labels)
        expected_boundaries.append(stream_boundaries)
    if not np.array_equal(selected_labels, np.concatenate(expected_labels)):
        raise ValueError("cached endpoint labels disagree with source stream targets")
    if not np.array_equal(selected_boundaries, np.concatenate(expected_boundaries)):
        raise ValueError("cached boundary targets disagree with source stream targets")
    lengths = [int(row["stop"]) - int(row["start"]) for row in sequences]
    prediction_path = out / "stream_predictions.npz"
    np.savez_compressed(
        prediction_path,
        artifact_version=np.int64(1),
        class_probabilities=flat_class_probabilities.astype(np.float32, copy=False),
        boundary_probabilities=flat_boundary_probabilities.astype(np.float32, copy=False),
        decoded_class_ids=decoded.astype(np.int64, copy=False),
        target_class_ids=selected_labels.astype(np.int64, copy=False),
        boundary_targets=selected_boundaries.astype(np.float32, copy=False),
        sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
        sequence_stops=np.cumsum(lengths, dtype=np.int64),
        source_sequence_starts=np.asarray(
            [row["start"] for row in sequences], dtype=np.int64
        ),
        source_sequence_stops=np.asarray(
            [row["stop"] for row in sequences], dtype=np.int64
        ),
        sequence_recordings=np.asarray([row["recording"] for row in sequences], dtype="U"),
        background_id=np.int64(background_id),
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": embedding_config["source_data"],
        "embedding_data": args.data,
        "split": (
            "train_subject_selection" if args.split == "selection" else "xsubject"
        ),
        "window": window_frames,
        "stride": update_stride,
        "causal_memory_updates": memory_updates,
        "causal_memory_frames": memory_updates * update_stride,
        "sustain": decoder_sustain,
        "thresholds": [0.0],
        "boundary_tol_sec": 0.5,
        "boundary_tolerance_updates": boundary_tolerance_updates,
        "boundary_threshold": BOUNDARY_THRESHOLD,
        "decoder_sustain": decoder_sustain,
        "decoder_refractory_updates": decoder_refractory,
        "recordings": len(sequences),
        "source_artifact_version": int(embedding_config["artifact_version"]),
        "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "temporal_checkpoint_sha256": sha256(run / "best.pt"),
        "protocol": development_protocol,
        "prediction_artifact": {
            "artifact_version": 1,
            "path": prediction_path.name,
            "sha256": sha256(prediction_path),
            "updates": int(len(selected_labels)),
            "experts": ["temporal"],
            "class_ids": "0..13_background_last",
            "alignment": (
                f"flattened sequence_index {source_split} slices in listed order"
            ),
        },
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    (out / "stream_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", out / "stream_report.json")


if __name__ == "__main__":
    main()
