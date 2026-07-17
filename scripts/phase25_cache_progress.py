#!/usr/bin/env python3
"""Cache frozen causal features and development-only action-progress targets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from har.action_progress import (
    ARTIFACT_VERSION,
    action_run_durations,
    build_progress_features,
    causal_action_age,
    duration_priors,
    fit_isotonic_clock,
    progress_targets,
)
from har.causal_seg import CausalTCN, boundary_aware_decode, endpoint_targets
from har.evidence import atomic_write_json, sha256_file
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
    protocol_partitions,
    validate_split_array_lengths,
)
from har.train import get_device


EVAL_CHUNK_UPDATES = 24
UPDATE_SECONDS = 0.5
FPS = 30.0


def validate_clean_sources(embedding_config, temporal_config, sequence_index):
    """Require the frozen clean protocol and reject cached final features."""

    expected = protocol_contract(sequence_index)
    if embedding_config.get("protocol") != expected:
        raise ValueError("progress cache requires clean-protocol embeddings")
    if temporal_config.get("protocol") != expected:
        raise ValueError("progress cache requires a clean-protocol temporal model")
    if embedding_config.get("final_split_cached") is not False:
        raise ValueError("progress cache refuses embeddings with a cached final split")
    if temporal_config.get("embedding_config") != embedding_config:
        raise ValueError("temporal checkpoint and embedding provenance differ")
    return expected


def _merge_duration_values(destination, source):
    for class_id, values in source.items():
        destination[int(class_id)].extend(float(value) for value in values)


def cache_role(
    role,
    sequences,
    embeddings,
    labels,
    boundaries,
    source_data,
    model,
    device,
    background_id,
    num_action_classes,
):
    arrays = defaultdict(list)
    local_sequences = []
    durations = defaultdict(list)
    cursor = 0
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            recording_embeddings = torch.from_numpy(
                embeddings[start:stop]
            ).unsqueeze(0).to(device)
            class_parts, boundary_parts, hidden_parts = [], [], []
            state = None
            for chunk_start in range(0, len(recording_embeddings[0]), EVAL_CHUNK_UPDATES):
                chunk = recording_embeddings[
                    :, chunk_start : chunk_start + EVAL_CHUNK_UPDATES
                ]
                class_logits, boundary_logits, hidden, state = (
                    model.forward_stream_with_features(chunk, state)
                )
                class_parts.append(class_logits)
                boundary_parts.append(boundary_logits)
                hidden_parts.append(hidden)
            class_probabilities = torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy()
            boundary_probabilities = torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy()
            hidden = torch.cat(hidden_parts, dim=1)[0].cpu().numpy()
            decoded = boundary_aware_decode(
                class_probabilities,
                boundary_probabilities,
                sustain=2,
                boundary_threshold=0.5,
                refractory_updates=1,
            )
            age = causal_action_age(decoded, background_id, UPDATE_SECONDS)
            features = build_progress_features(hidden, class_probabilities, age)

            with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
                gt = np.asarray(stream["gt"], dtype=np.int64)
                ends = np.asarray(stream["ends"], dtype=np.int64)
            targets = progress_targets(gt, ends, FPS)
            expected_labels, expected_boundaries = endpoint_targets(gt, ends, background_id)
            if not np.array_equal(expected_labels, labels[start:stop]):
                raise ValueError(f"{sequence['recording']}: cached class targets drifted")
            if not np.array_equal(expected_boundaries, boundaries[start:stop]):
                raise ValueError(f"{sequence['recording']}: cached boundary targets drifted")
            if len(features) != stop - start or len(features) != len(ends):
                raise ValueError(f"{sequence['recording']}: progress cache alignment drifted")

            length = len(features)
            arrays["features"].append(features)
            arrays["class_probabilities"].append(class_probabilities.astype(np.float32))
            arrays["boundary_probabilities"].append(boundary_probabilities.astype(np.float32))
            arrays["decoded_class_ids"].append(decoded.astype(np.int64))
            arrays["decoded_age_seconds"].append(age.astype(np.float32))
            arrays["target_progress"].append(targets["progress"])
            arrays["target_remaining_seconds"].append(targets["remaining_seconds"])
            arrays["active_mask"].append(targets["active_mask"])
            arrays["completion_targets"].append(targets["completion"])
            arrays["target_class_ids"].append(expected_labels.astype(np.int64))
            arrays["boundary_targets"].append(expected_boundaries.astype(np.float32))
            arrays["update_frames"].append(ends.astype(np.int64))
            local_sequences.append(
                {
                    "recording": sequence["recording"],
                    "subject": sequence["recording"][:3],
                    "role": role,
                    "start": cursor,
                    "stop": cursor + length,
                    "source_start": start,
                    "source_stop": stop,
                }
            )
            cursor += length
            _merge_duration_values(
                durations, action_run_durations(gt, FPS, num_action_classes)
            )
    flattened = {name: np.concatenate(parts) for name, parts in arrays.items()}
    return flattened, local_sequences, durations


def save_role(path, arrays, sequences, background_id):
    starts = np.asarray([row["start"] for row in sequences], dtype=np.int64)
    stops = np.asarray([row["stop"] for row in sequences], dtype=np.int64)
    recordings = np.asarray([row["recording"] for row in sequences], dtype="U")
    np.savez_compressed(
        path,
        artifact_version=np.int64(ARTIFACT_VERSION),
        **arrays,
        sequence_starts=starts,
        sequence_stops=stops,
        sequence_recordings=recordings,
        background_id=np.int64(background_id),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase18_embeddings_dev_s0")
    parser.add_argument("--temporal-run", default="outputs/phase18/skeleton_tcn_s0")
    parser.add_argument("--out", default="data/phase25_progress_dev_s0")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    data = Path(args.data)
    temporal_run = Path(args.temporal_run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    temporal_config = json.loads((temporal_run / "config.json").read_text())
    sequence_index = json.loads((data / "sequence_index.json").read_text())
    protocol = validate_clean_sources(
        embedding_config, temporal_config, sequence_index
    )
    partitions = protocol_partitions(sequence_index)
    with np.load(data / "train.npz", allow_pickle=False) as values:
        if int(np.asarray(values["artifact_version"]).item()) != 1:
            raise ValueError("progress source embedding artifact version drifted")
        embeddings = np.asarray(values["embeddings"], dtype=np.float32)
        labels = np.asarray(values["y"], dtype=np.int64)
        boundaries = np.asarray(values["boundary"], dtype=np.float32)
    validate_split_array_lengths(
        sequence_index["splits"]["train"], (embeddings, labels, boundaries), "train"
    )
    classes = json.loads((data / "classes.json").read_text())
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("progress source class contract drifted")
    background_id = len(classes) - 1
    source_data = Path(embedding_config["source_data"])
    device = torch.device(args.device) if args.device else get_device()
    model = CausalTCN(
        num_classes=temporal_config["num_classes"],
        input_dim=temporal_config["input_dim"],
        hidden_dim=temporal_config["hidden_dim"],
        dropout=temporal_config["dropout"],
        dilations=temporal_config["dilations"],
        kernel_size=temporal_config["kernel_size"],
    ).to(device)
    model.load_state_dict(torch.load(temporal_run / "best.pt", map_location=device))
    model.eval()

    role_results = {}
    for role in ("fit", "calibration"):
        arrays, sequences, durations = cache_role(
            role,
            partitions[role]["sequences"],
            embeddings,
            labels,
            boundaries,
            source_data,
            model,
            device,
            background_id,
            background_id,
        )
        save_role(out / f"{role}.npz", arrays, sequences, background_id)
        role_results[role] = {"arrays": arrays, "sequences": sequences, "durations": durations}
        print(f"{role}: updates={len(arrays['features'])} recordings={len(sequences)}")

    class_medians, global_median = duration_priors(
        role_results["fit"]["durations"], background_id
    )
    fit_arrays = role_results["fit"]["arrays"]
    isotonic = fit_isotonic_clock(
        fit_arrays["decoded_age_seconds"],
        fit_arrays["target_progress"],
        fit_arrays["target_remaining_seconds"],
        fit_arrays["active_mask"],
    )
    clock = {
        "class_median_duration_seconds": class_medians.astype(float).tolist(),
        "global_median_duration_seconds": global_median,
        "isotonic": isotonic,
        "fit_subjects": sorted(FIT_SUBJECTS),
    }
    atomic_write_json(out / "clock.json", clock)
    atomic_write_json(
        out / "sequence_index.json",
        {
            "artifact_version": ARTIFACT_VERSION,
            "roles": {
                role: result["sequences"] for role, result in role_results.items()
            },
        },
    )
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase25_causal_action_progress",
        "source_data": args.data,
        "source_temporal_run": args.temporal_run,
        "source_embedding_sha256": sha256_file(data / "train.npz"),
        "source_temporal_checkpoint_sha256": sha256_file(temporal_run / "best.pt"),
        "source_sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "protocol": protocol,
        "cached_roles": ["fit", "calibration"],
        "excluded_roles": ["selection", "final"],
        "excluded_subjects": sorted(SELECTION_SUBJECTS | FINAL_SUBJECTS),
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "update_seconds": UPDATE_SECONDS,
        "fps": FPS,
        "progress_target": "(update_frame-action_start)/max(action_end-action_start,1)",
        "remaining_target": "(action_end-update_frame)/30",
        "completion_target": "action_to_background_or_action_to_action_in_update_interval",
        "input": "frozen_hidden_128+class_probabilities_14+log1p_decoded_age_1",
        "input_dim": 143,
        "device": str(device),
    }
    atomic_write_json(out / "config.json", config)
    print("wrote", out)


if __name__ == "__main__":
    main()
