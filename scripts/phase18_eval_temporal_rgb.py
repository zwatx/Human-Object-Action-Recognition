#!/usr/bin/env python3
"""Evaluate clean-protocol RGB controls with skeleton-preserving fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import boundary_aware_decode, window_context_buckets
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions, endpoint_subset_metrics
from har.temporal_rgb import calibrated_probability_fusion
from phase18_train_temporal_rgb import load_cache


ARTIFACT_VERSION = 1
MODES = (
    "skeleton",
    "rgb",
    "fused",
    "forced_missing",
    "recording_mismatch_fused",
)
CONTEXT_BUCKETS = (
    "background_only",
    "single_action_only",
    "background_plus_action",
    "multiple_action",
)


def localize_sequences(sequences):
    local, cursor = [], 0
    for sequence in sequences:
        length = int(sequence["stop"]) - int(sequence["start"])
        local.append(
            {
                **sequence,
                "source_start": int(sequence["start"]),
                "source_stop": int(sequence["stop"]),
                "start": cursor,
                "stop": cursor + length,
            }
        )
        cursor += length
    return local


def select_rows(values, sequences):
    return np.concatenate(
        [values[int(row["start"]) : int(row["stop"])] for row in sequences]
    )


def recording_mismatch(values, availability, sequences):
    """Rotate recordings and align donor rows by relative recording progress."""

    values = np.asarray(values)
    availability = np.asarray(availability)
    if len(sequences) < 2:
        raise ValueError("recording-mismatch control needs at least two recordings")
    output = np.empty_like(values)
    output_availability = np.empty_like(availability)
    mapping = []
    for index, target in enumerate(sequences):
        source = sequences[(index + 1) % len(sequences)]
        target_start, target_stop = int(target["start"]), int(target["stop"])
        source_start, source_stop = int(source["start"]), int(source["stop"])
        target_length, source_length = target_stop - target_start, source_stop - source_start
        donor = source_start + np.minimum(
            (np.arange(target_length) * source_length // target_length),
            source_length - 1,
        )
        output[target_start:target_stop] = values[donor]
        output_availability[target_start:target_stop] = availability[donor]
        mapping.append(
            {"target": target["recording"], "donor": source["recording"]}
        )
    return output, output_availability, mapping


def class_only_fusion(skeleton, rgb, boundary, availability, weight):
    """Fuse classes while preserving skeleton boundaries exactly for every row."""

    classes, _ = calibrated_probability_fusion(
        skeleton,
        rgb,
        boundary,
        boundary,
        availability,
        rgb_weight=weight,
    )
    return classes, np.asarray(boundary).copy()


def selection_contexts(source_data, sequences):
    values = []
    for sequence in sequences:
        with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
            values.append(
                window_context_buckets(
                    np.asarray(stream["gt"]), np.asarray(stream["ends"])
                )
            )
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    args = parser.parse_args()

    data, run, out = Path(args.data).resolve(), Path(args.run).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_config, index, arrays = load_cache(data)
    run_config = json.loads((run / "config.json").read_text())
    expected_protocol = protocol_contract(index)
    prediction_contract = run_config.get("prediction_artifact", {})
    source_prediction_path = run / str(prediction_contract.get("path", ""))
    if (
        Path(run_config.get("data", "")).resolve() != data
        or run_config.get("protocol") != expected_protocol
        or run_config.get("final_used_for_training_calibration_or_selection") is not False
        or run_config.get("cache_artifact_sha256") != sha256_file(data / "train.npz")
        or run_config.get("sequence_index_sha256") != sha256_file(data / "sequence_index.json")
        or not source_prediction_path.is_file()
        or prediction_contract.get("sha256") != sha256_file(source_prediction_path)
    ):
        raise ValueError("RGB run provenance does not match the clean cache")
    with np.load(source_prediction_path, allow_pickle=False) as values:
        rgb = np.asarray(values["rgb_class_probabilities"])
        rgb_boundary = np.asarray(values["rgb_boundary_probabilities"])
    if (
        rgb.shape != arrays["skeleton_logits"].shape
        or rgb_boundary.shape != arrays["boundary"].shape
        or not np.isfinite(rgb).all()
        or np.any(rgb < 0)
        or not np.allclose(rgb.sum(1), 1.0, atol=1e-5)
        or not np.isfinite(rgb_boundary).all()
        or np.any((rgb_boundary < 0) | (rgb_boundary > 1))
    ):
        raise ValueError("RGB run predictions do not align with cached experts")

    selection_sequences = protocol_partitions(index)["selection"]["sequences"]
    local_sequences = localize_sequences(selection_sequences)
    skeleton = torch.softmax(
        torch.from_numpy(select_rows(arrays["skeleton_logits"], selection_sequences)), dim=1
    ).numpy()
    skeleton_boundary = torch.sigmoid(
        torch.from_numpy(select_rows(arrays["boundary_logits"], selection_sequences))
    ).numpy()
    rgb = select_rows(rgb, selection_sequences)
    rgb_boundary = select_rows(rgb_boundary, selection_sequences)
    availability = select_rows(arrays["availability"], selection_sequences).astype(bool)
    labels = select_rows(arrays["y"], selection_sequences)
    boundary_targets = select_rows(arrays["boundary"], selection_sequences)
    mismatch_mapping = None

    if args.mode == "skeleton":
        probabilities, boundaries = skeleton.copy(), skeleton_boundary.copy()
    elif args.mode == "rgb":
        probabilities = skeleton.copy()
        probabilities[availability] = rgb[availability]
        boundaries = skeleton_boundary.copy()
    elif args.mode == "forced_missing":
        probabilities, boundaries = class_only_fusion(
            skeleton,
            rgb,
            skeleton_boundary,
            np.zeros_like(availability),
            run_config["fusion_weight"],
        )
        if not np.array_equal(probabilities, skeleton) or not np.array_equal(
            boundaries, skeleton_boundary
        ):
            raise AssertionError("forced-missing output did not reproduce skeleton exactly")
    elif args.mode == "recording_mismatch_fused":
        rgb, availability, mismatch_mapping = recording_mismatch(
            rgb, availability, local_sequences
        )
        probabilities, boundaries = class_only_fusion(
            skeleton,
            rgb,
            skeleton_boundary,
            availability,
            run_config["fusion_weight"],
        )
    else:
        probabilities, boundaries = class_only_fusion(
            skeleton,
            rgb,
            skeleton_boundary,
            availability,
            run_config["fusion_weight"],
        )
    if not np.array_equal(boundaries, skeleton_boundary):
        raise AssertionError("RGB evaluation changed the frozen skeleton boundaries")

    source_data = Path(cache_config["source_data"]).resolve()
    classes = json.loads((data / "classes.json").read_text())
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, classes[:-1])
    class_sequences = [probabilities[row["start"] : row["stop"]] for row in local_sequences]
    boundary_sequences = [boundaries[row["start"] : row["stop"]] for row in local_sequences]
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        local_sequences,
        class_sequences,
        boundary_sequences,
        boundary_targets,
        background_id,
        family_of,
        background_id,
    )
    contexts = selection_contexts(source_data, local_sequences)
    predictions = probabilities.argmax(1)
    endpoint_metrics = {
        "all": endpoint_subset_metrics(
            labels, predictions, np.ones(len(labels), dtype=bool), len(classes)
        ),
        "mixed_window": endpoint_subset_metrics(
            labels,
            predictions,
            np.isin(contexts, ("background_plus_action", "multiple_action")),
            len(classes),
        ),
    }
    decoded = np.concatenate(
        [
            boundary_aware_decode(classes_, boundary_)
            for classes_, boundary_ in zip(class_sequences, boundary_sequences)
        ]
    )
    prediction_path = out / "stream_predictions.npz"
    with (out / ".stream_predictions.npz.tmp").open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            class_probabilities=probabilities.astype(np.float32, copy=False),
            boundary_probabilities=boundaries.astype(np.float32, copy=False),
            decoded_class_ids=decoded.astype(np.int64, copy=False),
            target_class_ids=labels.astype(np.int64, copy=False),
            boundary_targets=boundary_targets.astype(np.float32, copy=False),
            context_bucket_ids=np.asarray(
                [CONTEXT_BUCKETS.index(value) for value in contexts], dtype=np.uint8
            ),
            sequence_starts=np.asarray([row["start"] for row in local_sequences]),
            sequence_stops=np.asarray([row["stop"] for row in local_sequences]),
            source_sequence_starts=np.asarray(
                [row["source_start"] for row in local_sequences]
            ),
            source_sequence_stops=np.asarray(
                [row["source_stop"] for row in local_sequences]
            ),
            sequence_recordings=np.asarray([row["recording"] for row in local_sequences]),
            background_id=np.int64(background_id),
        )
    (out / ".stream_predictions.npz.tmp").replace(prediction_path)
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "protocol_id": PROTOCOL_ID,
        "protocol": expected_protocol,
        "run": str(run),
        "data": str(source_data),
        "fusion_data": str(data),
        "split": "train_subject_selection",
        "variant": run_config["variant"],
        "seed": run_config["seed"],
        "mode": args.mode,
        "model": "phase18_temporal_rgb",
        "window": 45,
        "stride": cache_config["stride"],
        "decoder_sustain": 2,
        "boundary_threshold": 0.5,
        "decoder_refractory_updates": 1,
        "recordings": len(local_sequences),
        "fusion_weight": run_config["fusion_weight"],
        "boundary_source": "frozen_skeleton_tcn",
        "recording_mismatch_mapping": mismatch_mapping,
        "prediction_artifact": {
            "artifact_version": ARTIFACT_VERSION,
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": len(labels),
        },
        "provenance": {
            "sequence_index": {
                "path": str(data / "sequence_index.json"),
                "sha256": sha256_file(data / "sequence_index.json"),
            },
            "cache_artifact_sha256": sha256_file(data / "train.npz"),
            "run_prediction_sha256": prediction_contract["sha256"],
            "source_temporal_checkpoint_sha256": cache_config[
                "source_temporal_checkpoint_sha256"
            ],
        },
        "endpoint_metrics": endpoint_metrics,
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    atomic_write_json(out / "stream_report.json", report)
    print(json.dumps({"endpoint": endpoint_metrics, "stream": metrics}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
