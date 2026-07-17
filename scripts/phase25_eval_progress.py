#!/usr/bin/env python3
"""Evaluate a Phase 25 progress head on P13/P14 calibration subjects only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from har.action_progress import (
    ARTIFACT_VERSION,
    CausalProgressHead,
    apply_isotonic_clock,
    completion_event_metrics,
    decode_completion_events,
    duration_clock,
    interval_metrics,
    monotonic_progress,
    regression_metrics,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import CALIBRATION_SUBJECTS
from har.train import get_device
from phase25_train_progress import validate_cache


BATCH_SIZE = 512
INTERVAL_COVERAGE = 0.80
COMPLETION_THRESHOLD = 0.5
COMPLETION_TOLERANCE_UPDATES = 1
COMPLETION_RISE_LOOKBACK_UPDATES = 1
COMPLETION_REFRACTORY_UPDATES = 1
COMPLETION_DECODER_CONFIG = {
    "name": "active_exit_rising_edge_v1",
    "threshold": COMPLETION_THRESHOLD,
    "rise_lookback_updates": COMPLETION_RISE_LOOKBACK_UPDATES,
    "refractory_updates": COMPLETION_REFRACTORY_UPDATES,
    "reset_scope": "recording",
}


def load_calibration_arrays(data: Path) -> dict[str, np.ndarray | int]:
    with np.load(Path(data) / "calibration.npz", allow_pickle=False) as values:
        required = {
            "artifact_version",
            "features",
            "class_probabilities",
            "boundary_probabilities",
            "decoded_class_ids",
            "decoded_age_seconds",
            "target_progress",
            "target_remaining_seconds",
            "active_mask",
            "completion_targets",
            "target_class_ids",
            "boundary_targets",
            "update_frames",
            "sequence_starts",
            "sequence_stops",
            "sequence_recordings",
            "background_id",
        }
        missing = required - set(values.files)
        if missing:
            raise ValueError(
                f"calibration progress cache is missing arrays: {sorted(missing)}"
            )
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != ARTIFACT_VERSION:
        raise ValueError("calibration progress artifact version drifted")
    features = arrays["features"]
    rows = len(features)
    if features.shape != (rows, 143) or not np.isfinite(features).all():
        raise ValueError("calibration progress features are invalid")
    expected_shapes = {
        "class_probabilities": (rows, 14),
        **{
            name: (rows,)
            for name in (
                "boundary_probabilities",
                "decoded_class_ids",
                "decoded_age_seconds",
                "target_progress",
                "target_remaining_seconds",
                "active_mask",
                "completion_targets",
                "target_class_ids",
                "boundary_targets",
                "update_frames",
            )
        },
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"calibration {name} shape drifted")
    probabilities = arrays["class_probabilities"]
    boundaries = arrays["boundary_probabilities"]
    active = arrays["active_mask"].astype(bool)
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(1), 1.0, atol=1e-5)
        or not np.isfinite(boundaries).all()
        or np.any((boundaries < 0) | (boundaries > 1))
        or not np.isfinite(arrays["decoded_age_seconds"]).all()
        or np.any(arrays["decoded_age_seconds"] < 0)
        or not active.any()
        or not np.isfinite(arrays["target_progress"][active]).all()
        or not np.isfinite(arrays["target_remaining_seconds"][active]).all()
    ):
        raise ValueError("calibration predictions or targets are invalid")
    starts = arrays["sequence_starts"].astype(np.int64)
    stops = arrays["sequence_stops"].astype(np.int64)
    recordings = arrays["sequence_recordings"].astype(str)
    if (
        starts.shape != stops.shape
        or starts.shape != recordings.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != rows
        or not np.array_equal(starts[1:], stops[:-1])
        or {recording[:3] for recording in recordings}
        != set(CALIBRATION_SUBJECTS)
    ):
        raise ValueError("calibration recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def validate_run(data: Path, run: Path, cache_config: dict) -> dict:
    config = json.loads((Path(run) / "config.json").read_text())
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != "phase25_causal_action_progress"
        or Path(config.get("data", "")).resolve() != Path(data).resolve()
        or config.get("checkpoint_role") != "fit_internal_holdout"
        or config.get("calibration_used_for_training_or_checkpointing") is not False
        or config.get("selection_or_final_opened") is not False
        or config.get("protocol") != cache_config.get("protocol")
        or config.get("cache_config_sha256") != sha256_file(Path(data) / "config.json")
        or config.get("cache_sequence_index_sha256")
        != sha256_file(Path(data) / "sequence_index.json")
        or config.get("fit_artifact_sha256") != sha256_file(Path(data) / "fit.npz")
        or not (Path(run) / "best.pt").is_file()
    ):
        raise ValueError("Phase 25 progress run provenance drifted")
    return config


def infer(model, features, device, batch_size):
    outputs = [[] for _ in range(5)]
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(
                features[start : start + batch_size].astype(np.float32, copy=False)
            ).to(device)
            for destination, value in zip(outputs, model(batch)):
                destination.append(value.cpu().numpy())
    if not outputs[0]:
        raise ValueError("calibration cache has no progress rows")
    return tuple(np.concatenate(parts) for parts in outputs)


def subject_masks(arrays: dict) -> dict[str, np.ndarray]:
    masks = {
        subject: np.zeros(len(arrays["features"]), dtype=bool)
        for subject in sorted(CALIBRATION_SUBJECTS)
    }
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        masks[str(recording)[:3]][int(start) : int(stop)] = True
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("calibration subject has no rows")
    return masks


def monotonic_by_recording(values, arrays):
    output = np.asarray(values, dtype=np.float32).copy()
    decoded = arrays["decoded_class_ids"].astype(np.int64)
    background_id = int(arrays["background_id"])
    for start, stop in zip(arrays["sequence_starts"], arrays["sequence_stops"]):
        start, stop = int(start), int(stop)
        output[start:stop] = monotonic_progress(
            output[start:stop], decoded[start:stop], background_id
        )
    return output


def recording_violation_rate(values, arrays, subject):
    violations = comparable = 0
    decoded = arrays["decoded_class_ids"].astype(np.int64)
