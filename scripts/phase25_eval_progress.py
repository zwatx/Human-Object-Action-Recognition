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
