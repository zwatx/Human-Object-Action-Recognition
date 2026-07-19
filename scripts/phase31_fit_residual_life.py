#!/usr/bin/env python3
"""Screen and freeze the Phase 31 residual-life table using FIT only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from har.action_progress import (
    apply_isotonic_clock,
    fit_isotonic_clock,
    regression_metrics,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import FIT_SUBJECTS, PROTOCOL_ID
from har.residual_life import fit_residual_life_table, predict_residual_life
from phase25_train_progress import validate_cache


INTERNAL_HOLDOUT_SUBJECTS = frozenset({"P11", "P12"})
BOUNDARY_BIN_GRID = (2, 4, 5, 10)
MIN_SUPPORT_GRID = (5, 10, 20, 40, 80)
FROZEN_BOUNDARY_BINS = 2
FROZEN_MIN_SUPPORT = 10
MIN_PROGRESS_RELATIVE_IMPROVEMENT = 0.05
MIN_REMAINING_IMPROVEMENT_SECONDS = 0.05


def load_fit_arrays(data: Path) -> dict[str, np.ndarray | int]:
    """Load the required FIT arrays without opening calibration."""

    required = {
        "artifact_version",
        "class_probabilities",
        "boundary_probabilities",
        "decoded_class_ids",
        "decoded_age_seconds",
        "target_progress",
        "target_remaining_seconds",
        "active_mask",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    with np.load(Path(data) / "fit.npz", allow_pickle=False) as values:
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"Phase 31 FIT cache is missing arrays: {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != 1:
        raise ValueError("Phase 31 FIT artifact version drifted")
    rows = len(arrays["decoded_class_ids"])
    expected = {
        "class_probabilities": (rows, 14),
        "boundary_probabilities": (rows,),
        "decoded_class_ids": (rows,),
        "decoded_age_seconds": (rows,),
        "target_progress": (rows,),
        "target_remaining_seconds": (rows,),
        "active_mask": (rows,),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Phase 31 FIT {name} shape drifted")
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
        raise ValueError("Phase 31 FIT predictions or targets are invalid")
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
        or {recording[:3] for recording in recordings} != set(FIT_SUBJECTS)
    ):
        raise ValueError("Phase 31 FIT recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


