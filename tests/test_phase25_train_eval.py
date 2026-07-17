import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import phase25_eval_progress
import phase25_train_progress
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)


def _protocol():
    return {
        "protocol_id": PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "checkpoint_role": "selection",
        "final_used_for_training_or_checkpointing": False,
    }


def _role_arrays(sequences, rows, seed=0):
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(rows, 143)).astype(np.float32)
    class_probabilities = np.full((rows, 14), 1 / 14, dtype=np.float32)
    boundary_probabilities = np.tile(
        np.asarray([0.1, 0.9, 0.1, 0.1], dtype=np.float32), rows // 4
    )
    target_progress = np.tile(
        np.asarray([0.0, 0.4, 0.8, 1.0], dtype=np.float32), rows // 4
    )
    target_remaining = np.tile(
        np.asarray([1.5, 1.0, 0.5, 0.0], dtype=np.float32), rows // 4
    )
    completion = np.tile(
        np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32), rows // 4
    )
    starts = np.asarray([row["start"] for row in sequences], dtype=np.int64)
    stops = np.asarray([row["stop"] for row in sequences], dtype=np.int64)
    recordings = np.asarray([row["recording"] for row in sequences], dtype="U")
    return {
        "artifact_version": np.int64(1),
        "features": features,
        "class_probabilities": class_probabilities,
        "boundary_probabilities": boundary_probabilities,
        "decoded_class_ids": np.zeros(rows, dtype=np.int64),
        "decoded_age_seconds": np.tile(
            np.asarray([0.0, 0.5, 1.0, 1.5], dtype=np.float32), rows // 4
        ),
        "target_progress": target_progress,
        "target_remaining_seconds": target_remaining,
        "active_mask": np.ones(rows, dtype=bool),
        "completion_targets": completion,
        "target_class_ids": np.zeros(rows, dtype=np.int64),
        "boundary_targets": completion.copy(),
        "update_frames": np.arange(rows, dtype=np.int64) * 15,
        "sequence_starts": starts,
        "sequence_stops": stops,
        "sequence_recordings": recordings,
        "background_id": np.int64(13),
    }


def make_cache(root: Path):
    root.mkdir()
    fit_sequences = []
    cursor = 0
    for subject in sorted(FIT_SUBJECTS):
        fit_sequences.append(
            {
                "recording": f"{subject}_R01",
                "subject": subject,
                "role": "fit",
                "start": cursor,
                "stop": cursor + 4,
            }
        )
        cursor += 4
    calibration_sequences = []
    cursor = 0
    for subject in sorted(CALIBRATION_SUBJECTS):
        calibration_sequences.append(
            {
                "recording": f"{subject}_R01",
                "subject": subject,
                "role": "calibration",
                "start": cursor,
                "stop": cursor + 8,
            }
        )
        cursor += 8
