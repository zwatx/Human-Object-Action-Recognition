#!/usr/bin/env python3
"""Train a small causal progress head using FIT subjects only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from har.action_progress import (
    ARTIFACT_VERSION,
    CausalProgressHead,
    PROGRESS_HIDDEN_DIM,
    PROGRESS_INPUT_DIM,
    progress_head_loss,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)
from har.train import get_device


INTERNAL_HOLDOUT_SUBJECTS = frozenset({"P11", "P12"})
INTERNAL_TRAIN_SUBJECTS = FIT_SUBJECTS - INTERNAL_HOLDOUT_SUBJECTS
FORBIDDEN_CACHE_FILES = ("selection.npz", "final.npz", "val.npz")
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
EPOCHS = 60


def validate_cache(data: Path) -> tuple[dict, dict]:
    """Require the exact FIT/calibration-only cache contract."""

    data = Path(data)
    config = json.loads((data / "config.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    protocol = config.get("protocol", {})
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != "phase25_causal_action_progress"
        or set(config.get("cached_roles", [])) != {"fit", "calibration"}
        or set(config.get("excluded_roles", [])) != {"selection", "final"}
        or protocol.get("protocol_id") != PROTOCOL_ID
        or set(protocol.get("fit_subjects", [])) != set(FIT_SUBJECTS)
        or set(protocol.get("calibration_subjects", []))
        != set(CALIBRATION_SUBJECTS)
        or set(protocol.get("selection_subjects", []))
        != set(SELECTION_SUBJECTS)
        or set(protocol.get("final_subjects", [])) != set(FINAL_SUBJECTS)
        or protocol.get("final_used_for_training_or_checkpointing") is not False
    ):
        raise ValueError("Phase 25 cache protocol drifted")
    if set(index.get("roles", {})) != {"fit", "calibration"}:
        raise ValueError("Phase 25 cache must contain only fit and calibration roles")
    if any((data / name).exists() for name in FORBIDDEN_CACHE_FILES):
        raise ValueError("Phase 25 cache contains selection or final arrays")
    for role in ("fit", "calibration"):
        if not (data / f"{role}.npz").is_file():
            raise ValueError(f"Phase 25 cache is missing {role}.npz")
        subjects = {row.get("subject") for row in index["roles"][role]}
        expected = FIT_SUBJECTS if role == "fit" else CALIBRATION_SUBJECTS
        if subjects != set(expected):
            raise ValueError(f"Phase 25 {role} subjects drifted")
    return config, index


def load_fit_arrays(data: Path) -> dict[str, np.ndarray | int]:
    """Load only the FIT artifact; calibration is intentionally not opened."""

    with np.load(Path(data) / "fit.npz", allow_pickle=False) as values:
        required = {
            "artifact_version",
            "features",
            "target_progress",
            "target_remaining_seconds",
            "active_mask",
            "completion_targets",
            "sequence_starts",
            "sequence_stops",
            "sequence_recordings",
            "background_id",
        }
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"FIT progress cache is missing arrays: {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != ARTIFACT_VERSION:
        raise ValueError("FIT progress artifact version drifted")
    features = arrays["features"]
