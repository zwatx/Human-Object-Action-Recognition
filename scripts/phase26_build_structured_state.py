#!/usr/bin/env python3
"""Build the diagnostic Phase 26 unified structured-state artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from har.evidence import sha256_file
from har.structured_contract import load_contract
from har.structured_state import build_structured_state, structured_state_metrics


ARTIFACT_VERSION = 1
PHASE = 26
DEFAULT_PREDICTIONS = "outputs/phase25/registered_cpu_eval_s0/progress_predictions.npz"
DEFAULT_REPORT = "outputs/phase25/registered_cpu_eval_s0/progress_report.json"
DEFAULT_GATE = "outputs/phase25/three_seed_gate.json"
DEFAULT_CONTRACT = "docs/inhard_structured_contract_v1.json"
DEFAULT_OUTPUT = "outputs/phase26/structured_state_s0.npz"
DEFAULT_MANIFEST = "docs/phase26_results_manifest.json"
NPZ_KEYS = frozenset(
    {
        "artifact_version",
        "state_schema",
        "schema_version",
        "recording",
        "timestamp_seconds",
        "source_class_ids",
        "source_class_probabilities",
        "source_boundary_probabilities",
        "source_completion_events",
        "source_progress_mean",
        "source_progress_lower",
        "source_progress_upper",
        "source_remaining_seconds",
        "actor_role",
        "verb_family",
        "object_class",
        "progress_mean",
        "progress_lower",
        "progress_upper",
        "remaining_time_seconds",
        "action_phase",
        "event",
        "confidence",
        "boundary_probability",
        "completion_probability",
        "abstain_reason",
    }
)


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def artifact_record(root: Path, path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_phase25_predictions(path: Path) -> dict[str, np.ndarray | int]:
    required = {
        "artifact_version",
        "progress",
        "remaining_seconds",
        "progress_lower",
        "progress_upper",
        "completion_probabilities",
        "completion_events",
        "class_probabilities",
        "boundary_probabilities",
        "decoded_class_ids",
        "target_progress",
        "target_remaining_seconds",
        "active_mask",
        "completion_targets",
        "target_class_ids",
        "update_frames",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
