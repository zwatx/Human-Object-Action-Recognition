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
    with np.load(path, allow_pickle=False) as values:
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"Phase 25 predictions are missing {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != 1:
        raise ValueError("Phase 25 prediction artifact version drifted")
    rows = len(arrays["decoded_class_ids"])
    vector_names = required - {
        "artifact_version",
        "class_probabilities",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    if arrays["class_probabilities"].shape != (rows, 14) or any(
        arrays[name].shape != (rows,) for name in vector_names
    ):
        raise ValueError("Phase 25 prediction array shapes drifted")
    completion_events = arrays["completion_events"]
    if completion_events.dtype.kind not in {"b", "i", "u"} or np.any(
        (completion_events != 0) & (completion_events != 1)
    ):
        raise ValueError("Phase 25 completion events must be boolean")
    arrays["completion_events"] = completion_events.astype(bool, copy=False)
    starts = arrays["sequence_starts"].astype(np.int64, copy=False)
    stops = arrays["sequence_stops"].astype(np.int64, copy=False)
    names = arrays["sequence_recordings"].astype(str, copy=False)
    if (
        starts.shape != stops.shape
        or starts.shape != names.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != rows
        or not np.array_equal(starts[1:], stops[:-1])
        or {name[:3] for name in names} != {"P13", "P14"}
    ):
        raise ValueError("Phase 25 calibration recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def expand_recordings(starts, stops, names, rows):
    recordings = np.full(rows, "", dtype=f"<U{max(len(str(name)) for name in names)}")
    for start, stop, name in zip(starts, stops, names):
        start, stop = int(start), int(stop)
        if not 0 <= start < stop <= rows or np.any(recordings[start:stop] != ""):
            raise ValueError("recording slices overlap or are invalid")
        recordings[start:stop] = str(name)
    if np.any(recordings == ""):
        raise ValueError("recording slices do not cover every update")
    return recordings


def validate_phase25_decision(report: dict, gate: dict, predictions_path: Path) -> None:
    if (
        report.get("artifact_version") != 1
        or report.get("experiment") != "phase25_causal_action_progress"
        or report.get("seed") != 0
        or report.get("split") != "calibration"
        or report.get("selection_or_final_opened") is not False
        or report.get("prediction_artifact", {}).get("sha256")
        != sha256_file(predictions_path)
    ):
        raise ValueError("Phase 25 seed-0 report provenance drifted")
    if (
        gate.get("artifact_version") != 1
        or gate.get("phase") != 25
        or gate.get("stage") != "three_seed_gate"
        or gate.get("decision") != "stop_causal_progress"
        or gate.get("all_gates_passed") is not False
        or gate.get("frozen_temporal_outputs_identical") is not True
    ):
        raise ValueError("Phase 25 failed R6 decision is not frozen")


def state_arrays(
    state: dict,
    source_class,
    source_class_probabilities,
    source_boundary,
    source_completion_events,
    source_progress_mean,
    source_progress_lower,
    source_progress_upper,
    source_remaining,
) -> dict:
    updates = state["updates"]
    values = {
        "artifact_version": np.int64(ARTIFACT_VERSION),
        "state_schema": np.asarray(state["state_schema"]),
        "source_class_ids": np.asarray(source_class),
        "source_class_probabilities": np.asarray(source_class_probabilities),
        "source_boundary_probabilities": np.asarray(source_boundary),
        "source_completion_events": np.asarray(source_completion_events, dtype=bool),
        "source_progress_mean": np.asarray(source_progress_mean),
        "source_progress_lower": np.asarray(source_progress_lower),
        "source_progress_upper": np.asarray(source_progress_upper),
        "source_remaining_seconds": np.asarray(source_remaining),
