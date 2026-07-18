"""Versioned structured-state readout over frozen causal predictions."""

from __future__ import annotations

import numpy as np

from .action_progress import (
    completion_event_metrics,
    decode_completion_events,
    interval_metrics,
    phase_ids,
    regression_metrics,
)
from .structured_contract import validate_contract
from .structured_reporting import structured_component_metrics


ARTIFACT_VERSION = 1
STATE_SCHEMA = "har_structured_state_v1"
PHASE_NAMES = np.asarray(["starting", "ongoing", "finishing"], dtype=object)
UPDATE_KEYS = frozenset(
    {
        "schema_version",
        "recording",
        "timestamp_seconds",
        "source_class_id",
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


def _aligned_vectors(**values):
    arrays = {name: np.asarray(value) for name, value in values.items()}
    if any(array.ndim != 1 for array in arrays.values()):
        raise ValueError("structured-state inputs must be one-dimensional")
    if len({len(array) for array in arrays.values()}) > 1:
        raise ValueError("structured-state inputs must align")
    return arrays


def _validate_timestamps(recordings, timestamps):
    if not np.isfinite(timestamps).all() or np.any(timestamps < 0):
        raise ValueError("timestamps must be finite and nonnegative")
    last = {}
    for recording, timestamp in zip(recordings, timestamps):
        key = str(recording)
        if not key:
            raise ValueError("recording ids must be non-empty")
        if key in last and float(timestamp) <= last[key]:
            raise ValueError(f"timestamps are not strictly increasing for {key}")
        last[key] = float(timestamp)


def _event_name(previous_class, class_id, boundary, completion, background_id):
    if completion:
        return "completion"
    if not boundary:
        return "none"
    if class_id == background_id:
        return "offset"
    if previous_class is None or previous_class == background_id:
        return "onset"
    if previous_class != class_id:
        return "transition"
    return "boundary"


def build_structured_state(
    contract: dict,
    *,
    recordings,
    timestamps_seconds,
    class_ids,
    class_confidence,
    boundary_probabilities,
    progress_mean,
    progress_lower,
    progress_upper,
    remaining_seconds,
    completion_probabilities,
    completion_events=None,
    background_id=13,
    class_abstain_threshold=0.0,
    boundary_threshold=0.5,
    completion_threshold=0.5,
    completion_rise_lookback_updates=1,
    completion_refractory_updates=1,
) -> dict:
