"""Causal action-progress targets, controls, heads, and metrics."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression

from .causal_seg import _validate_timeline_grid, boundary_event_counts


ARTIFACT_VERSION = 1
PROGRESS_INPUT_DIM = 143
PROGRESS_HIDDEN_DIM = 64
PHASE_THRESHOLDS = (0.25, 0.75)


def progress_targets(gt, ends, fps=30.0):
    """Return causal-update progress, remaining time, and completion targets.

    Progress is defined only when an update timestamp lies inside an action run.
    Completion is an event when an action exits to background or another action
    within the causal interval ending at the current update.
    """

    gt, ends = _validate_timeline_grid(gt, ends)
    if fps <= 0:
        raise ValueError("fps must be positive")
    progress = np.full(len(ends), np.nan, dtype=np.float32)
    remaining = np.full(len(ends), np.nan, dtype=np.float32)
    active = gt[ends] >= 0
    if len(gt):
        starts = np.r_[0, np.flatnonzero(gt[1:] != gt[:-1]) + 1]
        stops = np.r_[starts[1:] - 1, len(gt) - 1]
        run_indices = np.searchsorted(stops, ends, side="left")
        for index in np.flatnonzero(active):
            start = int(starts[run_indices[index]])
            stop = int(stops[run_indices[index]])
            duration = max(stop - start, 1)
            progress[index] = (int(ends[index]) - start) / duration
            remaining[index] = (stop - int(ends[index])) / fps

    completion = np.zeros(len(ends), dtype=np.float32)
    previous = 0
    for index, end in enumerate(ends):
        interval = gt[previous : int(end) + 1]
        if len(interval) > 1:
            before, after = interval[:-1], interval[1:]
            completion[index] = float(
                np.any((before >= 0) & (after != before))
            )
        previous = int(end)
    return {
        "progress": progress,
        "remaining_seconds": remaining,
        "active_mask": active.astype(bool, copy=False),
        "completion": completion,
        "target_class_ids": gt[ends].astype(np.int64, copy=False),
    }


def causal_action_age(decoded_class_ids, background_id, update_seconds=0.5):
    """Elapsed seconds in the current decoded action run."""

    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    if decoded.ndim != 1 or update_seconds <= 0:
        raise ValueError("decoded ids must be one-dimensional and cadence positive")
    age = np.zeros(len(decoded), dtype=np.float32)
    for index in range(1, len(decoded)):
        if decoded[index] != background_id and decoded[index] == decoded[index - 1]:
            age[index] = age[index - 1] + update_seconds
    return age


def action_run_durations(gt, fps, num_classes):
    """Collect ground-truth action-run durations without using background."""

    gt = np.asarray(gt, dtype=np.int64)
    if gt.ndim != 1 or fps <= 0 or num_classes <= 0:
        raise ValueError("invalid duration inputs")
    values = {class_id: [] for class_id in range(num_classes)}
    if not len(gt):
        return values
    start = 0
    for stop in range(1, len(gt) + 1):
        if stop == len(gt) or gt[stop] != gt[start]:
            label = int(gt[start])
            if 0 <= label < num_classes:
                values[label].append((stop - start) / fps)
            start = stop
    return values


def duration_priors(duration_values: Mapping[int, list[float]], num_classes):
    """Fit class medians with a global fallback from fit-subject runs only."""

    all_values = [value for values in duration_values.values() for value in values]
    if not all_values:
        raise ValueError("duration priors require action runs")
    global_median = float(np.median(all_values))
    class_medians = np.full(num_classes, global_median, dtype=np.float32)
    for class_id in range(num_classes):
        values = duration_values.get(class_id, [])
        if values:
            class_medians[class_id] = float(np.median(values))
    return class_medians, global_median


def duration_clock(decoded_class_ids, age_seconds, class_medians, global_median, background_id):
    """Predicted-class duration prior used as a causal control."""

    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    age = np.asarray(age_seconds, dtype=np.float32)
    medians = np.asarray(class_medians, dtype=np.float32)
    if decoded.shape != age.shape or decoded.ndim != 1:
        raise ValueError("decoded ids and ages must align")
    if medians.ndim != 1 or np.any(medians <= 0) or global_median <= 0:
        raise ValueError("duration medians must be positive")
    durations = np.full(len(decoded), float(global_median), dtype=np.float32)
    supported = (decoded >= 0) & (decoded < len(medians))
    durations[supported] = medians[decoded[supported]]
    progress = np.clip(age / durations, 0.0, 1.0)
    remaining = np.maximum(durations - age, 0.0)
    inactive = decoded == background_id
    progress[inactive] = 0.0
    remaining[inactive] = 0.0
    return progress.astype(np.float32), remaining.astype(np.float32)


def fit_isotonic_clock(age_seconds, target_progress, target_remaining, active_mask):
    """Fit monotone elapsed-age controls on fit-subject targets only."""

    age = np.asarray(age_seconds, dtype=np.float64)
    progress = np.asarray(target_progress, dtype=np.float64)
    remaining = np.asarray(target_remaining, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    mask &= np.isfinite(progress) & np.isfinite(remaining)
    if mask.sum() < 2:
        raise ValueError("isotonic clock requires at least two active targets")
    progress_model = IsotonicRegression(increasing=True, out_of_bounds="clip")
    remaining_model = IsotonicRegression(increasing=False, out_of_bounds="clip")
    progress_model.fit(age[mask], progress[mask])
    remaining_model.fit(age[mask], remaining[mask])
    return {
        "progress_x": progress_model.X_thresholds_.astype(float).tolist(),
        "progress_y": progress_model.y_thresholds_.astype(float).tolist(),
        "remaining_x": remaining_model.X_thresholds_.astype(float).tolist(),
        "remaining_y": remaining_model.y_thresholds_.astype(float).tolist(),
    }


def apply_isotonic_clock(age_seconds, clock):
    """Apply a serialized fit-only isotonic clock with clipped interpolation."""

    age = np.asarray(age_seconds, dtype=np.float64)
    required = {"progress_x", "progress_y", "remaining_x", "remaining_y"}
    if set(clock) != required:
        raise ValueError("isotonic clock fields drifted")
    progress = np.interp(
        age, clock["progress_x"], clock["progress_y"],
        left=clock["progress_y"][0], right=clock["progress_y"][-1],
    )
    remaining = np.interp(
        age, clock["remaining_x"], clock["remaining_y"],
        left=clock["remaining_y"][0], right=clock["remaining_y"][-1],
    )
    return progress.astype(np.float32), remaining.astype(np.float32)


def build_progress_features(hidden, class_probabilities, age_seconds):
    """Concatenate frozen temporal state, probabilities, and log causal age."""

    hidden = np.asarray(hidden, dtype=np.float32)
    probabilities = np.asarray(class_probabilities, dtype=np.float32)
    age = np.asarray(age_seconds, dtype=np.float32)
    if hidden.ndim != 2 or hidden.shape[1] != 128:
        raise ValueError("hidden features must have shape (N,128)")
    if probabilities.shape != (len(hidden), 14) or age.shape != (len(hidden),):
        raise ValueError("progress feature inputs are not aligned")
    if not np.isfinite(hidden).all() or not np.isfinite(probabilities).all():
        raise ValueError("progress feature inputs contain non-finite values")
    features = np.concatenate(
        [hidden, probabilities, np.log1p(age)[:, None]], axis=1
    )
    if features.shape[1] != PROGRESS_INPUT_DIM:
        raise ValueError("progress feature width drifted")
    return features.astype(np.float32, copy=False)


class CausalProgressHead(nn.Module):
    """Small head over a frozen causal temporal representation."""

    def __init__(self, input_dim=PROGRESS_INPUT_DIM, hidden_dim=PROGRESS_HIDDEN_DIM):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
