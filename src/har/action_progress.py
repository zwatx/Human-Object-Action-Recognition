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

