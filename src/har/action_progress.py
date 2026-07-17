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
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 5),
        )

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(
                f"progress features must have shape (N,{self.input_dim})"
            )
        raw = self.network(features)
        mean = torch.sigmoid(raw[:, 0])
        remaining = F.softplus(raw[:, 1])
        first = torch.sigmoid(raw[:, 2])
        second = torch.sigmoid(raw[:, 3])
        lower = torch.minimum(torch.minimum(first, second), mean)
        upper = torch.maximum(torch.maximum(first, second), mean)
        return mean, remaining, lower, upper, raw[:, 4]


def _pinball(prediction, target, quantile):
    error = target - prediction
    return torch.maximum(quantile * error, (quantile - 1.0) * error)


def progress_head_loss(
    outputs,
    target_progress,
    target_remaining,
    active_mask,
    completion_targets,
    completion_pos_weight,
):
    """Registered multi-task loss with masked progress and global completion."""

    mean, remaining, lower, upper, completion_logits = outputs
    active = active_mask.bool()
    if not active.any():
        raise ValueError("progress loss requires active action targets")
    if not (
        mean.shape == remaining.shape == lower.shape == upper.shape
        == completion_logits.shape == target_progress.shape == target_remaining.shape
        == active_mask.shape == completion_targets.shape
    ):
        raise ValueError("progress loss arrays must align")
    progress_loss = F.smooth_l1_loss(mean[active], target_progress[active])
    remaining_loss = F.smooth_l1_loss(
        torch.log1p(remaining[active]), torch.log1p(target_remaining[active])
    )
    interval_loss = (
        _pinball(lower[active], target_progress[active], 0.1).mean()
        + _pinball(upper[active], target_progress[active], 0.9).mean()
    )
    pos_weight = torch.as_tensor(
        completion_pos_weight,
        dtype=completion_logits.dtype,
        device=completion_logits.device,
    )
    completion_loss = F.binary_cross_entropy_with_logits(
        completion_logits,
        completion_targets.to(completion_logits.dtype),
        pos_weight=pos_weight,
    )
    total = (
        progress_loss
        + 0.25 * remaining_loss
        + 0.25 * interval_loss
        + 0.25 * completion_loss
    )
    return {
        "loss": total,
        "progress_loss": progress_loss,
        "remaining_loss": remaining_loss,
        "interval_loss": interval_loss,
        "completion_loss": completion_loss,
    }


def monotonic_progress(values, decoded_class_ids, background_id):
    """Apply causal cumulative maximum within each decoded action run."""

    values = np.asarray(values, dtype=np.float32)
    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    if values.shape != decoded.shape or values.ndim != 1:
        raise ValueError("progress and decoded ids must align")
    output = np.clip(values, 0.0, 1.0).copy()
    start = 0
    for stop in range(1, len(output) + 1):
        if stop == len(output) or decoded[stop] != decoded[start]:
            if decoded[start] != background_id:
                output[start:stop] = np.maximum.accumulate(output[start:stop])
            start = stop
    return output


def monotonic_violation_rate(values, decoded_class_ids, background_id):
    values = np.asarray(values, dtype=np.float32)
    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    if values.shape != decoded.shape or values.ndim != 1:
        raise ValueError("progress and decoded ids must align")
    comparable = (
        (decoded[1:] == decoded[:-1])
        & (decoded[1:] != background_id)
    )
    return float((np.diff(values)[comparable] < -1e-7).mean()) if comparable.any() else 0.0


def phase_ids(progress):
    values = np.asarray(progress, dtype=np.float32)
    return np.where(values < PHASE_THRESHOLDS[0], 0, np.where(values < PHASE_THRESHOLDS[1], 1, 2))


def interval_metrics(target, lower, upper, mask):
    target = np.asarray(target, dtype=np.float32)
    lower = np.asarray(lower, dtype=np.float32)
    upper = np.asarray(upper, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not (target.shape == lower.shape == upper.shape == mask.shape):
        raise ValueError("interval metric arrays must align")
    mask &= np.isfinite(target)
    if not mask.any():
        return {"coverage": 0.0, "mean_width": 0.0, "eligible": 0}
    return {
        "coverage": float(((target[mask] >= lower[mask]) & (target[mask] <= upper[mask])).mean()),
        "mean_width": float((upper[mask] - lower[mask]).mean()),
        "eligible": int(mask.sum()),
    }


def regression_metrics(target_progress, target_remaining, predicted_progress, predicted_remaining, mask):
    progress = np.asarray(target_progress, dtype=np.float32)
    remaining = np.asarray(target_remaining, dtype=np.float32)
    predicted_progress = np.asarray(predicted_progress, dtype=np.float32)
    predicted_remaining = np.asarray(predicted_remaining, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not (
        progress.shape == remaining.shape == predicted_progress.shape
        == predicted_remaining.shape == mask.shape
    ):
        raise ValueError("regression metric arrays must align")
    mask &= np.isfinite(progress) & np.isfinite(remaining)
    if not mask.any():
        return {"progress_mae": 0.0, "remaining_mae_seconds": 0.0, "eligible": 0}
    return {
        "progress_mae": float(np.abs(progress[mask] - predicted_progress[mask]).mean()),
        "remaining_mae_seconds": float(np.abs(remaining[mask] - predicted_remaining[mask]).mean()),
        "eligible": int(mask.sum()),
    }


def completion_event_metrics(targets, probabilities, threshold=0.5, tolerance=1):
    tp, fp, fn = boundary_event_counts(targets, probabilities, threshold, tolerance)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def decode_completion_events(
    probabilities,
    decoded_class_ids,
    background_id,
    threshold=0.5,
    rise_lookback_updates=1,
    refractory_updates=1,
):
    """Decode one-shot completions from a single recording's causal stream.

    A completion can fire only when the decoded state exits an active action.
    The completion score must cross its threshold at the exit update or within
    the registered causal lookback, and a refractory period suppresses repeated
    events. Callers reset state by invoking this function once per recording.
    """

    probabilities = np.asarray(probabilities, dtype=np.float32)
    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    if probabilities.ndim != 1 or decoded.shape != probabilities.shape:
        raise ValueError("completion probabilities and decoded ids must align")
    if (
        not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not 0 <= threshold <= 1
        or rise_lookback_updates < 0
        or refractory_updates < 0
    ):
        raise ValueError("completion decoder configuration or probabilities are invalid")
    events = np.zeros(len(probabilities), dtype=bool)
    if len(probabilities) < 2:
        return events
    rises = np.zeros(len(probabilities), dtype=bool)
    # The state before a recording begins is below threshold, so an initially
    # high score is a causal rise that may support an exit at the next update.
    rises[0] = probabilities[0] >= threshold
    rises[1:] = (
        (probabilities[1:] >= threshold)
        & (probabilities[:-1] < threshold)
    )
    refractory = 0
    for index in range(1, len(probabilities)):
        refractory_active = refractory > 0
        exited_active = (
            decoded[index - 1] != background_id
            and decoded[index] != decoded[index - 1]
        )
        rise_start = max(0, index - rise_lookback_updates)
        recent_rise = bool(rises[rise_start : index + 1].any())
        if exited_active and recent_rise and not refractory_active:
            events[index] = True
            refractory = refractory_updates
        elif refractory_active:
            refractory -= 1
    return events
