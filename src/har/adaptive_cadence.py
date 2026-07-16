"""Causal two-rate update scheduling for Phase 22."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CadenceThresholds:
    boundary_probability: float
    class_uncertainty: float

    def __post_init__(self):
        if not 0.0 <= self.boundary_probability <= 1.0:
            raise ValueError("boundary threshold must be between zero and one")
        if not 0.0 <= self.class_uncertainty <= 1.0:
            raise ValueError("uncertainty threshold must be between zero and one")


def fit_cadence_thresholds(
    class_probabilities,
    boundary_probabilities,
    *,
    quantile=0.95,
):
    """Fit both causal trigger thresholds on a non-selection calibration fold."""

    classes = np.asarray(class_probabilities, dtype=np.float64)
    boundaries = np.asarray(boundary_probabilities, dtype=np.float64)
    if classes.ndim != 2 or boundaries.shape != (len(classes),):
        raise ValueError("calibration class and boundary predictions must align")
    if not len(classes) or not 0.0 < quantile < 1.0:
        raise ValueError("calibration predictions and an interior quantile are required")
    if not np.isfinite(classes).all() or not np.isfinite(boundaries).all():
        raise ValueError("calibration predictions must be finite")
    if np.any(classes < 0.0) or not np.allclose(classes.sum(1), 1.0, atol=1e-6):
        raise ValueError("calibration class rows must be probabilities")
    if np.any((boundaries < 0.0) | (boundaries > 1.0)):
        raise ValueError("calibration boundary predictions must be probabilities")
    uncertainty = 1.0 - classes.max(axis=1)
    return CadenceThresholds(
        boundary_probability=float(np.quantile(boundaries, quantile)),
        class_uncertainty=float(np.quantile(uncertainty, quantile)),
    )


class AdaptiveCadencePolicy:
    """Bounded stride-15/stride-5 scheduler driven only by past outputs."""

    def __init__(
        self,
        thresholds,
        *,
        base_stride=15,
        dense_stride=5,
        burst_frames=30,
        cooldown_frames=120,
        base_updates,
        max_update_ratio=1.5,
    ):
        if base_stride % dense_stride or burst_frames % dense_stride:
            raise ValueError("base stride and burst must align to the dense grid")
        if cooldown_frames < burst_frames or cooldown_frames % base_stride:
            raise ValueError("cooldown must cover the burst and align to the base grid")
        if base_updates < 1 or not 1.0 <= max_update_ratio:
            raise ValueError("base updates and update ratio are invalid")
        self.thresholds = thresholds
        self.base_stride = base_stride
        self.dense_stride = dense_stride
        self.burst_frames = burst_frames
        self.cooldown_frames = cooldown_frames
        self.extra_budget = int(np.floor(base_updates * (max_update_ratio - 1.0)))
        self.extra_updates = 0
        self.burst_until = -1
        self.cooldown_until = -1
        self.previous_class = None
        self.trigger_counts = {"boundary": 0, "uncertainty": 0, "label_change": 0}

    @property
    def extra_updates_per_burst(self):
        return self.burst_frames // self.dense_stride - self.burst_frames // self.base_stride

    def observe(self, end, class_probabilities, boundary_probability):
        probabilities = np.asarray(class_probabilities, dtype=np.float64)
        if probabilities.ndim != 1 or not len(probabilities):
            raise ValueError("one class-probability vector is required")
        if not np.isclose(probabilities.sum(), 1.0, atol=1e-6):
            raise ValueError("class probabilities must sum to one")
        current_class = int(probabilities.argmax())
        reasons = {
            "boundary": boundary_probability >= self.thresholds.boundary_probability,
            "uncertainty": 1.0 - float(probabilities.max())
            >= self.thresholds.class_uncertainty,
            "label_change": self.previous_class is not None
            and current_class != self.previous_class,
        }
        self.previous_class = current_class
        required = self.extra_updates_per_burst
        triggered = (
            any(reasons.values())
            and end >= self.cooldown_until
            and self.extra_updates + required <= self.extra_budget
        )
        if triggered:
            self.burst_until = end + self.burst_frames
            self.cooldown_until = end + self.cooldown_frames
            for reason, active in reasons.items():
                self.trigger_counts[reason] += int(active)
        return triggered

    def next_end(self, end):
        if end < self.burst_until:
            candidate = end + self.dense_stride
        else:
            candidate = end + (self.base_stride - end % self.base_stride)
        if candidate % self.base_stride:
            self.extra_updates += 1
        return candidate
