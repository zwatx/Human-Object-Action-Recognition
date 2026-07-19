"""Fit-only boundary-conditioned residual-life lookup tables."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from .action_progress import monotonic_progress, monotonic_violation_rate


ARTIFACT_VERSION = 1
CADENCE_SECONDS = 0.5


def _aligned_inputs(
    decoded_class_ids,
    age_seconds,
    boundary_probabilities,
    target_progress=None,
    target_remaining=None,
) -> tuple[np.ndarray, ...]:
    decoded = np.asarray(decoded_class_ids, dtype=np.int64)
    age = np.asarray(age_seconds, dtype=np.float32)
    boundary = np.asarray(boundary_probabilities, dtype=np.float32)
    if decoded.ndim != 1 or age.shape != decoded.shape or boundary.shape != decoded.shape:
        raise ValueError("residual-life inputs must be aligned one-dimensional arrays")
    if (
        not np.isfinite(age).all()
        or np.any(age < 0)
        or not np.isfinite(boundary).all()
        or np.any((boundary < 0) | (boundary > 1))
    ):
        raise ValueError("residual-life ages or boundary probabilities are invalid")
    values: list[np.ndarray] = [decoded, age, boundary]
    if target_progress is not None or target_remaining is not None:
        progress = np.asarray(target_progress, dtype=np.float32)
        remaining = np.asarray(target_remaining, dtype=np.float32)
        if progress.shape != decoded.shape or remaining.shape != decoded.shape:
            raise ValueError("residual-life targets must align with inputs")
        values.extend((progress, remaining))
    return tuple(values)


def _cell(values: np.ndarray, remaining: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    return {
        "count": int(mask.sum()),
        "progress_median": float(np.median(values[mask])),
        "remaining_median_seconds": float(np.median(remaining[mask])),
        "progress_q10": float(np.quantile(values[mask], 0.1)),
        "progress_q90": float(np.quantile(values[mask], 0.9)),
    }


def _key(*parts: int) -> str:
    return "|".join(str(int(part)) for part in parts)


def fit_residual_life_table(
    decoded_class_ids,
    age_seconds,
    boundary_probabilities,
    target_progress,
    target_remaining,
    active_mask,
    fit_mask,
    *,
    boundary_bins: int,
    min_support: int,
    cadence_seconds: float = CADENCE_SECONDS,
) -> dict[str, Any]:
    """Fit a deterministic table without reading outside the supplied row mask."""

    decoded, age, boundary, progress, remaining = _aligned_inputs(
        decoded_class_ids,
        age_seconds,
        boundary_probabilities,
        target_progress,
        target_remaining,
    )
    active = np.asarray(active_mask, dtype=bool)
    selected = np.asarray(fit_mask, dtype=bool)
    if active.shape != decoded.shape or selected.shape != decoded.shape:
        raise ValueError("residual-life masks must align with inputs")
    if boundary_bins < 2 or min_support < 1 or cadence_seconds <= 0:
        raise ValueError("residual-life table configuration is invalid")
    selected &= active & np.isfinite(progress) & np.isfinite(remaining)
    if not selected.any():
        raise ValueError("residual-life table requires active fit targets")

    age_bins = np.rint(age / cadence_seconds).astype(np.int64)
    boundary_bin = np.minimum(
        (boundary * boundary_bins).astype(np.int64), boundary_bins - 1
    )

    def build(level_arrays: tuple[np.ndarray, ...]) -> dict[str, dict[str, Any]]:
        counts = Counter(
            tuple(int(values[index]) for values in level_arrays)
            for index in np.flatnonzero(selected)
