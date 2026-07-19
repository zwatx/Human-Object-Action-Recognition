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
        )
        result = {}
        for parts in sorted(counts):
            if counts[parts] < min_support:
                continue
            cell_mask = selected.copy()
            for values, part in zip(level_arrays, parts):
                cell_mask &= values == part
            result[_key(*parts)] = _cell(progress, remaining, cell_mask)
        return result

    return {
        "artifact_version": ARTIFACT_VERSION,
        "model": "boundary_conditioned_residual_life_table",
        "boundary_bins": int(boundary_bins),
        "min_support": int(min_support),
        "cadence_seconds": float(cadence_seconds),
        "fit_rows": int(selected.sum()),
        "levels": {
            "class_age_boundary": build((decoded, age_bins, boundary_bin)),
            "class_age": build((decoded, age_bins)),
            "age": build((age_bins,)),
            "global": _cell(progress, remaining, selected),
        },
    }


def _validate_table(table: dict[str, Any]) -> None:
    if set(table) != {
        "artifact_version",
        "model",
        "boundary_bins",
        "min_support",
        "cadence_seconds",
        "fit_rows",
        "levels",
    }:
        raise ValueError("residual-life table fields drifted")
    if (
        table["artifact_version"] != ARTIFACT_VERSION
        or table["model"] != "boundary_conditioned_residual_life_table"
        or table["boundary_bins"] < 2
        or table["min_support"] < 1
        or table["cadence_seconds"] <= 0
        or table["fit_rows"] < 1
    ):
        raise ValueError("residual-life table identity or configuration drifted")
    levels = table["levels"]
    if not isinstance(levels, dict) or set(levels) != {
        "class_age_boundary", "class_age", "age", "global"
    }:
        raise ValueError("residual-life table levels drifted")
    required = {
        "count", "progress_median", "remaining_median_seconds",
        "progress_q10", "progress_q90",
    }
    cells = [levels["global"]]
    for level in ("class_age_boundary", "class_age", "age"):
        if not isinstance(levels[level], dict):
            raise ValueError("residual-life table level is not an object")
        cells.extend(levels[level].values())
    for cell in cells:
        if not isinstance(cell, dict) or set(cell) != required:
            raise ValueError("residual-life cell fields drifted")
        values = [cell[name] for name in required if name != "count"]
        if cell["count"] < 1 or not np.isfinite(values).all():
            raise ValueError("residual-life cell values are invalid")
        if not 0 <= cell["progress_q10"] <= cell["progress_q90"] <= 1:
            raise ValueError("residual-life interval bounds are invalid")


def predict_residual_life(
    table: dict[str, Any],
    decoded_class_ids,
    age_seconds,
    boundary_probabilities,
    sequence_starts,
    sequence_stops,
    background_id: int,
    *,
    use_boundary: bool = True,
) -> dict[str, Any]:
    """Predict causally and decode progress monotonically per recording."""

    _validate_table(table)
    decoded, age, boundary = _aligned_inputs(
        decoded_class_ids, age_seconds, boundary_probabilities
    )
    starts = np.asarray(sequence_starts, dtype=np.int64)
    stops = np.asarray(sequence_stops, dtype=np.int64)
    if (
        starts.shape != stops.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != len(decoded)
        or not np.array_equal(starts[1:], stops[:-1])
        or np.any(stops <= starts)
    ):
        raise ValueError("residual-life recording slices are invalid")

    bins = int(table["boundary_bins"])
    age_bins = np.rint(age / float(table["cadence_seconds"])).astype(np.int64)
    boundary_bins = np.minimum((boundary * bins).astype(np.int64), bins - 1)
    levels = table["levels"]
    progress = np.zeros(len(decoded), dtype=np.float32)
    remaining = np.zeros(len(decoded), dtype=np.float32)
    lower = np.zeros(len(decoded), dtype=np.float32)
    upper = np.zeros(len(decoded), dtype=np.float32)
    fallback = Counter()

    for index in range(len(decoded)):
        if decoded[index] == background_id:
            fallback["background_zero"] += 1
            continue
        candidates = []
        if use_boundary:
            candidates.append((
                "class_age_boundary",
                _key(decoded[index], age_bins[index], boundary_bins[index]),
            ))
        candidates.extend((
            ("class_age", _key(decoded[index], age_bins[index])),
            ("age", _key(age_bins[index])),
        ))
        cell = None
        for level, key in candidates:
            cell = levels[level].get(key)
            if cell is not None:
                fallback[level] += 1
                break
        if cell is None:
            cell = levels["global"]
            fallback["global"] += 1
        progress[index] = cell["progress_median"]
        remaining[index] = cell["remaining_median_seconds"]
        lower[index] = cell["progress_q10"]
        upper[index] = cell["progress_q90"]

    raw_progress = progress.copy()
    pre_violations = []
    post_violations = []
    for start, stop in zip(starts, stops):
        start, stop = int(start), int(stop)
        local_decoded = decoded[start:stop]
        pre_violations.append(
            monotonic_violation_rate(progress[start:stop], local_decoded, background_id)
        )
        progress[start:stop] = monotonic_progress(
            progress[start:stop], local_decoded, background_id
        )
        lower[start:stop] = monotonic_progress(
            lower[start:stop], local_decoded, background_id
        )
        upper[start:stop] = monotonic_progress(
            upper[start:stop], local_decoded, background_id
        )
        post_violations.append(
            monotonic_violation_rate(progress[start:stop], local_decoded, background_id)
        )
    lower = np.minimum(lower, progress)
    upper = np.maximum(upper, progress)
    return {
        "progress": progress,
        "raw_progress": raw_progress,
        "remaining_seconds": remaining,
        "progress_lower": lower,
        "progress_upper": upper,
        "fallback_counts": dict(sorted(fallback.items())),
        "recording_pre_violation_rates": pre_violations,
        "recording_post_violation_rates": post_violations,
    }
