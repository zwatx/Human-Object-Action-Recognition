"""Causal temporal RGB features and calibrated late fusion helpers."""

from __future__ import annotations

import numpy as np


def _recording_ranges(sequences, length):
    ranges = []
    expected_start = 0
    for sequence in sequences:
        try:
            start = int(sequence["start"])
            stop = int(sequence["stop"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("each sequence needs integer start and stop offsets") from error
        if start != expected_start or stop <= start or stop > length:
            raise ValueError("sequences must be non-empty and contiguously cover the rows")
        ranges.append((start, stop))
        expected_start = stop
    if expected_start != length:
        raise ValueError("sequences must contiguously cover every row")
    return ranges


def _validate_temporal_inputs(rgb_features, sequences, availability, fresh):
    rgb = np.asarray(rgb_features)
    if rgb.ndim != 2 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("RGB features must have shape (N,D) with N,D > 0")
    if not np.issubdtype(rgb.dtype, np.floating) or not np.isfinite(rgb).all():
        raise ValueError("RGB features must be finite floating-point values")

    indicators = []
    for values, name in ((availability, "availability"), (fresh, "fresh")):
        values = np.asarray(values)
        if values.shape != (len(rgb),):
            raise ValueError(f"{name} must have shape (N,)")
        if not np.isin(values, (0, 1)).all():
            raise ValueError(f"{name} must contain only binary values")
        indicators.append(values.astype(bool, copy=False))
    return rgb, _recording_ranges(sequences, len(rgb)), indicators[0], indicators[1]


def _assemble_temporal_features(rgb, history, ranges, availability, fresh):
    delta = rgb - history
    change = np.empty(len(rgb), dtype=rgb.dtype)
    numerator = np.sum(rgb * history, axis=1)
    denominator = np.linalg.norm(rgb, axis=1) * np.linalg.norm(history, axis=1)
    valid = denominator > np.finfo(rgb.dtype).eps
    change[~valid] = 0.0
    cosine = np.zeros(len(rgb), dtype=rgb.dtype)
    cosine[valid] = numerator[valid] / denominator[valid]
    change[valid] = 1.0 - np.clip(cosine[valid], -1.0, 1.0)

    # A recording start has no history. Set both derived terms exactly to zero.
    for start, _ in ranges:
        delta[start] = 0.0
        change[start] = 0.0

    output = np.concatenate(
        (
            rgb,
            delta,
            change[:, None],
            availability.astype(rgb.dtype)[:, None],
            fresh.astype(rgb.dtype)[:, None],
        ),
        axis=1,
    )
    if not np.isfinite(output).all():
        raise ValueError("temporal RGB features must be finite")
    return output


def temporal_rgb_features(rgb_features, sequences, availability, fresh):
    """Return ``[x_t, x_t-x_(t-1), 1-cos, available, fresh]`` per update.

    The previous vector is reset to the current vector at each recording start, so
    neither the delta nor cosine term can cross a recording boundary.
    """

    rgb, ranges, availability, fresh = _validate_temporal_inputs(
        rgb_features, sequences, availability, fresh
    )
    history = rgb.copy()
    for start, stop in ranges:
        history[start + 1 : stop] = rgb[start : stop - 1]
    return _assemble_temporal_features(rgb, history, ranges, availability, fresh)


def shuffled_temporal_rgb_features(
    rgb_features,
    sequences,
    availability,
    fresh,
    *,
    seed,
    history_limit=12,
):
    """Build a deterministic, causal history-shuffle control.

    ``x_t`` remains fixed. For every non-initial update, one raw history vector is
    selected from the preceding ``history_limit`` updates in the same recording
    after shuffling those candidate indices with ``seed``. Delta and cosine change
    are then recomputed from the selected raw vector; derived feature rows are never
    shuffled. Recording starts use their current vector as history.
    """

    if not isinstance(history_limit, (int, np.integer)) or history_limit <= 0:
        raise ValueError("history_limit must be a positive integer")
    rgb, ranges, availability, fresh = _validate_temporal_inputs(
        rgb_features, sequences, availability, fresh
    )
    rng = np.random.default_rng(seed)
    history = rgb.copy()
    for start, stop in ranges:
        for current in range(start + 1, stop):
            candidates = np.arange(max(start, current - history_limit), current)
            history[current] = rgb[rng.permutation(candidates)[0]]
    return _assemble_temporal_features(rgb, history, ranges, availability, fresh)


def _validate_probabilities(values, name, expected_shape=None):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"{name} must have shape (N,C) with C >= 2")
    if expected_shape is not None and values.shape != expected_shape:
        raise ValueError("skeleton and RGB class probabilities must align")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError(f"{name} must be floating-point")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError(f"{name} rows must sum to one")
    return values


def _temperature_calibrate(probabilities, temperature):
    if not np.isscalar(temperature) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperatures must be positive finite scalars")
    with np.errstate(divide="ignore"):
        scaled = np.log(probabilities) / float(temperature)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    calibrated = np.exp(scaled)
    return calibrated / calibrated.sum(axis=1, keepdims=True)


def calibrated_probability_fusion(
    skeleton_probabilities,
    rgb_probabilities,
    skeleton_boundary_probabilities,
    rgb_boundary_probabilities,
    availability,
    *,
    rgb_weight,
    skeleton_temperature=1.0,
    rgb_temperature=1.0,
    skeleton_boundary_temperature=1.0,
    rgb_boundary_temperature=1.0,
):
    """Temperature-calibrate and convexly fuse full-class and boundary outputs.

    Calibration parameters are supplied explicitly and are never fit here. Missing
    RGB rows are copied from the original skeleton arrays after fusion, preserving
    the skeleton class and boundary values bit-for-bit even when temperatures differ.
    """

    skeleton = _validate_probabilities(skeleton_probabilities, "skeleton probabilities")
    rgb = _validate_probabilities(
        rgb_probabilities, "RGB probabilities", expected_shape=skeleton.shape
    )
    length = len(skeleton)
    boundaries = []
    for values, name in (
        (skeleton_boundary_probabilities, "skeleton boundary probabilities"),
        (rgb_boundary_probabilities, "RGB boundary probabilities"),
    ):
        values = np.asarray(values)
        if values.shape != (length,):
            raise ValueError(f"{name} must have shape (N,)")
        if not np.issubdtype(values.dtype, np.floating):
            raise ValueError(f"{name} must be floating-point")
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{name} must be finite probabilities")
        boundaries.append(values)
    availability = np.asarray(availability)
    if availability.shape != (length,) or not np.isin(availability, (0, 1)).all():
        raise ValueError("availability must be a binary array with shape (N,)")
    availability = availability.astype(bool, copy=False)
    if not np.isscalar(rgb_weight) or not np.isfinite(rgb_weight) or not 0 <= rgb_weight <= 1:
        raise ValueError("rgb_weight must be a finite scalar between zero and one")

    skeleton_calibrated = _temperature_calibrate(skeleton, skeleton_temperature)
    rgb_calibrated = _temperature_calibrate(rgb, rgb_temperature)
    fused_class = skeleton.copy()
    fused_class[availability] = (
        (1.0 - rgb_weight) * skeleton_calibrated[availability]
        + rgb_weight * rgb_calibrated[availability]
    )

    skeleton_boundary, rgb_boundary = boundaries
    skeleton_boundary_calibrated = _temperature_calibrate(
        np.stack((1.0 - skeleton_boundary, skeleton_boundary), axis=1),
        skeleton_boundary_temperature,
    )[:, 1]
    rgb_boundary_calibrated = _temperature_calibrate(
        np.stack((1.0 - rgb_boundary, rgb_boundary), axis=1),
        rgb_boundary_temperature,
    )[:, 1]
    fused_boundary = skeleton_boundary.copy()
    fused_boundary[availability] = (
        (1.0 - rgb_weight) * skeleton_boundary_calibrated[availability]
        + rgb_weight * rgb_boundary_calibrated[availability]
    )
    return fused_class, fused_boundary
