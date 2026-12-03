"""Validation helpers for the target-fusion runtime receipt."""

from __future__ import annotations

import numpy as np


def latency_summary(milliseconds):
    values = np.asarray(milliseconds, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("latency samples must be a non-empty vector")
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("latency samples must be finite and positive")
    return {
        "samples": int(len(values)),
        "mean_ms_per_update": float(values.mean()),
        "p50_ms_per_update": float(np.percentile(values, 50)),
        "p95_ms_per_update": float(np.percentile(values, 95)),
        "max_ms_per_update": float(values.max()),
    }


def validate_causal_sidecar(sidecar):
    if sidecar.get("artifact_version") != 3:
        raise ValueError("runtime benchmark requires corrected RGB artifact v3")
    if sidecar.get("causal") is not True:
        raise ValueError("RGB sidecar is not causal")
    if sidecar.get("sampling_kind") != "ffmpeg_fps6_prior_slot_v1":
        raise ValueError("RGB cache does not use the registered prior-slot sampler")
    lag = sidecar.get("nominal_causal_safety_lag_seconds")
    residual = sidecar.get("alignment_qc", {}).get("max_abs_residual_seconds")
    if not isinstance(lag, (int, float)) or not isinstance(residual, (int, float)):
        raise ValueError("RGB sidecar lacks causal timing evidence")
    if lag <= 0 or residual < 0 or residual >= lag:
        raise ValueError("RGB timing residual consumes the causal safety lag")
    return {
        "passed": True,
        "artifact_version": 3,
        "sampling_kind": sidecar["sampling_kind"],
        "nominal_safety_lag_seconds": float(lag),
        "max_abs_alignment_residual_seconds": float(residual),
        "minimum_remaining_lag_seconds": float(lag - residual),
    }
