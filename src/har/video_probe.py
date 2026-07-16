"""Frozen full-scene video feature and feasibility-screen contracts."""

from __future__ import annotations

import hashlib

import numpy as np


def causal_clip_indices(update_time, decode_start, frame_count, *, fps=6.0, frames=8):
    """Select a left-padded clip whose frame intervals end no later than update."""

    if update_time < decode_start or frame_count < 1 or fps <= 0 or frames < 1:
        raise ValueError("causal clip timing is invalid")
    newest = min(frame_count - 1, int(np.floor((update_time - decode_start) * fps)) - 1)
    if newest < 0:
        raise ValueError("no decoded frame ends before this update")
    indices = np.arange(newest - frames + 1, newest + 1, dtype=np.int64)
    indices = np.maximum(indices, 0)
    upper_bounds = decode_start + (indices + 1) / fps
    if np.any(upper_bounds > update_time + 1e-9):
        raise ValueError("video clip includes a frame after the update time")
    return indices, upper_bounds


def _seed(*parts):
    value = "\0".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "little")


def context_summary(features, sequences, *, shuffle_history=False, control_seed=2301):
    """Build a fixed order-sensitive linear-probe summary of 13 causal updates."""

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("video probe features must be a finite matrix")
    result = np.zeros((len(features), features.shape[1] * 4), dtype=np.float32)
    cursor = 0
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start != cursor or stop <= start or stop > len(features):
            raise ValueError("video probe sequences must contiguously cover features")
        for row in range(start, stop):
            history = np.arange(max(start, row - 12), row, dtype=np.int64)
            if shuffle_history and len(history) > 1:
                history = np.random.default_rng(
                    _seed(control_seed, sequence["recording"], row - start)
                ).permutation(history)
            current = features[row]
            previous = features[history[-1]] if len(history) else current
            older_mean = features[history].mean(0) if len(history) else current
            if len(history):
                weights = np.arange(1, len(history) + 1, dtype=np.float32)
                trend = (features[history] * weights[:, None]).sum(0) / weights.sum()
            else:
                trend = current
            result[row] = np.concatenate((current, previous, older_mean, trend))
        cursor = stop
    if cursor != len(features):
        raise ValueError("video probe sequences do not cover every feature row")
    return result


def feasibility_gate(candidate, ordered_cls, history_shuffle, subject_f1):
    """Evaluate the four registered R4 fit/calibration feasibility conditions."""

    macro_delta = candidate["frame_macro_f1"] - ordered_cls["frame_macro_f1"]
    f1_delta = candidate["f1_50"] - ordered_cls["f1_50"]
    shuffle_delta = candidate["f1_50"] - history_shuffle["f1_50"]
    subjects = sorted(subject_f1)
    subject_passes = {
        subject: subject_f1[subject]["candidate"] > subject_f1[subject]["ordered_cls"]
        for subject in subjects
    }
    checks = {
        "macro_f1_vs_ordered_cls_at_least_plus_0_020": macro_delta >= 0.02,
        "f1_50_vs_ordered_cls_at_least_plus_0_020": f1_delta >= 0.02,
        "improves_both_calibration_subjects": len(subjects) == 2
        and all(subject_passes.values()),
        "f1_50_vs_history_shuffle_at_least_plus_0_030": shuffle_delta >= 0.03,
        "causal_extraction_contract_documented": bool(
            candidate.get("causal_extraction_contract")
        ),
    }
    return {
        "deltas": {
            "frame_macro_f1_vs_ordered_cls": macro_delta,
            "f1_50_vs_ordered_cls": f1_delta,
            "f1_50_vs_history_shuffle": shuffle_delta,
        },
        "subject_improvements": subject_passes,
        "checks": checks,
        "passed": all(checks.values()),
        "decision": (
            "open_video_expert_selection"
            if all(checks.values())
            else "stop_video_representation"
        ),
    }
