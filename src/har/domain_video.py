"""Contracts for domain-pretrained causal video evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .protocol import CALIBRATION_SUBJECTS, FINAL_SUBJECTS, FIT_SUBJECTS, SELECTION_SUBJECTS


ALLOWED_ENCODERS = {"videomae_v2_base", "videomae_v2_large", "internvideo2_stage2"}


def validate_cache_config(cache, sequence_index):
    """Reject caches that lack domain provenance or open held-out media."""

    allowed_subjects = FIT_SUBJECTS | CALIBRATION_SUBJECTS
    recordings = cache.get("cached_recordings", [])
    expected = [
        row["recording"]
        for row in sequence_index["splits"]["train"]
        if row["recording"][:3] in allowed_subjects
    ]
    if cache.get("encoder") not in ALLOWED_ENCODERS:
        raise ValueError("Phase 34 cache uses an unsupported encoder")
    if "assembly101" not in cache.get("pretraining_datasets", []):
        raise ValueError("Phase 34 cache lacks Assembly101 pretraining provenance")
    if recordings != expected:
        raise ValueError("Phase 34 cache does not cover fit/calibration in order")
    forbidden = SELECTION_SUBJECTS | FINAL_SUBJECTS
    if any(recording[:3] in forbidden for recording in recordings):
        raise ValueError("Phase 34 cache includes held-out subjects")
    if cache.get("selection_media_opened") is not False:
        raise ValueError("Phase 34 cache opened selection media")
    if cache.get("protected_final_media_opened") is not False:
        raise ValueError("Phase 34 cache opened protected-final media")
    if cache.get("views") != ["workspace", "wrist"]:
        raise ValueError("Phase 34 requires workspace and wrist evidence")
    if not cache.get("strictly_trailing") or int(cache.get("feature_dim", 0)) < 1:
        raise ValueError("Phase 34 cache lacks causal feature metadata")
    return expected


def validate_fusion_cache_config(cache, sequence_index, gate, gate_sha256):
    """Require a passed Phase 34 gate before selection video is present."""

    expected = [row["recording"] for row in sequence_index["splits"]["train"]]
    if cache.get("cached_recordings") != expected:
        raise ValueError("Phase 35 cache must cover every development recording")
    if not gate.get("passed") or not gate.get("fusion_authorized"):
        raise ValueError("Phase 35 cache lacks a passed Phase 34 gate")
    if cache.get("phase34_gate_sha256") != gate_sha256:
        raise ValueError("Phase 35 cache gate provenance drifted")
    if cache.get("selection_media_opened") is not True:
        raise ValueError("Phase 35 cache must declare selection media")
    if cache.get("protected_final_media_opened") is not False:
        raise ValueError("Phase 35 cache opened protected-final media")
    return expected


def load_recording_features(path, update_times, feature_dim):
    """Load aligned dual-view features and enforce strict causal timestamps."""

    with np.load(path, allow_pickle=False) as values:
        workspace = np.asarray(values["workspace_features"], dtype=np.float32)
        wrist = np.asarray(values["wrist_features"], dtype=np.float32)
        cached_times = np.asarray(values["update_rgb_times"], dtype=np.float64)
        upper = np.asarray(values["frame_time_upper_bounds"], dtype=np.float64)
        available = np.asarray(values["available"])
    expected = (len(update_times), feature_dim)
    if workspace.shape != expected or wrist.shape != expected:
        raise ValueError(f"{Path(path).name}: feature shapes do not align")
    if not np.array_equal(cached_times, np.asarray(update_times, dtype=np.float64)):
        raise ValueError(f"{Path(path).name}: update timestamps do not align")
    if available.shape != (len(update_times), 2) or not available.all():
        raise ValueError(f"{Path(path).name}: dual-view coverage is incomplete")
    if upper.ndim != 3 or upper.shape[:2] != (len(update_times), 2):
        raise ValueError(f"{Path(path).name}: causal timestamps do not align")
    if np.any(upper > np.asarray(update_times)[:, None, None] + 1e-9):
        raise ValueError(f"{Path(path).name}: clip includes future video")
    features = np.concatenate((workspace, wrist), axis=1)
    if not np.isfinite(features).all():
        raise ValueError(f"{Path(path).name}: features must be finite")
    return features


def load_cache(cache_dir, sequence_index, update_times_by_recording):
    cache_dir = Path(cache_dir)
    cache = json.loads((cache_dir / "cache_config.json").read_text())
    recordings = validate_cache_config(cache, sequence_index)
    features = [
        load_recording_features(
            cache_dir / f"{recording}.npz",
            update_times_by_recording[recording],
            int(cache["feature_dim"]),
        )
        for recording in recordings
    ]
    return np.concatenate(features), cache


def domain_video_gate(candidate, ordered_cls, history_shuffle, subject_f1):
    """Apply the registered Phase 34 representation screen."""

    deltas = {
        "macro_f1_vs_ordered_cls": candidate["frame_macro_f1"]
        - ordered_cls["frame_macro_f1"],
        "f1_50_vs_ordered_cls": candidate["f1_50"] - ordered_cls["f1_50"],
        "macro_f1_vs_history_shuffle": candidate["frame_macro_f1"]
        - history_shuffle["frame_macro_f1"],
        "f1_50_vs_history_shuffle": candidate["f1_50"] - history_shuffle["f1_50"],
    }
    checks = {
        "macro_f1_vs_ordered_cls_at_least_plus_0_030": deltas["macro_f1_vs_ordered_cls"] >= 0.03,
        "f1_50_vs_ordered_cls_at_least_plus_0_030": deltas["f1_50_vs_ordered_cls"] >= 0.03,
        "beats_history_shuffle_on_both_metrics": deltas["macro_f1_vs_history_shuffle"] > 0
        and deltas["f1_50_vs_history_shuffle"] > 0,
        "both_calibration_subjects_nonnegative": set(subject_f1) == set(CALIBRATION_SUBJECTS)
        and all(values["candidate"] >= values["ordered_cls"] for values in subject_f1.values()),
    }
    passed = all(checks.values())
    return {
        "deltas": deltas,
        "checks": checks,
        "passed": passed,
        "decision": "open_factorized_fusion" if passed else "stop_video_representation",
    }


def shuffle_past_features(features, sequences, seed, history_limit=12):
    """Replace each noninitial video row with deterministic same-recording history."""

    features = np.asarray(features)
    result = features.copy()
    rng = np.random.default_rng(seed)
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        for current in range(start + 1, stop):
            candidates = np.arange(max(start, current - history_limit), current)
            result[current] = features[rng.permutation(candidates)[0]]
    return result


def factorized_fusion_gate(candidate, skeleton, shuffled, missing_exact, subjects):
    """Apply the registered Phase 35 promotion conditions."""

    deltas = {
        key: candidate[key] - skeleton[key]
        for key in ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score")
    }
    checks = {
        "macro_f1_at_least_plus_0_030": deltas["frame_macro_f1"] >= 0.03,
        "f1_50_at_least_plus_0_030": deltas["f1_50"] >= 0.03,
        "edit_no_worse_than_minus_1": deltas["edit_score"] >= -1.0,
        "frame_accuracy_nonnegative": deltas["frame_accuracy"] >= 0.0,
        "both_subjects_nonnegative": set(subjects) == set(SELECTION_SUBJECTS)
        and all(value >= 0 for value in subjects.values()),
        "shuffle_loses_gain": shuffled["frame_macro_f1"] < candidate["frame_macro_f1"]
        and shuffled["f1_50"] < candidate["f1_50"],
        "missing_video_is_exact_skeleton": bool(missing_exact),
    }
    passed = all(checks.values())
    return {
        "deltas": deltas,
        "checks": checks,
        "passed": passed,
        "decision": "freeze_for_protected_final" if passed else "stop_factorized_fusion",
    }
