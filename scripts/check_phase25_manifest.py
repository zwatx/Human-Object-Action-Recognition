#!/usr/bin/env python3
"""Validate the repository-portable Phase 25 progress decision."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from har.evidence import EvidenceError


SUBJECTS = ("P13", "P14")
SHA256 = re.compile(r"[0-9a-f]{64}")
METRIC_KEYS = {
    "progress_relative_improvement",
    "remaining_improvement_seconds",
    "decoded_monotonic_violation_rate",
    "interval_coverage",
    "interval_mean_width",
    "completion_f1_improvement",
}


def _exact(value, keys, location):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise EvidenceError(f"Phase 25 {location} schema drifted")
    return value


def _finite(value, location):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvidenceError(f"Phase 25 {location} must be finite")
    return float(value)


def validate_manifest(manifest: dict) -> dict[str, int | bool]:
    _exact(
        manifest,
        {
            "artifact_version", "experiment", "status", "decision", "protocol",
            "head_scope", "completion_decoder", "seed0_gate", "three_seed_means", "gate_checks",
            "frozen_identity", "source_sha256",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["experiment"] != "phase25_causal_action_progress"
        or manifest["status"] != "complete_negative_result"
        or manifest["decision"] != "stop_causal_progress"
    ):
        raise EvidenceError("Phase 25 result identity drifted")

    protocol = _exact(
        manifest["protocol"],
        {
            "protocol_id", "training_role", "checkpoint_role",
            "calibration_subjects", "selection_arrays_opened",
            "protected_final_arrays_opened", "protected_final_media_opened",
        },
        "protocol",
    )
    if (
        protocol["protocol_id"] != "inhard_subject_dev_v1"
        or protocol["training_role"] != "fit"
        or protocol["checkpoint_role"] != "fit_internal_holdout"
        or protocol["calibration_subjects"] != list(SUBJECTS)
        or any(
            type(protocol[name]) is not bool or protocol[name]
            for name in (
                "selection_arrays_opened", "protected_final_arrays_opened",
                "protected_final_media_opened",
            )
        )
    ):
        raise EvidenceError("Phase 25 protocol isolation drifted")

    scope = _exact(
        manifest["head_scope"],
        {"frozen_backbone", "head_seeds", "input", "outputs"},
        "head scope",
    )
    if (
        scope["frozen_backbone"] != "outputs/phase18/skeleton_tcn_s0/best.pt"
        or scope["head_seeds"] != [0, 1, 2]
        or scope["input"]
        != "frozen_hidden_128+class_probabilities_14+log1p_decoded_age_1"
        or scope["outputs"] != [
            "progress_mean", "remaining_seconds", "progress_interval_80",
            "completion_probability",
        ]
    ):
        raise EvidenceError("Phase 25 head contract drifted")

    decoder = _exact(
        manifest["completion_decoder"],
        {
