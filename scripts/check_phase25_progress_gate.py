#!/usr/bin/env python3
"""Apply the Phase 25 seed-0 stop rule and three-seed progress gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from har.evidence import atomic_write_json, sha256_file


SUBJECTS = ("P13", "P14")
SEED0_PROGRESS_GAIN = 0.05
SEED0_REMAINING_GAIN_SECONDS = 0.05
PROGRESS_GAIN = 0.15
REMAINING_GAIN_SECONDS = 0.15
MAX_MONOTONIC_VIOLATION = 0.02
MIN_INTERVAL_COVERAGE = 0.75
MAX_INTERVAL_COVERAGE = 0.90
COMPLETION_F1_GAIN = 0.03
COMPLETION_DECODER_CONFIG = {
    "name": "active_exit_rising_edge_v1",
    "threshold": 0.5,
    "rise_lookback_updates": 1,
    "refractory_updates": 1,
    "reset_scope": "recording",
}
COMPLETION_TOLERANCE_UPDATES = 1


def validate_report(report: dict, expected_seed: int | None = None) -> None:
    if (
        report.get("artifact_version") != 1
        or report.get("experiment") != "phase25_causal_action_progress"
        or report.get("split") != "calibration"
        or set(report.get("subjects", {})) != set(SUBJECTS)
        or report.get("accessed_roles") != ["calibration"]
        or report.get("calibration_used_for_training_or_checkpointing") is not False
        or report.get("selection_or_final_opened") is not False
    ):
        raise ValueError("Phase 25 report protocol drifted")
    if expected_seed is not None and report.get("seed") != expected_seed:
        raise ValueError(f"Phase 25 report seed {expected_seed} drifted")
    identity = report.get("frozen_identity", {})
    if not all(
        identity.get(key) is True
        for key in (
            "class_probabilities_identical",
            "boundary_probabilities_identical",
        )
    ):
        raise ValueError("Phase 25 report does not preserve frozen temporal outputs")
    completion = report.get("completion_event", {})
    if (
        completion.get("decoder") != COMPLETION_DECODER_CONFIG
        or completion.get("tolerance_updates") != COMPLETION_TOLERANCE_UPDATES
    ):
        raise ValueError("Phase 25 completion decoder provenance drifted")
    for subject in SUBJECTS:
        row = report["subjects"][subject]
        try:
            values = (
                row["improvement"]["progress_relative"],
                row["improvement"]["remaining_seconds"],
                row["monotonic"]["decoded_violation_rate"],
                row["interval_80"]["coverage"],
                row["interval_80"]["mean_width"],
                row["completion_event"]["f1_improvement"],
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Phase 25 {subject} metrics are incomplete") from exc
        if not np.isfinite(values).all() or row["interval_80"].get("eligible", 0) <= 0:
            raise ValueError(f"Phase 25 {subject} metrics are invalid")
        if row["interval_80"].get("source_subject") != next(
            value for value in SUBJECTS if value != subject
        ):
            raise ValueError("Phase 25 interval is not cross-fit by calibration subject")


def evaluate_seed0(report: dict) -> dict:
    validate_report(report, expected_seed=0)
    progress_gain = float(np.mean([
        report["subjects"][subject]["improvement"]["progress_relative"]
        for subject in SUBJECTS
    ]))
    remaining_gain = float(np.mean([
        report["subjects"][subject]["improvement"]["remaining_seconds"]
        for subject in SUBJECTS
    ]))
    progress_passes = progress_gain >= SEED0_PROGRESS_GAIN
    remaining_passes = remaining_gain >= SEED0_REMAINING_GAIN_SECONDS
    continues = progress_passes or remaining_passes
    return {
        "artifact_version": 1,
        "phase": 25,
        "stage": "seed0_early_stop",
        "seed": 0,
