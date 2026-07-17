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
        "mean_progress_relative_improvement": progress_gain,
        "mean_remaining_improvement_seconds": remaining_gain,
        "rows": [
            {
                "metric": "mean_progress_relative_improvement",
                "operator": ">=",
                "threshold": SEED0_PROGRESS_GAIN,
                "observed": progress_gain,
                "passed": progress_passes,
            },
            {
                "metric": "mean_remaining_improvement_seconds",
                "operator": ">=",
                "threshold": SEED0_REMAINING_GAIN_SECONDS,
                "observed": remaining_gain,
                "passed": remaining_passes,
            },
        ],
        "continue_three_seeds": continues,
        "decision": "continue_three_seeds" if continues else "stop_after_seed0",
    }


def _gate_row(subject, metric, operator, threshold, observed):
    if operator == ">=":
        passed = observed >= threshold
    elif operator == "<=":
        passed = observed <= threshold
    elif operator == "<":
        passed = observed < threshold
    else:
        raise ValueError(f"unsupported gate operator: {operator}")
    return {
        "subject": subject,
        "metric": metric,
        "operator": operator,
        "threshold": threshold,
        "observed": float(observed),
        "passed": bool(passed),
    }


def _validate_shared_controls(reports):
    first = reports[0]
    source_keys = ("cache_config_sha256", "calibration_artifact_sha256", "clock_sha256")
    for report in reports[1:]:
        if any(report["source"].get(key) != first["source"].get(key) for key in source_keys):
            raise ValueError("Phase 25 seed reports use different calibration sources")
        for subject in SUBJECTS:
            if report["subjects"][subject]["controls"] != first["subjects"][subject]["controls"]:
                raise ValueError("Phase 25 causal controls drifted between seeds")
            if (
                report["subjects"][subject]["completion_event"]["boundary_only"]
                != first["subjects"][subject]["completion_event"]["boundary_only"]
            ):
                raise ValueError("Phase 25 boundary-only completion control drifted")
        for key in (
            "source_class_sha256",
            "source_boundary_sha256",
            "artifact_class_sha256",
            "artifact_boundary_sha256",
        ):
            if report["frozen_identity"].get(key) != first["frozen_identity"].get(key):
                raise ValueError("Phase 25 frozen temporal identity drifted between seeds")


def evaluate_three_seed_gate(reports: list[dict]) -> dict:
    if len(reports) != 3:
        raise ValueError("Phase 25 full gate requires exactly three reports")
    for seed, report in enumerate(reports):
        validate_report(report, expected_seed=seed)
    seed0 = evaluate_seed0(reports[0])
    if not seed0["continue_three_seeds"]:
        raise ValueError("seeds 1/2 were run despite the Phase 25 seed-0 stop rule")
    _validate_shared_controls(reports)

    rows = []
    means = {}
    for subject in SUBJECTS:
        metrics = {
            "progress_relative_improvement": float(np.mean([
                report["subjects"][subject]["improvement"]["progress_relative"]
                for report in reports
            ])),
            "remaining_improvement_seconds": float(np.mean([
                report["subjects"][subject]["improvement"]["remaining_seconds"]
                for report in reports
            ])),
            "decoded_monotonic_violation_rate": float(np.mean([
                report["subjects"][subject]["monotonic"]["decoded_violation_rate"]
                for report in reports
            ])),
            "interval_coverage": float(np.mean([
                report["subjects"][subject]["interval_80"]["coverage"]
                for report in reports
            ])),
            "interval_mean_width": float(np.mean([
                report["subjects"][subject]["interval_80"]["mean_width"]
                for report in reports
            ])),
