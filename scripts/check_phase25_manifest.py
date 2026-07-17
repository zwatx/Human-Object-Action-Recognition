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
            "name", "threshold", "rise_lookback_updates",
            "refractory_updates", "reset_scope",
        },
        "completion decoder",
    )
    if decoder != {
        "name": "active_exit_rising_edge_v1",
        "threshold": 0.5,
        "rise_lookback_updates": 1,
        "refractory_updates": 1,
        "reset_scope": "recording",
    }:
        raise EvidenceError("Phase 25 completion decoder drifted")

    seed0 = _exact(
        manifest["seed0_gate"],
        {
            "mean_progress_relative_improvement",
            "mean_remaining_improvement_seconds",
            "continue_three_seeds",
        },
        "seed-0 gate",
    )
    seed0_progress = _finite(
        seed0["mean_progress_relative_improvement"], "seed0 progress"
    )
    seed0_remaining = _finite(
        seed0["mean_remaining_improvement_seconds"], "seed0 remaining"
    )
    expected_continue = seed0_progress >= 0.05 or seed0_remaining >= 0.05
    if type(seed0["continue_three_seeds"]) is not bool or seed0["continue_three_seeds"] != expected_continue:
        raise EvidenceError("Phase 25 seed-0 decision drifted")

    means = _exact(manifest["three_seed_means"], SUBJECTS, "three-seed means")
    passed = 0
    for subject in SUBJECTS:
        row = _exact(means[subject], METRIC_KEYS, f"three-seed means.{subject}")
        values = {name: _finite(value, f"{subject}.{name}") for name, value in row.items()}
        checks = (
            values["progress_relative_improvement"] >= 0.15,
            values["remaining_improvement_seconds"] >= 0.15,
            values["decoded_monotonic_violation_rate"] < 0.02,
            values["interval_coverage"] >= 0.75,
            values["interval_coverage"] <= 0.90,
            values["completion_f1_improvement"] >= 0.03,
        )
        passed += sum(checks)
        if values["interval_mean_width"] < 0:
            raise EvidenceError("Phase 25 interval width cannot be negative")
    total = len(SUBJECTS) * 6
    failed = total - passed
    counts = _exact(manifest["gate_checks"], {"passed", "failed", "total"}, "gate counts")
    if (counts["passed"], counts["failed"], counts["total"]) != (passed, failed, total):
        raise EvidenceError("Phase 25 gate counts drifted")
    if failed == 0:
        raise EvidenceError("Phase 25 negative decision has no failed gate")

    identity = _exact(
        manifest["frozen_identity"],
        {"class_probabilities_identical", "boundary_probabilities_identical"},
        "frozen identity",
    )
    if any(type(value) is not bool or not value for value in identity.values()):
        raise EvidenceError("Phase 25 frozen temporal identity drifted")
    hashes = _exact(
        manifest["source_sha256"],
        {"three_seed_gate", "seed0_report", "seed1_report", "seed2_report"},
        "source hashes",
    )
    if any(not isinstance(value, str) or SHA256.fullmatch(value) is None for value in hashes.values()):
        raise EvidenceError("Phase 25 source digest drifted")
    return {"passed": passed, "failed": failed, "gate_passes": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="docs/phase25_results_manifest.json")
    args = parser.parse_args()
    result = validate_manifest(json.loads(Path(args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 25 correctly stops the causal progress head")


if __name__ == "__main__":
    main()
