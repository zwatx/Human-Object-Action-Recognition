#!/usr/bin/env python3
"""Recompute the portable Phase 31 residual-life decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import EvidenceError, validate_artifact_records


SUBJECTS = {"P13", "P14"}
GATE_NAMES = {
    "clock_progress",
    "clock_remaining",
    "boundary_progress",
    "boundary_remaining",
    "monotonic",
    "interval_80",
}


def _exact(value: object, keys: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise EvidenceError(f"Phase 31 {location} schema drifted")
    return value


def validate_manifest(root: Path, manifest: dict) -> dict[str, int | str | bool]:
    root = Path(root).resolve()
    _exact(
        manifest,
        {
            "artifact_version",
            "phase",
            "experiment",
            "status",
            "decision",
            "protocol",
            "registered_candidate",
            "internal_holdout",
            "gate_thresholds",
            "subjects",
            "gate_checks",
            "frozen_identity",
            "inputs",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["phase"] != 31
        or manifest["experiment"] != "phase31_boundary_conditioned_residual_life"
        or manifest["status"] != "complete_not_promoted"
        or manifest["decision"] != "stop_at_calibration"
    ):
        raise EvidenceError("Phase 31 identity or decision drifted")

    protocol = _exact(
        manifest["protocol"],
        {
            "protocol_id",
            "fit_subjects",
            "internal_holdout_subjects",
            "calibration_subjects",
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
        },
        "protocol",
    )
    if (
        protocol["protocol_id"] != "inhard_subject_dev_v1"
        or set(protocol["internal_holdout_subjects"]) != {"P11", "P12"}
        or set(protocol["calibration_subjects"]) != SUBJECTS
        or any(
            type(protocol[name]) is not bool or protocol[name]
            for name in (
                "selection_arrays_opened",
                "protected_final_arrays_opened",
                "protected_final_media_opened",
            )
        )
    ):
        raise EvidenceError("Phase 31 split isolation drifted")

    candidate = _exact(
        manifest["registered_candidate"],
        {"name", "boundary_bins", "min_support", "fallback", "background_output"},
        "candidate",
    )
    if candidate != {
        "name": "boundary_conditioned_residual_life_table",
        "boundary_bins": 2,
        "min_support": 10,
        "fallback": ["class_age_boundary", "class_age", "age", "global"],
        "background_output": "zero",
    }:
        raise EvidenceError("Phase 31 registered candidate drifted")

    holdout = _exact(
        manifest["internal_holdout"],
        {
            "eligible",
            "elapsed_isotonic",
            "candidate",
            "progress_relative_improvement",
            "remaining_improvement_seconds",
            "pre_gate_passed",
        },
        "internal holdout",
    )
    for name in ("elapsed_isotonic", "candidate"):
        _exact(
            holdout[name],
            {"progress_mae", "remaining_mae_seconds"},
            f"internal {name}",
        )
    progress_improvement = (
        holdout["elapsed_isotonic"]["progress_mae"]
        - holdout["candidate"]["progress_mae"]
    ) / holdout["elapsed_isotonic"]["progress_mae"]
    remaining_improvement = (
        holdout["elapsed_isotonic"]["remaining_mae_seconds"]
        - holdout["candidate"]["remaining_mae_seconds"]
    )
    if (
        holdout["eligible"] != 2549
        or abs(holdout["progress_relative_improvement"] - progress_improvement) > 1e-12
        or abs(holdout["remaining_improvement_seconds"] - remaining_improvement) > 1e-12
        or holdout["pre_gate_passed"] is not (
            progress_improvement >= 0.05 and remaining_improvement >= 0.05
        )
        or holdout["pre_gate_passed"] is not True
    ):
        raise EvidenceError("Phase 31 internal FIT pre-gate drifted")

    thresholds = _exact(
        manifest["gate_thresholds"],
        {
            "clock_progress_relative_improvement",
            "clock_remaining_improvement_seconds",
            "boundary_progress_relative_improvement",
            "boundary_remaining_improvement_seconds",
            "max_monotonic_violation_rate",
            "interval_coverage_min",
            "interval_coverage_max",
        },
        "thresholds",
    )
    if thresholds != {
        "clock_progress_relative_improvement": 0.15,
        "clock_remaining_improvement_seconds": 0.15,
        "boundary_progress_relative_improvement": 0.01,
        "boundary_remaining_improvement_seconds": 0.02,
        "max_monotonic_violation_rate": 0.02,
        "interval_coverage_min": 0.75,
        "interval_coverage_max": 0.9,
    }:
        raise EvidenceError("Phase 31 registered thresholds drifted")

    subjects = manifest["subjects"]
    if not isinstance(subjects, dict) or set(subjects) != SUBJECTS:
        raise EvidenceError("Phase 31 calibration subjects drifted")
    all_gates = []
    subjects_passed = 0
    for subject, row in subjects.items():
        _exact(
            row,
            {
                "candidate",
                "class_age_ablation",
                "best_control",
                "decoded_monotonic_violation_rate",
                "interval_coverage",
                "interval_mean_width",
                "gates",
            },
            f"{subject} result",
        )
        for name in ("candidate", "class_age_ablation", "best_control"):
            _exact(
                row[name],
                {"progress_mae", "remaining_mae_seconds"},
                f"{subject} {name}",
            )
        progress_clock = (
            row["best_control"]["progress_mae"]
            - row["candidate"]["progress_mae"]
        ) / row["best_control"]["progress_mae"]
        remaining_clock = (
            row["best_control"]["remaining_mae_seconds"]
            - row["candidate"]["remaining_mae_seconds"]
        )
        progress_boundary = (
            row["class_age_ablation"]["progress_mae"]
            - row["candidate"]["progress_mae"]
        ) / row["class_age_ablation"]["progress_mae"]
        remaining_boundary = (
            row["class_age_ablation"]["remaining_mae_seconds"]
            - row["candidate"]["remaining_mae_seconds"]
        )
        expected = {
            "clock_progress": progress_clock >= thresholds["clock_progress_relative_improvement"],
            "clock_remaining": remaining_clock >= thresholds["clock_remaining_improvement_seconds"],
            "boundary_progress": progress_boundary >= thresholds["boundary_progress_relative_improvement"],
            "boundary_remaining": remaining_boundary >= thresholds["boundary_remaining_improvement_seconds"],
            "monotonic": row["decoded_monotonic_violation_rate"] < thresholds["max_monotonic_violation_rate"],
            "interval_80": thresholds["interval_coverage_min"] <= row["interval_coverage"] <= thresholds["interval_coverage_max"],
        }
        gates = _exact(row["gates"], GATE_NAMES, f"{subject} gates")
        if any(type(value) is not bool for value in gates.values()) or gates != expected:
            raise EvidenceError(f"Phase 31 {subject} gate rows drifted")
        all_gates.extend(gates.values())
        subjects_passed += all(gates.values())

    checks = _exact(
        manifest["gate_checks"],
        {"passed", "failed", "total", "subjects_passed", "subjects_total"},
        "gate checks",
    )
    passed = sum(all_gates)
    failed = len(all_gates) - passed
    if checks != {
        "passed": passed,
        "failed": failed,
        "total": len(all_gates),
        "subjects_passed": subjects_passed,
        "subjects_total": len(subjects),
    } or failed == 0:
        raise EvidenceError("Phase 31 gate counts or negative decision drifted")

    identity = _exact(
        manifest["frozen_identity"],
        {"class_probabilities_identical", "boundary_probabilities_identical"},
        "frozen identity",
    )
    if any(type(value) is not bool or not value for value in identity.values()):
        raise EvidenceError("Phase 31 frozen temporal identity drifted")
    records = manifest["inputs"]
    if not isinstance(records, list) or [row.get("path") for row in records] != [
        "docs/phase25_results_manifest.json"
    ]:
        raise EvidenceError("Phase 31 portable input drifted")
    validate_artifact_records(root, records)
    return {
        "passed": passed,
        "failed": failed,
        "subjects_passed": subjects_passed,
        "selection_opened": False,
        "protected_final_opened": False,
        "decision": manifest["decision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase31_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = validate_manifest(root, json.loads((root / args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 31 stops at calibration with selection and protected final unopened")


if __name__ == "__main__":
    main()
