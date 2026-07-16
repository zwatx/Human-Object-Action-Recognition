#!/usr/bin/env python3
"""Validate the repository-portable Phase 23 representation-screen gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import EvidenceError


def validate_manifest(manifest: dict) -> dict[str, int]:
    if manifest.get("artifact_version") != 1:
        raise EvidenceError("Phase 23 manifest artifact version drifted")
    if (
        manifest.get("status") != "complete_negative_result"
        or manifest.get("decision") != "stop_video_representation"
    ):
        raise EvidenceError("Phase 23 status or decision drifted")
    protocol = manifest.get("protocol", {})
    if protocol.get("selection_subjects_opened") or protocol.get(
        "protected_final_subjects_opened"
    ):
        raise EvidenceError("Phase 23 protected-subject contract drifted")
    if manifest.get("selection_evaluation_authorized") is not False:
        raise EvidenceError("Phase 23 selection authorization drifted")
    if manifest.get("fusion_authorized") is not False:
        raise EvidenceError("Phase 23 fusion authorization drifted")

    metrics = manifest.get("metrics", {})
    try:
        ordered = metrics["ordered_cls"]
        shuffled = metrics["history_shuffle"]
        candidate = metrics["r3d18_fullscene"]
        subjects = manifest["subject_f1_50"]
        expected = {
            "macro_f1_vs_ordered_cls_at_least_plus_0_020": (
                candidate["frame_macro_f1"] - ordered["frame_macro_f1"] >= 0.02
            ),
            "f1_50_vs_ordered_cls_at_least_plus_0_020": (
                candidate["f1_50"] - ordered["f1_50"] >= 0.02
            ),
            "improves_both_calibration_subjects": (
                set(subjects) == {"P13", "P14"}
                and all(
                    row["candidate"] > row["ordered_cls"]
                    for row in subjects.values()
                )
            ),
            "f1_50_vs_history_shuffle_at_least_plus_0_030": (
                candidate["f1_50"] - shuffled["f1_50"] >= 0.03
            ),
            "causal_extraction_contract_documented": bool(
                manifest["representation"]["causal_extraction_contract"]
            ),
        }
    except (KeyError, TypeError) as error:
        raise EvidenceError("Phase 23 metric evidence is incomplete") from error
    checks = manifest.get("gate_checks", {})
    observed = {
        key: value
        for key, value in checks.items()
        if key not in {"passed", "failed", "total"}
    }
    if observed != expected:
        raise EvidenceError("Phase 23 gate rows do not match the recorded metrics")
    passed = sum(expected.values())
    failed = len(expected) - passed
    if (checks.get("passed"), checks.get("failed"), checks.get("total")) != (
        passed,
        failed,
        len(expected),
    ):
        raise EvidenceError("Phase 23 gate check counts drifted")
    if failed == 0:
        raise EvidenceError("Phase 23 negative decision has no failed gate rows")
    return {"passed": passed, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="docs/phase23_results_manifest.json")
    args = parser.parse_args()
    result = validate_manifest(json.loads(Path(args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 23 representation gate is internally consistent")


if __name__ == "__main__":
    main()
