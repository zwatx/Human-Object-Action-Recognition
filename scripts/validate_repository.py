#!/usr/bin/env python3
"""Validate every repository-portable HAR evidence package from a fresh clone."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from check_phase16_manifest import validate_manifest as validate_phase16_manifest
from check_phase23_gate import validate_manifest as validate_phase23_manifest
from har.evidence import EvidenceError, confined_path


STATUSES = {"complete_promoted", "complete_not_promoted", "planned"}
GATE_STATUSES = {"passed", "failed", "registered"}


def validate_experiment_index(root: Path, index: dict) -> dict[str, int]:
    if index.get("artifact_version") != 1:
        raise EvidenceError("experiment index artifact version drifted")
    experiments = index.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise EvidenceError("experiment index must contain experiments")
    ids = set()
    portable_files = 0
    for experiment in experiments:
        expected = {
            "id",
            "status",
            "commands",
            "inputs",
            "outputs",
            "portable_evidence",
            "reference_metrics",
            "gate",
        }
        if not isinstance(experiment, dict) or set(experiment) != expected:
            raise EvidenceError("experiment index entry fields drifted")
        experiment_id = experiment["id"]
        if not isinstance(experiment_id, str) or not experiment_id or experiment_id in ids:
            raise EvidenceError(f"duplicate or invalid experiment id: {experiment_id!r}")
        ids.add(experiment_id)
        if experiment["status"] not in STATUSES:
            raise EvidenceError(f"{experiment_id}: invalid status")
        if not isinstance(experiment["commands"], list) or not all(
            isinstance(command, str) and command for command in experiment["commands"]
        ):
            raise EvidenceError(f"{experiment_id}: commands must be non-empty strings")
        for field in ("inputs", "outputs"):
            if not isinstance(experiment[field], list) or not experiment[field]:
                raise EvidenceError(f"{experiment_id}: {field} must be non-empty")
            for value in experiment[field]:
                if "{" in value:
                    value = value.replace("{seed}", "0")
                confined_path(root, value, must_exist=False)
        if not isinstance(experiment["portable_evidence"], list) or not experiment["portable_evidence"]:
            raise EvidenceError(f"{experiment_id}: portable evidence is missing")
        for value in experiment["portable_evidence"]:
            confined_path(root, value, kind="file")
            portable_files += 1
        metrics = experiment["reference_metrics"]
        if not isinstance(metrics, dict) or not metrics:
            raise EvidenceError(f"{experiment_id}: reference metrics are missing")
        for name, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise EvidenceError(f"{experiment_id}: reference metric {name} is invalid")
        gate = experiment["gate"]
        if (
            not isinstance(gate, dict)
            or set(gate) != {"status", "decision"}
            or gate["status"] not in GATE_STATUSES
            or not isinstance(gate["decision"], str)
            or not gate["decision"]
        ):
            raise EvidenceError(f"{experiment_id}: gate contract drifted")
    return {"experiments": len(experiments), "portable_files": portable_files}


def validate_phase21_manifest(manifest: dict) -> dict[str, int]:
    if manifest.get("artifact_version") != 1:
        raise EvidenceError("Phase 21 manifest artifact version drifted")
    if manifest.get("status") != "complete_negative_result" or manifest.get("decision") != "stop_rgb_branch_no_fusion":
        raise EvidenceError("Phase 21 status or decision drifted")
    if manifest.get("protected_final_arrays_opened") is not False:
        raise EvidenceError("Phase 21 protected-final contract drifted")
    checks = manifest.get("gate_checks", {})
    boolean_checks = [value for key, value in checks.items() if key not in {"passed", "failed", "total"}]
    if not boolean_checks or not all(isinstance(value, bool) for value in boolean_checks):
        raise EvidenceError("Phase 21 gate checks are not boolean evidence")
    passed = sum(boolean_checks)
    failed = len(boolean_checks) - passed
    if (checks.get("passed"), checks.get("failed"), checks.get("total")) != (passed, failed, len(boolean_checks)):
        raise EvidenceError("Phase 21 gate check counts drifted")
    if failed == 0:
        raise EvidenceError("Phase 21 negative decision has no failed gate rows")
    return {"passed": passed, "failed": failed}


def validate_phase22_manifest(manifest: dict) -> dict[str, int]:
    if manifest.get("artifact_version") != 1:
        raise EvidenceError("Phase 22 manifest artifact version drifted")
    if (
        manifest.get("status") != "complete_negative_result"
        or manifest.get("decision") != "stop_adaptive_cadence"
    ):
        raise EvidenceError("Phase 22 status or decision drifted")
    protocol = manifest.get("protocol", {})
    if protocol.get("protected_final_opened") is not False:
        raise EvidenceError("Phase 22 protected-final contract drifted")
    if protocol.get("selection_claimed_once_per_seed") is not True:
        raise EvidenceError("Phase 22 one-shot selection contract drifted")
    checks = manifest.get("gate_checks", {})
    boolean_checks = [
        value
        for key, value in checks.items()
        if key not in {"passed", "failed", "total"}
    ]
    if len(boolean_checks) != 6 or not all(
        isinstance(value, bool) for value in boolean_checks
    ):
        raise EvidenceError("Phase 22 gate checks are not six boolean rows")
    passed = sum(boolean_checks)
    failed = len(boolean_checks) - passed
    if (checks.get("passed"), checks.get("failed"), checks.get("total")) != (
        passed,
        failed,
        len(boolean_checks),
    ):
        raise EvidenceError("Phase 22 gate check counts drifted")
    if failed == 0:
        raise EvidenceError("Phase 22 negative decision has no failed gate rows")
    return {"passed": passed, "failed": failed}


def run_portable_checker(root: Path, script: str) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root / "scripts")))
    subprocess.run(
        [sys.executable, str(root / "scripts" / script)],
        cwd=root,
        env=environment,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = Path(args.root).resolve()
    index = json.loads((root / "docs/experiment_index.json").read_text())
    phase16 = json.loads((root / "docs/phase16_results_manifest.json").read_text())
    phase21 = json.loads((root / "docs/phase21_results_manifest.json").read_text())
    phase22 = json.loads((root / "docs/phase22_results_manifest.json").read_text())
    phase23 = json.loads((root / "docs/phase23_results_manifest.json").read_text())
    result = {
        "experiment_index": validate_experiment_index(root, index),
        "phase16": validate_phase16_manifest(phase16),
        "phase21": validate_phase21_manifest(phase21),
        "phase22": validate_phase22_manifest(phase22),
        "phase23": validate_phase23_manifest(phase23),
    }
    run_portable_checker(root, "check_paper_results.py")
    run_portable_checker(root, "check_phase15_gate.py")
    print(json.dumps(result, indent=2))
    print("PASS: repository-portable HAR evidence")


if __name__ == "__main__":
    main()
