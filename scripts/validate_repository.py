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
from check_phase24_contract import validate_manifest as validate_phase24_manifest
from check_phase25_manifest import validate_manifest as validate_phase25_manifest
from check_phase26_structured_state import validate_manifest as validate_phase26_manifest
from check_phase27_object_memory_gate import validate_manifest as validate_phase27_manifest
from check_phase28_usefulness_pregate import validate_manifest as validate_phase28_manifest
from check_phase29_protected_final_decision import validate_manifest as validate_phase29_manifest
from check_phase30_evidence_hardening import validate_manifest as validate_phase30_manifest
from check_phase31_manifest import validate_manifest as validate_phase31_manifest
from check_phase38_manifest import (
    PARTICIPANT_MEDIA,
    participant_media_present,
    validate_manifest as validate_phase38_manifest,
)
from har.evidence import EvidenceError, confined_path


STATUSES = {"complete_promoted", "complete_not_promoted", "planned"}
GATE_STATUSES = {"passed", "failed", "registered"}


def validate_experiment_index(
    root: Path, index: dict, *, absent_local_media: frozenset[str] = frozenset()
) -> dict[str, int]:
    if index.get("artifact_version") != 1:
        raise EvidenceError("experiment index artifact version drifted")
    experiments = index.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise EvidenceError("experiment index must contain experiments")
    ids = set()
    portable_files = 0
    local_media_skipped = 0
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
            if value in absent_local_media:
                local_media_skipped += 1
                continue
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
    return {
        "experiments": len(experiments),
        "portable_files": portable_files,
        "local_media_not_in_checkout": local_media_skipped,
    }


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
    phase24_path = root / "docs/phase24_results_manifest.json"
    phase24 = json.loads(phase24_path.read_text())
    phase25_path = root / "docs/phase25_results_manifest.json"
    phase25 = json.loads(phase25_path.read_text())
    phase26 = json.loads((root / "docs/phase26_results_manifest.json").read_text())
    phase27_path = root / "docs/phase27_results_manifest.json"
    phase27 = json.loads(phase27_path.read_text())
    phase28_path = root / "docs/phase28_results_manifest.json"
    phase28 = json.loads(phase28_path.read_text())
    phase29 = json.loads((root / "docs/phase29_results_manifest.json").read_text())
    phase30 = json.loads((root / "docs/phase30_results_manifest.json").read_text())
    phase31 = json.loads((root / "docs/phase31_results_manifest.json").read_text())
    phase38 = json.loads((root / "docs/phase38_results_manifest.json").read_text())
    media_present = participant_media_present(root)
    absent_media = frozenset() if media_present else frozenset({PARTICIPANT_MEDIA})
    contract_path = root / "docs/inhard_structured_contract_v1.json"
    result = {
        "experiment_index": validate_experiment_index(
            root, index, absent_local_media=absent_media
        ),
        "phase16": validate_phase16_manifest(phase16),
        "phase21": validate_phase21_manifest(phase21),
        "phase22": validate_phase22_manifest(phase22),
        "phase23": validate_phase23_manifest(phase23),
        "phase24": validate_phase24_manifest(root, phase24, contract_path),
        "phase25": validate_phase25_manifest(phase25),
        "phase26": validate_phase26_manifest(root, phase26),
        "phase27": validate_phase27_manifest(phase27),
        "phase28": validate_phase28_manifest(root, phase28),
        "phase29": validate_phase29_manifest(
            root,
            phase29,
            phase24_path=phase24_path,
            contract_path=contract_path,
            phase25_path=phase25_path,
            phase27_path=phase27_path,
            phase28_path=phase28_path,
        ),
        "phase30": validate_phase30_manifest(root, phase30),
        "phase31": validate_phase31_manifest(root, phase31),
        "phase38": validate_phase38_manifest(
            root, phase38, require_participant_media=media_present
        ),
    }
    run_portable_checker(root, "check_paper_results.py")
    run_portable_checker(root, "check_phase15_gate.py")
    print(json.dumps(result, indent=2))
    print("PASS: repository-portable HAR evidence")


if __name__ == "__main__":
    main()
