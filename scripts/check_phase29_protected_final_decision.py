#!/usr/bin/env python3
"""Validate the Phase 29 protected-final closeout decision."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from har.evidence import EvidenceError, sha256_file
from check_phase24_contract import validate_manifest as validate_phase24
from check_phase25_manifest import validate_manifest as validate_phase25
from check_phase27_object_memory_gate import validate_manifest as validate_phase27
from check_phase28_usefulness_pregate import validate_manifest as validate_phase28


WORKSTREAMS = ("R6", "R8", "R9")
PROTECTED_FINAL_SUBJECTS = ["P02", "P05", "P06", "P07"]
SHA256 = re.compile(r"[0-9a-f]{64}")


def _exact(value: object, keys: set[str] | tuple[str, ...], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise EvidenceError(f"Phase 29 {location} schema drifted")
    return value


def _boolean(value: object, location: str) -> bool:
    if type(value) is not bool:
        raise EvidenceError(f"Phase 29 {location} must be boolean")
    return value


def _counts(value: object, expected: tuple[int, int, int], location: str) -> dict:
    value = _exact(value, {"passed", "failed", "total"}, location)
    if any(type(value[name]) is not int for name in ("passed", "failed", "total")):
        raise EvidenceError(f"Phase 29 {location} counts must be integers")
    if (value["passed"], value["failed"], value["total"]) != expected:
        raise EvidenceError(f"Phase 29 {location} counts drifted")
    if value["passed"] + value["failed"] != value["total"]:
        raise EvidenceError(f"Phase 29 {location} counts are inconsistent")
    return value


def _source(
    value: object,
    *,
    root: Path,
    expected_path: str,
    expected_file: Path,
    location: str,
) -> dict:
    value = _exact(value, {"manifest_path", "manifest_sha256"}, location)
    digest = value["manifest_sha256"]
    if value["manifest_path"] != expected_path:
        raise EvidenceError(f"Phase 29 {location} path drifted")
    if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
        raise EvidenceError(f"Phase 29 {location} hash is not SHA-256")
    if expected_file.resolve() != (root / expected_path).resolve():
        raise EvidenceError(f"Phase 29 {location} is not repository-portable")
    if digest != sha256_file(expected_file):
        raise EvidenceError(f"Phase 29 {location} bytes drifted")
    return value


def validate_manifest(
    root: Path,
    manifest: dict,
    *,
    phase24_path: Path,
    contract_path: Path,
    phase25_path: Path,
    phase27_path: Path,
    phase28_path: Path,
) -> dict[str, int | bool | str]:
    """Validate upstream evidence and recompute the final-access decision."""

    root = root.resolve()
    manifest = _exact(
        manifest,
        {
            "artifact_version",
            "phase",
            "experiment",
            "status",
            "decision",
            "foundation",
            "workstream_outcomes",
            "precondition_gate",
            "protected_final",
            "closeout_interpretation",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["phase"] != 29
        or manifest["experiment"] != "phase29_protected_final_decision"
    ):
        raise EvidenceError("Phase 29 artifact identity drifted")

    phase24_manifest = json.loads(phase24_path.read_text())
    validate_phase24(root, phase24_manifest, contract_path)
    foundation = _exact(
        manifest["foundation"],
        {"source", "decision", "contract_frozen"},
        "foundation",
    )
    _source(
        foundation["source"],
        root=root,
        expected_path="docs/phase24_results_manifest.json",
        expected_file=phase24_path,
        location="foundation source",
    )
    if (
        foundation["decision"] != phase24_manifest["decision"]
        or phase24_manifest["decision"] != "open_r6_progress_baselines"
        or _boolean(foundation["contract_frozen"], "foundation.contract_frozen")
        is not True
    ):
        raise EvidenceError("Phase 29 frozen foundation evidence drifted")

    phase25_manifest = json.loads(phase25_path.read_text())
    phase25_result = validate_phase25(phase25_manifest)
    phase27_manifest = json.loads(phase27_path.read_text())
    phase27_result = validate_phase27(phase27_manifest)
    phase28_manifest = json.loads(phase28_path.read_text())
    phase28_result = validate_phase28(root, phase28_manifest)

    outcomes = _exact(manifest["workstream_outcomes"], WORKSTREAMS, "outcomes")
    r6 = _exact(
        outcomes["R6"],
        {
            "source",
            "phase",
            "decision",
            "gate_checks",
            "frozen_identity",
            "passed",
        },
        "R6 outcome",
    )
    _source(
        r6["source"],
        root=root,
        expected_path="docs/phase25_results_manifest.json",
        expected_file=phase25_path,
        location="R6 source",
    )
    r6_counts = (
        phase25_result["passed"],
        phase25_result["failed"],
        phase25_manifest["gate_checks"]["total"],
    )
    _counts(r6["gate_checks"], r6_counts, "R6 gate checks")
    r6_identity = _exact(
        r6["frozen_identity"],
        {"class_probabilities_identical", "boundary_probabilities_identical"},
        "R6 frozen identity",
    )
    if (
        r6["phase"] != 25
        or r6["decision"] != phase25_manifest["decision"]
        or r6["decision"] != "stop_causal_progress"
        or r6["gate_checks"] != phase25_manifest["gate_checks"]
        or r6_identity != phase25_manifest["frozen_identity"]
        or any(
            _boolean(value, f"R6.frozen_identity.{name}") is not True
            for name, value in r6_identity.items()
        )
        or _boolean(r6["passed"], "R6.passed")
        is not phase25_result["gate_passes"]
        or r6["passed"] is not False
    ):
        raise EvidenceError("Phase 29 tracked Phase 25 outcome drifted")

    expected_external = {
        "R8": (
            27,
            "docs/phase27_results_manifest.json",
            phase27_path,
            phase27_manifest,
            phase27_result,
            "stop_object_memory_at_existing_evidence_screen",
            (3, 4, 7),
        ),
        "R9": (
            28,
            "docs/phase28_results_manifest.json",
            phase28_path,
            phase28_manifest,
            phase28_result,
            "close_r9_dataset_limitation",
            (0, 4, 4),
        ),
    }
    for workstream, (
        phase,
        path,
        file_path,
        upstream,
        result,
        decision,
        counts,
    ) in expected_external.items():
        row = _exact(
            outcomes[workstream],
            {"source", "phase", "decision", "gate_checks", "passed"},
            f"{workstream} outcome",
        )
        _source(
            row["source"],
            root=root,
            expected_path=path,
            expected_file=file_path,
            location=f"{workstream} source",
        )
        _counts(row["gate_checks"], counts, f"{workstream} gate checks")
        if (
            row["phase"] != phase
            or row["decision"] != upstream["decision"]
            or row["decision"] != decision
            or row["gate_checks"] != {
                "passed": result["passed"],
                "failed": result["failed"],
                "total": counts[2],
            }
            or _boolean(row["passed"], f"{workstream}.passed") is not False
        ):
            raise EvidenceError(f"Phase 29 {workstream} outcome drifted")

    derived_outcomes = {
        workstream: bool(outcomes[workstream]["passed"])
        for workstream in WORKSTREAMS
    }
    all_passed = all(derived_outcomes.values())
    gate = _exact(
        manifest["precondition_gate"],
        {
            "required_workstreams",
            "outcomes",
            "all_passed",
            "passed",
            "failed",
            "total",
        },
        "precondition gate",
    )
    passed = sum(derived_outcomes.values())
    failed = len(derived_outcomes) - passed
    if (
        gate["required_workstreams"] != list(WORKSTREAMS)
        or gate["outcomes"] != derived_outcomes
        or _boolean(gate["all_passed"], "precondition_gate.all_passed")
        is not all_passed
        or (gate["passed"], gate["failed"], gate["total"])
        != (passed, failed, len(derived_outcomes))
    ):
        raise EvidenceError("Phase 29 protected-final precondition gate drifted")

    protected = _exact(
        manifest["protected_final"],
        {
            "subjects",
            "evaluation_authorized",
            "arrays_opened",
            "media_opened",
            "final_evaluation_run",
            "post_final_tuning_performed",
        },
        "protected final",
    )
    if protected["subjects"] != PROTECTED_FINAL_SUBJECTS:
        raise EvidenceError("Phase 29 protected-final subject list drifted")
    access_claims = (
        "evaluation_authorized",
        "arrays_opened",
        "media_opened",
        "final_evaluation_run",
        "post_final_tuning_performed",
    )
    if any(
        _boolean(protected[name], f"protected_final.{name}") is not False
        for name in access_claims
    ):
        raise EvidenceError(
            "Phase 29 failed preconditions cannot authorize protected-final access"
        )

    interpretation = _exact(
        manifest["closeout_interpretation"],
        {"classification", "missing_execution", "reason"},
        "closeout interpretation",
    )
    if (
        all_passed
        or failed == 0
        or manifest["status"] != "complete_gated_closeout"
        or manifest["decision"] != "close_without_protected_final_evaluation"
        or interpretation["classification"] != "correct_gated_closeout"
        or _boolean(
            interpretation["missing_execution"],
            "closeout_interpretation.missing_execution",
        )
        is not False
        or interpretation["reason"] != "required_development_preconditions_failed"
    ):
        raise EvidenceError("Phase 29 closeout decision drifted")
    return {
        "passed": passed,
        "failed": failed,
        "protected_final_authorized": False,
        "decision": manifest["decision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase29_results_manifest.json")
    parser.add_argument("--phase24", default="docs/phase24_results_manifest.json")
    parser.add_argument("--contract", default="docs/inhard_structured_contract_v1.json")
    parser.add_argument("--phase25", default="docs/phase25_results_manifest.json")
    parser.add_argument("--phase27", default="docs/phase27_results_manifest.json")
    parser.add_argument("--phase28", default="docs/phase28_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = validate_manifest(
        root,
        json.loads((root / args.manifest).read_text()),
        phase24_path=root / args.phase24,
        contract_path=root / args.contract,
        phase25_path=root / args.phase25,
        phase27_path=root / args.phase27,
        phase28_path=root / args.phase28,
    )
    print(json.dumps(result, indent=2))
    print("PASS: Phase 29 correctly closes without protected-final evaluation")


if __name__ == "__main__":
    main()
