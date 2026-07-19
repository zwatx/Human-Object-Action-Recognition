#!/usr/bin/env python3
"""Validate Phase 30 source provenance and visible narrative claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from check_phase28_usefulness_pregate import validate_manifest as validate_phase28
from check_phase29_protected_final_decision import validate_manifest as validate_phase29
from har.evidence import EvidenceError, validate_artifact_records
from har.evidence_hardening import validate_narrative_claims, validate_source_inventory


INPUT_PATHS = [
    "docs/phase24_results_manifest.json",
    "docs/phase25_results_manifest.json",
    "docs/phase26_results_manifest.json",
    "docs/phase27_results_manifest.json",
    "docs/phase28_results_manifest.json",
    "docs/phase29_results_manifest.json",
    "docs/phase28_source_inventory.json",
    "docs/phase30_narrative_claims_v1.json",
]
UPSTREAM_DECISIONS = {
    "phase24": "open_r6_progress_baselines",
    "phase25": "stop_causal_progress",
    "phase26": "stop_r7_diagnostic_only",
    "phase27": "stop_object_memory_at_existing_evidence_screen",
    "phase28": "close_r9_dataset_limitation",
    "phase29": "close_without_protected_final_evaluation",
}


def _exact(value: object, keys: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise EvidenceError(f"Phase 30 {location} schema drifted")
    return value


def validate_manifest(root: Path, manifest: dict) -> dict[str, int | bool | str]:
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
            "inputs",
            "upstream_decisions",
            "gate_checks",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["phase"] != 30
        or manifest["experiment"] != "phase30_evidence_hardening"
        or manifest["status"] != "complete_evidence_hardening"
        or manifest["decision"] != "retain_gated_closeout_with_hardened_evidence"
    ):
        raise EvidenceError("Phase 30 identity or decision drifted")

    protocol = _exact(
        manifest["protocol"],
        {
            "protocol_id",
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
        },
        "protocol",
    )
    if (
        protocol["protocol_id"] != "inhard_subject_dev_v1"
        or any(type(value) is not bool or value for key, value in protocol.items() if key != "protocol_id")
    ):
        raise EvidenceError("Phase 30 protocol isolation drifted")

    records = manifest["inputs"]
    if not isinstance(records, list) or [record.get("path") for record in records] != INPUT_PATHS:
        raise EvidenceError("Phase 30 input set or order drifted")
    validate_artifact_records(root, records)

    loaded = {
        f"phase{phase}": json.loads((root / f"docs/phase{phase}_results_manifest.json").read_text())
        for phase in range(24, 30)
    }
    if manifest["upstream_decisions"] != UPSTREAM_DECISIONS or {
        name: value.get("decision") for name, value in loaded.items()
    } != UPSTREAM_DECISIONS:
        raise EvidenceError("Phase 30 upstream decision drifted")

    inventory_result = validate_source_inventory(
        root, json.loads((root / "docs/phase28_source_inventory.json").read_text())
    )
    narrative_result = validate_narrative_claims(
        root, json.loads((root / "docs/phase30_narrative_claims_v1.json").read_text())
    )
    phase28_result = validate_phase28(root, loaded["phase28"])
    phase29_result = validate_phase29(
        root,
        loaded["phase29"],
        phase24_path=root / "docs/phase24_results_manifest.json",
        contract_path=root / "docs/inhard_structured_contract_v1.json",
        phase25_path=root / "docs/phase25_results_manifest.json",
        phase27_path=root / "docs/phase27_results_manifest.json",
        phase28_path=root / "docs/phase28_results_manifest.json",
    )
    expected_checks = {
        "source_inventory_bound": inventory_result["proposal_receipt_bound"] is True,
        "narrative_claims_recompute": narrative_result["documents"] == 6,
        "phase28_pregate_unchanged": phase28_result["pregate_passes"] is False,
        "phase29_closeout_unchanged": (
            phase29_result["protected_final_authorized"] is False
            and phase29_result["decision"] == UPSTREAM_DECISIONS["phase29"]
        ),
    }
    checks = _exact(
        manifest["gate_checks"],
        {*expected_checks, "passed", "failed", "total"},
        "gate checks",
    )
    if any(type(checks[name]) is not bool for name in expected_checks):
        raise EvidenceError("Phase 30 gate rows must be boolean")
    if {name: checks[name] for name in expected_checks} != expected_checks:
        raise EvidenceError("Phase 30 gate rows drifted")
    passed = sum(expected_checks.values())
    failed = len(expected_checks) - passed
    if (checks["passed"], checks["failed"], checks["total"]) != (passed, failed, len(expected_checks)):
        raise EvidenceError("Phase 30 gate counts drifted")
    if failed:
        raise EvidenceError("Phase 30 evidence hardening is incomplete")
    return {
        "sources": inventory_result["sources"],
        "narrative_claims": narrative_result["claims"],
        "passed": passed,
        "protected_final_opened": False,
        "decision": manifest["decision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase30_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = validate_manifest(root, json.loads((root / args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 30 binds the audit sources and visible narrative claims")


if __name__ == "__main__":
    main()
