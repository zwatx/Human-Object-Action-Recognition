#!/usr/bin/env python3
"""Validate the repository-portable Phase 28 HRC usefulness pre-gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import EvidenceError, SHA256_PATTERN, confined_path, sha256_file
from har.evidence_hardening import validate_source_inventory


TOP_LEVEL_KEYS = {
    "artifact_version",
    "experiment",
    "status",
    "decision",
    "roadmap_workstream",
    "source_inventory",
    "protocol",
    "target_taxonomy",
    "evidence",
    "derived_target_policy",
    "gate_checks",
    "usefulness_evaluation_authorized",
    "usefulness_claim_authorized",
}
TARGET_LABELS = ["assist", "wait", "avoid", "no_action"]
PROTECTED_FINAL_SUBJECTS = ["P02", "P05", "P06", "P07"]


def _require_exact_keys(value: object, expected: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise EvidenceError(f"Phase 28 {location} schema drifted")
    return value


def _require_bool(value: object, location: str) -> bool:
    if type(value) is not bool:
        raise EvidenceError(f"Phase 28 {location} must be boolean")
    return value


def validate_manifest(root: Path, manifest: dict) -> dict[str, int | bool]:
    root = Path(root).resolve()
    _require_exact_keys(manifest, TOP_LEVEL_KEYS, "manifest")
    if manifest.get("artifact_version") != 1:
        raise EvidenceError("Phase 28 manifest artifact version drifted")
    if manifest.get("experiment") != "phase28_hrc_usefulness_pregate":
        raise EvidenceError("Phase 28 experiment identifier drifted")
    if manifest.get("roadmap_workstream") != "R9":
        raise EvidenceError("Phase 28 roadmap workstream drifted")
    if (
        manifest.get("status") != "complete_negative_result"
        or manifest.get("decision") != "close_r9_dataset_limitation"
    ):
        raise EvidenceError("Phase 28 status or decision drifted")

    inventory_record = _require_exact_keys(
        manifest["source_inventory"], {"path", "sha256"}, "source inventory record"
    )
    if (
        inventory_record["path"] != "docs/phase28_source_inventory.json"
        or not isinstance(inventory_record["sha256"], str)
        or SHA256_PATTERN.fullmatch(inventory_record["sha256"]) is None
    ):
        raise EvidenceError("Phase 28 source inventory record drifted")
    inventory_path = confined_path(root, inventory_record["path"], kind="file")
    if sha256_file(inventory_path) != inventory_record["sha256"]:
        raise EvidenceError("Phase 28 source inventory bytes drifted")
    validate_source_inventory(root, json.loads(inventory_path.read_text()))

    protocol = _require_exact_keys(
        manifest["protocol"],
        {
            "protocol_id",
            "development_sources_inspected",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
            "protected_final_subjects",
        },
        "protocol",
    )
    if (
        protocol["protocol_id"] != "inhard_subject_dev_v1"
        or _require_bool(
            protocol["development_sources_inspected"],
            "protocol.development_sources_inspected",
        )
        is not True
        or _require_bool(
            protocol["protected_final_arrays_opened"],
            "protocol.protected_final_arrays_opened",
        )
        is not False
        or _require_bool(
            protocol["protected_final_media_opened"],
            "protocol.protected_final_media_opened",
        )
        is not False
        or protocol["protected_final_subjects"] != PROTECTED_FINAL_SUBJECTS
    ):
        raise EvidenceError("Phase 28 protected-final contract drifted")

    taxonomy = _require_exact_keys(
        manifest["target_taxonomy"], {"required_decision_labels"}, "target taxonomy"
    )
    if taxonomy["required_decision_labels"] != TARGET_LABELS:
        raise EvidenceError("Phase 28 decision target taxonomy drifted")

    evidence = _require_exact_keys(
        manifest["evidence"],
        {
            "audit_sources",
            "independent_targets",
            "expert_scenario_spec",
            "same_label_different_decision_pairs",
        },
        "evidence",
    )
    if evidence["audit_sources"] != [
        "summer_intern_research_proposal",
        "inhard_annotation_csv",
        "inhard_structured_contract",
        "phase1_gap_analysis",
        "phase21_result_evidence",
    ]:
        raise EvidenceError("Phase 28 evidence audit sources drifted")

    targets = _require_exact_keys(
        evidence["independent_targets"],
        {
            "exists",
            "source_kind",
            "provenance_independent_of_model_outputs",
            "reviewer_agreement_recorded",
            "labeled_examples",
            "decision_labels_present",
        },
        "independent target evidence",
    )
    targets_exist = _require_bool(targets["exists"], "independent_targets.exists")
    independent = _require_bool(
        targets["provenance_independent_of_model_outputs"],
        "independent_targets.provenance_independent_of_model_outputs",
    )
    target_reviewer_agreement = _require_bool(
        targets["reviewer_agreement_recorded"],
        "independent_targets.reviewer_agreement_recorded",
    )
    if targets["source_kind"] not in {"none", "independent_human_labels"}:
        raise EvidenceError(
            "Phase 28 derived targets cannot satisfy the independent-target gate"
        )
    if (
        type(targets["labeled_examples"]) is not int
        or targets["labeled_examples"] < 0
        or not isinstance(targets["decision_labels_present"], list)
        or any(label not in TARGET_LABELS for label in targets["decision_labels_present"])
        or len(set(targets["decision_labels_present"]))
        != len(targets["decision_labels_present"])
    ):
        raise EvidenceError("Phase 28 independent target counts or labels drifted")
    if targets["source_kind"] == "none" and (
        targets_exist
        or independent
        or target_reviewer_agreement
        or targets["labeled_examples"] != 0
        or targets["decision_labels_present"]
    ):
        raise EvidenceError("Phase 28 absent independent-target evidence is inconsistent")

    scenario = _require_exact_keys(
        evidence["expert_scenario_spec"],
        {
            "exists",
            "frozen",
            "expert_reviewed",
            "reviewer_agreement_recorded",
            "source_artifact",
        },
        "scenario specification evidence",
    )
    scenario_exists = _require_bool(
        scenario["exists"], "expert_scenario_spec.exists"
    )
    scenario_frozen = _require_bool(
        scenario["frozen"], "expert_scenario_spec.frozen"
    )
    scenario_reviewed = _require_bool(
        scenario["expert_reviewed"], "expert_scenario_spec.expert_reviewed"
    )
    reviewer_agreement = _require_bool(
        scenario["reviewer_agreement_recorded"],
        "expert_scenario_spec.reviewer_agreement_recorded",
    )
    if scenario["source_artifact"] is not None and not isinstance(
        scenario["source_artifact"], str
    ):
        raise EvidenceError("Phase 28 scenario source artifact must be a string or null")
    if not scenario_exists and (
        scenario_frozen
        or scenario_reviewed
        or reviewer_agreement
        or scenario["source_artifact"] is not None
    ):
        raise EvidenceError("Phase 28 absent scenario specification is inconsistent")

    pairs = _require_exact_keys(
        evidence["same_label_different_decision_pairs"],
        {"count", "sufficient"},
        "same-label pair evidence",
    )
    if type(pairs["count"]) is not int or pairs["count"] < 0:
        raise EvidenceError("Phase 28 same-label pair count drifted")
    pairs_sufficient = _require_bool(
        pairs["sufficient"], "same_label_different_decision_pairs.sufficient"
    )
    if pairs_sufficient and pairs["count"] == 0:
        raise EvidenceError("Phase 28 empty same-label pairs cannot be sufficient")

    policy = _require_exact_keys(
        manifest["derived_target_policy"],
        {
            "source_kind",
            "allowed_use",
            "may_satisfy_pregate",
            "may_support_usefulness_claim",
        },
        "derived target policy",
    )
    if (
        policy["source_kind"] != "derived_from_evaluated_structured_fields"
        or policy["allowed_use"] != "software_plumbing_only"
        or _require_bool(
            policy["may_satisfy_pregate"],
            "derived_target_policy.may_satisfy_pregate",
        )
        is not False
        or _require_bool(
            policy["may_support_usefulness_claim"],
            "derived_target_policy.may_support_usefulness_claim",
        )
        is not False
    ):
        raise EvidenceError(
            "Phase 28 derived targets are plumbing-only and cannot satisfy the gate"
        )

    independent_target_route = (
        targets_exist
        and independent
        and targets["source_kind"] == "independent_human_labels"
        and targets["labeled_examples"] > 0
        and set(targets["decision_labels_present"]) == set(TARGET_LABELS)
    )
    expert_spec_route = (
        scenario_exists
        and scenario_frozen
        and scenario_reviewed
        and isinstance(scenario["source_artifact"], str)
        and bool(scenario["source_artifact"])
    )
    expected = {
        "independent_targets_or_expert_spec_available": (
            independent_target_route or expert_spec_route
        ),
        "target_provenance_independent_of_model_outputs": (
            independent_target_route or expert_spec_route
        ),
        "reviewer_agreement_on_decision_rule": (
            target_reviewer_agreement or reviewer_agreement
        ),
        "same_label_different_decision_pairs_sufficient": (
            pairs_sufficient and pairs["count"] > 0
        ),
    }
    checks = _require_exact_keys(
        manifest["gate_checks"],
        {*expected, "passed", "failed", "total"},
        "gate checks",
    )
    observed = {key: checks[key] for key in expected}
    if any(type(value) is not bool for value in observed.values()):
        raise EvidenceError("Phase 28 gate checks must be boolean")
    if observed != expected:
        raise EvidenceError("Phase 28 gate rows do not match the recorded evidence")
    passed = sum(expected.values())
    failed = len(expected) - passed
    if (checks["passed"], checks["failed"], checks["total"]) != (
        passed,
        failed,
        len(expected),
    ):
        raise EvidenceError("Phase 28 gate check counts drifted")
    if failed == 0:
        raise EvidenceError("Phase 28 negative decision has no failed pre-gate rows")
    if (
        _require_bool(
            manifest["usefulness_evaluation_authorized"],
            "usefulness_evaluation_authorized",
        )
        is not False
        or _require_bool(
            manifest["usefulness_claim_authorized"],
            "usefulness_claim_authorized",
        )
        is not False
    ):
        raise EvidenceError("Phase 28 usefulness authorization drifted")
    return {"passed": passed, "failed": failed, "pregate_passes": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase28_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = validate_manifest(root, json.loads((root / args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 28 correctly closes R9 as a dataset limitation")


if __name__ == "__main__":
    main()
