"""Portable source-inventory and narrative-claim validation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from har.evidence import EvidenceError, SHA256_PATTERN, confined_path, sha256_file


PROPOSAL_RECEIPT = {
    "basename": "Summer Intern Research Proposal.docx",
    "bytes": 643714,
    "sha256": "a363ca7f82dba85d5560ed03dfbf0b7ac8e30693c9b93525e5d6aa6211b7dee5",
    "rendered_pages": 6,
}
INHARD_ANNOTATION_RECEIPT = {
    "basename": "InHARD.csv",
    "bytes": 532595,
    "sha256": "9f224645ef176f912b8be2c7e0a4d5f6c3768d3f07e5151015300e4877fc0b6e",
    "schema_fields": [
        "Action_end_bvh_frame",
        "Action_end_rgb_frame",
        "Action_end_rgb_sec",
        "Action_label",
        "Action_start_bvh_frame",
        "Action_start_rgb_frame",
        "Action_start_rgb_sec",
        "Duration_sec",
        "File",
        "Meta_action_class_number",
        "Meta_action_label",
        "Operation",
        "Recurrence",
        "Subject",
    ],
}
TARGET_LABELS = ["assist", "wait", "avoid", "no_action"]
SOURCE_IDS = [
    "summer_intern_research_proposal",
    "inhard_annotation_csv",
    "inhard_structured_contract",
    "phase1_gap_analysis",
    "phase21_result_evidence",
]
DOCUMENT_MANIFESTS = {
    f"docs/phase{phase}_results.md": f"docs/phase{phase}_results_manifest.json"
    for phase in range(24, 30)
}
CLAIM_ID = re.compile(r"phase(?:2[4-9])-[a-z0-9-]+")
FORMATTERS = {"string", "integer", "fixed3", "fixed6"}


def _exact(value: object, keys: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise EvidenceError(f"{location} schema drifted")
    return value


def validate_source_inventory(root: Path, inventory: dict) -> dict[str, int | bool]:
    """Validate the exact sources behind the Phase 28 absence conclusion."""

    root = Path(root).resolve()
    _exact(
        inventory,
        {"artifact_version", "phase", "audit_id", "target_taxonomy", "sources", "conclusion"},
        "Phase 28 source inventory",
    )
    if (
        inventory["artifact_version"] != 1
        or inventory["phase"] != 28
        or inventory["audit_id"] != "phase28_independent_hrc_target_audit_v1"
        or inventory["target_taxonomy"] != TARGET_LABELS
    ):
        raise EvidenceError("Phase 28 source inventory identity drifted")

    sources = inventory["sources"]
    if not isinstance(sources, list) or [row.get("id") for row in sources] != SOURCE_IDS:
        raise EvidenceError("Phase 28 source inventory set or order drifted")

    proposal = _exact(
        sources[0],
        {"id", "kind", "receipt", "role", "decision_examples_mentioned", "independent_labeled_examples", "frozen_expert_scenario_spec", "reviewer_agreement_recorded"},
        "Phase 28 proposal source",
    )
    receipt = _exact(
        proposal["receipt"],
        {"basename", "bytes", "sha256", "rendered_pages"},
        "Phase 28 proposal receipt",
    )
    if receipt != PROPOSAL_RECEIPT:
        raise EvidenceError("Phase 28 registered proposal receipt drifted")
    if (
        proposal["kind"] != "external_docx_receipt"
        or proposal["role"] != "motivation_only"
        or proposal["decision_examples_mentioned"] != ["assist", "wait", "avoid"]
        or proposal["independent_labeled_examples"] != 0
        or proposal["frozen_expert_scenario_spec"] is not False
        or proposal["reviewer_agreement_recorded"] is not False
    ):
        raise EvidenceError("Phase 28 proposal interpretation drifted")

    annotations = _exact(
        sources[1],
        {
            "id",
            "kind",
            "receipt",
            "role",
            "decision_target_fields",
            "independent_labeled_examples",
            "reviewer_agreement_recorded",
        },
        "Phase 28 InHARD annotation source",
    )
    annotation_receipt = _exact(
        annotations["receipt"],
        {"basename", "bytes", "sha256", "schema_fields"},
        "Phase 28 InHARD annotation receipt",
    )
    if annotation_receipt != INHARD_ANNOTATION_RECEIPT:
        raise EvidenceError("Phase 28 registered InHARD annotation receipt drifted")
    if (
        annotations["kind"] != "external_source_receipt"
        or annotations["role"] != "raw_annotation_schema"
        or annotations["decision_target_fields"] != []
        or annotations["independent_labeled_examples"] != 0
        or annotations["reviewer_agreement_recorded"] is not False
    ):
        raise EvidenceError("Phase 28 InHARD annotation interpretation drifted")

    expected_roles = {
        "inhard_structured_contract": "annotation_schema",
        "phase1_gap_analysis": "research_analysis",
        "phase21_result_evidence": "recognition_experiment_evidence",
    }
    for row in sources[2:]:
        row = _exact(
            row,
            {"id", "kind", "path", "bytes", "sha256", "role", "decision_target_fields", "independent_labeled_examples", "reviewer_agreement_recorded"},
            "Phase 28 repository source",
        )
        source_id = row["id"]
        if row["kind"] != "repository_file" or row["role"] != expected_roles[source_id]:
            raise EvidenceError(f"Phase 28 source role drifted for {source_id}")
        if (
            row["decision_target_fields"] != []
            or row["independent_labeled_examples"] != 0
            or row["reviewer_agreement_recorded"] is not False
        ):
            raise EvidenceError(f"Phase 28 unsupported target evidence claimed by {source_id}")
        if (
            isinstance(row["bytes"], bool)
            or not isinstance(row["bytes"], int)
            or row["bytes"] <= 0
            or not isinstance(row["sha256"], str)
            or SHA256_PATTERN.fullmatch(row["sha256"]) is None
        ):
            raise EvidenceError(f"Phase 28 invalid source receipt for {source_id}")
        path = confined_path(root, row["path"], kind="file")
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise EvidenceError(f"Phase 28 source bytes drifted for {source_id}")

    conclusion = _exact(
        inventory["conclusion"],
        {
            "independent_target_artifact_found",
            "frozen_expert_scenario_spec_found",
            "reviewer_agreement_found",
            "same_label_different_decision_pairs",
            "pregate_can_open",
        },
        "Phase 28 source inventory conclusion",
    )
    if conclusion != {
        "independent_target_artifact_found": False,
        "frozen_expert_scenario_spec_found": False,
        "reviewer_agreement_found": False,
        "same_label_different_decision_pairs": 0,
        "pregate_can_open": False,
    }:
        raise EvidenceError("Phase 28 source inventory conclusion drifted")
    return {"sources": len(sources), "proposal_receipt_bound": True}


def _resolve_pointer(value: Any, pointer: str) -> Any:
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise EvidenceError(f"invalid narrative JSON pointer: {pointer!r}")
    current = value
    for raw in pointer[1:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(current, dict) or key not in current:
            raise EvidenceError(f"narrative JSON pointer does not resolve: {pointer}")
        current = current[key]
    return current


