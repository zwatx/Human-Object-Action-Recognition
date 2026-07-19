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
