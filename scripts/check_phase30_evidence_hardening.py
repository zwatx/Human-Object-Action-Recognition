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
