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
