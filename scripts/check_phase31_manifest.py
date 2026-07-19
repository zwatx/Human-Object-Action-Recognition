#!/usr/bin/env python3
"""Recompute the portable Phase 31 residual-life decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import EvidenceError, validate_artifact_records


SUBJECTS = {"P13", "P14"}
GATE_NAMES = {
    "clock_progress",
    "clock_remaining",
    "boundary_progress",
    "boundary_remaining",
    "monotonic",
    "interval_80",
}


def _exact(value: object, keys: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise EvidenceError(f"Phase 31 {location} schema drifted")
    return value


def validate_manifest(root: Path, manifest: dict) -> dict[str, int | str | bool]:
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
            "registered_candidate",
            "internal_holdout",
            "gate_thresholds",
            "subjects",
            "gate_checks",
            "frozen_identity",
            "inputs",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["phase"] != 31
        or manifest["experiment"] != "phase31_boundary_conditioned_residual_life"
        or manifest["status"] != "complete_not_promoted"
        or manifest["decision"] != "stop_at_calibration"
    ):
        raise EvidenceError("Phase 31 identity or decision drifted")

    protocol = _exact(
        manifest["protocol"],
        {
            "protocol_id",
            "fit_subjects",
            "internal_holdout_subjects",
            "calibration_subjects",
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
        },
        "protocol",
    )
    if (
        protocol["protocol_id"] != "inhard_subject_dev_v1"
        or set(protocol["internal_holdout_subjects"]) != {"P11", "P12"}
        or set(protocol["calibration_subjects"]) != SUBJECTS
        or any(
            type(protocol[name]) is not bool or protocol[name]
            for name in (
                "selection_arrays_opened",
                "protected_final_arrays_opened",
                "protected_final_media_opened",
            )
        )
    ):
        raise EvidenceError("Phase 31 split isolation drifted")

    candidate = _exact(
        manifest["registered_candidate"],
        {"name", "boundary_bins", "min_support", "fallback", "background_output"},
        "candidate",
    )
    if candidate != {
        "name": "boundary_conditioned_residual_life_table",
        "boundary_bins": 2,
        "min_support": 10,
        "fallback": ["class_age_boundary", "class_age", "age", "global"],
        "background_output": "zero",
    }:
        raise EvidenceError("Phase 31 registered candidate drifted")
