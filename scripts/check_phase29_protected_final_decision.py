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
