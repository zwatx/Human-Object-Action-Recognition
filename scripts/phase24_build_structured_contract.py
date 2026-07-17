#!/usr/bin/env python3
"""Build the frozen R5 structured-label contract from development annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)
from har.structured_contract import CONTRACT_ID, validate_contract


ARTIFACT_VERSION = 1
VERB_PREFIXES = (
    ("Put down ", "put_down"),
    ("Catch ", "catch"),
    ("Consult ", "consult"),
    ("Place ", "place"),
    ("Screw ", "screw"),
    ("Take ", "take"),
    ("Turn ", "turn"),
)
META_SEMANTICS = {
    0: ("consult", "sheets", False),
    1: ("turn", "sheets", False),
    2: ("take", "screwdriver", True),
    3: ("put_down", "screwdriver", True),
    4: ("pick", "unknown", False),
    5: ("pick", "unknown", False),
    6: ("take", "measuring_rod", True),
    7: ("put_down", "measuring_rod", True),
    8: ("take", "component", True),
    9: ("put_down", "component", True),
    10: ("assemble", "system", False),
    11: ("take", "subsystem", True),
    12: ("put_down", "subsystem", True),
    13: ("none", "none", False),
}
ELIGIBLE_TUPLES = [2, 3, 6, 7, 8, 9, 11, 12]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(root: Path, path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def field(value, support, learned, scored, provenance):
    return {
        "value": value,
        "support": support,
        "learned": learned,
        "scored": scored,
        "provenance": provenance,
    }


def normalize_object(value: str) -> str:
    value = re.sub(r"\s*\(x2\)\s*", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "unknown"


def parse_fine_label(label: str) -> tuple[str, str, str]:
    match = re.fullmatch(r"\[(OP\d{3})\]\s+(.+)", label)
    if not match:
        raise ValueError(f"invalid operation-qualified label: {label!r}")
    operation, action = match.groups()
    for prefix, verb in VERB_PREFIXES:
        if action.startswith(prefix):
            return operation, verb, action[len(prefix) :]
    raise ValueError(f"unsupported fine-label verb: {label!r}")


def build_contract(root: Path, csv_path: Path, classes_path: Path, specs_path: Path):
    dataframe = pd.read_csv(csv_path)
    development_subjects = set().union(
        FIT_SUBJECTS, CALIBRATION_SUBJECTS, SELECTION_SUBJECTS
    )
