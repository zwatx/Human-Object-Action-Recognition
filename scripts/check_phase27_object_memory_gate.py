#!/usr/bin/env python3
"""Validate the portable Phase 27 existing-evidence object-memory screen."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from har.evidence import EvidenceError


SUBJECTS = ("P13", "P14")
RECORDINGS = ("P13_R02", "P14_R01", "P14_R02")
ARMS = ("skeleton", "ordered_memory", "segment_shuffle")
IDENTITY_KEYS = {
    "temporal_decoded_bytes_identical",
    "boundary_probability_bytes_identical",
    "boundary_target_bytes_identical",
    "missing_rgb_equals_skeleton",
    "verb_family_immutable",
}
GATE_NAMES = {
    "object_accuracy_both_subjects_at_least_plus_0_05",
    "same_verb_confusion_both_subjects_at_least_minus_0_03",
    "pooled_exact_tuple_f1_at_least_plus_0_02",
    "ordered_beats_shuffle_both_subjects_at_least_plus_0_03",
    "temporal_and_boundary_bytes_identical",
    "missing_rgb_equals_skeleton",
    "verb_family_immutable",
}
SHA256 = re.compile(r"[0-9a-f]{64}")


def _exact(value, keys, location):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise EvidenceError(f"Phase 27 {location} schema drifted")
    return value


def _boolean(value, location):
    if type(value) is not bool:
        raise EvidenceError(f"Phase 27 {location} must be boolean")
    return value


def _finite(value, location, *, unit_interval=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise EvidenceError(f"Phase 27 {location} must be finite")
    value = float(value)
    if unit_interval and not 0.0 <= value <= 1.0:
        raise EvidenceError(f"Phase 27 {location} must be between zero and one")
    return value


def _sha(value, location):
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise EvidenceError(f"Phase 27 {location} is not a SHA-256 digest")


def _metric_row(row, location):
    row = _exact(
        row,
        {
            "eligible_updates",
            "correct_verb_updates",
            "object_accuracy_given_correct_verb",
            "same_verb_object_confusion",
            "exact_tuple_accuracy",
            "exact_tuple_macro_f1",
        },
        location,
    )
    eligible, correct = row["eligible_updates"], row["correct_verb_updates"]
    if (
        type(eligible) is not int
        or type(correct) is not int
        or eligible <= 0
        or correct <= 0
        or correct > eligible
    ):
        raise EvidenceError(f"Phase 27 {location} support counts drifted")
    accuracy = _finite(
        row["object_accuracy_given_correct_verb"],
        f"{location}.object_accuracy_given_correct_verb",
        unit_interval=True,
    )
    confusion = _finite(
        row["same_verb_object_confusion"],
        f"{location}.same_verb_object_confusion",
        unit_interval=True,
    )
    if not math.isclose(confusion, 1.0 - accuracy, abs_tol=1e-12):
        raise EvidenceError(f"Phase 27 {location} object metrics are inconsistent")
    _finite(
        row["exact_tuple_accuracy"],
        f"{location}.exact_tuple_accuracy",
        unit_interval=True,
