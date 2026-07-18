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
    )
    _finite(
        row["exact_tuple_macro_f1"],
        f"{location}.exact_tuple_macro_f1",
        unit_interval=True,
    )
    return row


def _metrics(value):
    value = _exact(value, ARMS, "metrics")
    for arm in ARMS:
        report = _exact(value[arm], {"pooled", "by_subject"}, f"metrics.{arm}")
        pooled = _metric_row(report["pooled"], f"metrics.{arm}.pooled")
        by_subject = _exact(
            report["by_subject"], SUBJECTS, f"metrics.{arm}.by_subject"
        )
        rows = [
            _metric_row(by_subject[subject], f"metrics.{arm}.by_subject.{subject}")
            for subject in SUBJECTS
        ]
        if pooled["eligible_updates"] != sum(row["eligible_updates"] for row in rows):
            raise EvidenceError(f"Phase 27 {arm} pooled eligible count drifted")
        if pooled["correct_verb_updates"] != sum(
            row["correct_verb_updates"] for row in rows
        ):
            raise EvidenceError(f"Phase 27 {arm} pooled correct-verb count drifted")
    return value


def _recompute_deltas(metrics):
    rows = {}
    for subject in SUBJECTS:
        baseline = metrics["skeleton"]["by_subject"][subject]
        ordered = metrics["ordered_memory"]["by_subject"][subject]
        shuffled = metrics["segment_shuffle"]["by_subject"][subject]
        rows[subject] = {
            "object_accuracy_vs_skeleton": (
                ordered["object_accuracy_given_correct_verb"]
                - baseline["object_accuracy_given_correct_verb"]
            ),
            "same_verb_confusion_reduction_vs_skeleton": (
                baseline["same_verb_object_confusion"]
                - ordered["same_verb_object_confusion"]
            ),
            "object_accuracy_vs_segment_shuffle": (
                ordered["object_accuracy_given_correct_verb"]
                - shuffled["object_accuracy_given_correct_verb"]
            ),
        }
    return {
        "by_subject": rows,
        "pooled_exact_tuple_f1_vs_skeleton": (
            metrics["ordered_memory"]["pooled"]["exact_tuple_macro_f1"]
            - metrics["skeleton"]["pooled"]["exact_tuple_macro_f1"]
        ),
    }


def _validate_deltas(observed, expected):
    observed = _exact(
        observed, {"by_subject", "pooled_exact_tuple_f1_vs_skeleton"}, "deltas"
    )
    by_subject = _exact(observed["by_subject"], SUBJECTS, "deltas.by_subject")
    for subject in SUBJECTS:
        row = _exact(
            by_subject[subject],
            {
                "object_accuracy_vs_skeleton",
                "same_verb_confusion_reduction_vs_skeleton",
                "object_accuracy_vs_segment_shuffle",
            },
            f"deltas.by_subject.{subject}",
        )
        for name, value in expected["by_subject"][subject].items():
            if not math.isclose(
                _finite(row[name], f"deltas.by_subject.{subject}.{name}"),
                value,
                abs_tol=1e-12,
            ):
                raise EvidenceError("Phase 27 recorded deltas do not match metrics")
    if not math.isclose(
        _finite(
            observed["pooled_exact_tuple_f1_vs_skeleton"],
            "deltas.pooled_exact_tuple_f1_vs_skeleton",
        ),
        expected["pooled_exact_tuple_f1_vs_skeleton"],
        abs_tol=1e-12,
    ):
        raise EvidenceError("Phase 27 recorded deltas do not match metrics")


def validate_manifest(manifest: dict) -> dict[str, int | bool]:
    _exact(
        manifest,
        {
            "artifact_version",
            "experiment",
            "status",
            "decision",
