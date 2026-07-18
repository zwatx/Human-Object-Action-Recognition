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
            "protocol",
            "candidate",
            "controls",
            "metrics",
            "deltas",
            "gate_checks",
            "input_sha256",
        },
        "manifest",
    )
    if (
        manifest["artifact_version"] != 1
        or manifest["experiment"]
        != "phase27_object_memory_existing_evidence_screen"
    ):
        raise EvidenceError("Phase 27 artifact identity drifted")

    protocol = _exact(
        manifest["protocol"],
        {
            "source_role",
            "subjects",
            "recordings",
            "updates",
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
            "new_extraction_performed",
        },
        "protocol",
    )
    if (
        protocol["source_role"] != "calibration"
        or protocol["subjects"] != list(SUBJECTS)
        or protocol["recordings"] != list(RECORDINGS)
        or protocol["updates"] != 2090
        or any(
            _boolean(protocol[name], f"protocol.{name}") is not False
            for name in (
                "selection_arrays_opened",
                "protected_final_arrays_opened",
                "protected_final_media_opened",
                "new_extraction_performed",
            )
        )
    ):
        raise EvidenceError("Phase 27 calibration/protected-final contract drifted")

    candidate = _exact(
        manifest["candidate"],
        {
            "source_run",
            "config_sha256",
            "checkpoint_sha256",
            "normalization_sha256",
            "arm",
            "seed",
            "feature_contract",
            "memory",
            "allowed_verb_families",
            "temporal_source",
        },
        "candidate",
    )
    if (
        candidate["source_run"] != "outputs/phase21/n3_ordered_cls_s0"
        or candidate["arm"] != "ordered_cls"
        or candidate["seed"] != 0
        or candidate["feature_contract"]
        != "two_full_cls_tokens_oldest_to_newest_v1"
        or candidate["memory"]
        != "causal_cumulative_posterior_within_frozen_predicted_segment"
        or candidate["allowed_verb_families"]
        != {"take": [2, 6, 8, 11], "put_down": [3, 7, 9, 12]}
        or candidate["temporal_source"] != "phase25_frozen_decoded_class_ids"
    ):
        raise EvidenceError("Phase 27 candidate contract drifted")
    for name in ("config_sha256", "checkpoint_sha256", "normalization_sha256"):
        _sha(candidate[name], f"candidate.{name}")

    controls = _exact(manifest["controls"], {"segment_shuffle", "identity"}, "controls")
    shuffle = _exact(
        controls["segment_shuffle"],
        {"kind", "seed", "same_posterior_rows"},
        "segment shuffle",
    )
    if (
        shuffle["kind"] != "deterministic_within_frozen_predicted_segment"
        or shuffle["seed"] != 270027
        or _boolean(shuffle["same_posterior_rows"], "segment_shuffle.same_posterior_rows")
        is not True
    ):
        raise EvidenceError("Phase 27 segment-shuffle control drifted")
    identity = _exact(controls["identity"], IDENTITY_KEYS, "identity controls")
    for name, value in identity.items():
        _boolean(value, f"identity.{name}")

    metrics = _metrics(manifest["metrics"])
    expected_deltas = _recompute_deltas(metrics)
    _validate_deltas(manifest["deltas"], expected_deltas)
    expected_gates = {
        "object_accuracy_both_subjects_at_least_plus_0_05": all(
            row["object_accuracy_vs_skeleton"] >= 0.05
            for row in expected_deltas["by_subject"].values()
        ),
        "same_verb_confusion_both_subjects_at_least_minus_0_03": all(
            row["same_verb_confusion_reduction_vs_skeleton"] >= 0.03
            for row in expected_deltas["by_subject"].values()
        ),
        "pooled_exact_tuple_f1_at_least_plus_0_02": (
            expected_deltas["pooled_exact_tuple_f1_vs_skeleton"] >= 0.02
        ),
        "ordered_beats_shuffle_both_subjects_at_least_plus_0_03": all(
            row["object_accuracy_vs_segment_shuffle"] >= 0.03
            for row in expected_deltas["by_subject"].values()
        ),
        "temporal_and_boundary_bytes_identical": all(
            identity[name]
            for name in (
                "temporal_decoded_bytes_identical",
                "boundary_probability_bytes_identical",
                "boundary_target_bytes_identical",
            )
        ),
        "missing_rgb_equals_skeleton": identity["missing_rgb_equals_skeleton"],
        "verb_family_immutable": identity["verb_family_immutable"],
    }
    checks = _exact(
        manifest["gate_checks"],
        {*GATE_NAMES, "passed", "failed", "total"},
        "gate checks",
    )
    observed_gates = {name: checks[name] for name in GATE_NAMES}
    if any(type(value) is not bool for value in observed_gates.values()):
        raise EvidenceError("Phase 27 gate checks must be boolean")
    if observed_gates != expected_gates:
        raise EvidenceError("Phase 27 gate rows do not match recorded evidence")
    passed = sum(expected_gates.values())
    failed = len(expected_gates) - passed
    if (checks["passed"], checks["failed"], checks["total"]) != (
        passed,
        failed,
        len(expected_gates),
    ):
        raise EvidenceError("Phase 27 gate check counts drifted")
    expected_status = "screen_passed" if failed == 0 else "complete_negative_result"
    expected_decision = (
        "continue_object_memory_bounded_screen"
        if failed == 0
        else "stop_object_memory_at_existing_evidence_screen"
    )
    if manifest["status"] != expected_status or manifest["decision"] != expected_decision:
        raise EvidenceError("Phase 27 status or decision does not match gate evidence")

    inputs = _exact(
        manifest["input_sha256"],
        {
            "phase24_contract",
            "phase25_calibration",
            "phase25_config",
            "phase25_sequence_index",
            "rgb_config",
            "rgb_checkpoint",
            "rgb_normalization",
            "calibration_rgb",
            "temporal_decoded_array",
            "boundary_probability_array",
            "boundary_target_array",
        },
        "input hashes",
    )
    for name, value in inputs.items():
        if name != "calibration_rgb":
            _sha(value, f"input_sha256.{name}")
    if (
        inputs["rgb_config"] != candidate["config_sha256"]
        or inputs["rgb_checkpoint"] != candidate["checkpoint_sha256"]
        or inputs["rgb_normalization"] != candidate["normalization_sha256"]
    ):
        raise EvidenceError("Phase 27 model input hashes drifted")
    rgb = _exact(inputs["calibration_rgb"], RECORDINGS, "calibration RGB hashes")
    for recording, row in rgb.items():
        row = _exact(
            row, {"artifact_sha256", "sidecar_sha256", "updates"},
            f"calibration_rgb.{recording}",
        )
        _sha(row["artifact_sha256"], f"calibration_rgb.{recording}.artifact_sha256")
        _sha(row["sidecar_sha256"], f"calibration_rgb.{recording}.sidecar_sha256")
        if row["updates"] not in {912, 649, 529}:
            raise EvidenceError("Phase 27 calibration RGB update count drifted")
    if [rgb[name]["updates"] for name in RECORDINGS] != [912, 649, 529]:
        raise EvidenceError("Phase 27 calibration RGB recording alignment drifted")
    return {"passed": passed, "failed": failed, "screen_passes": failed == 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="docs/phase27_results_manifest.json")
    args = parser.parse_args()
    result = validate_manifest(json.loads(Path(args.manifest).read_text()))
    print(json.dumps(result, indent=2))
    print("PASS: Phase 27 object-memory screen is internally consistent")


if __name__ == "__main__":
    main()
