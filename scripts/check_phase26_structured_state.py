#!/usr/bin/env python3
"""Strict portable and local-artifact checker for Phase 26."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from har.evidence import sha256_file
from har.structured_contract import load_contract
from har.structured_state import build_structured_state, structured_state_metrics
from phase26_build_structured_state import (
    NPZ_KEYS,
    array_sha256,
    expand_recordings,
    load_phase25_predictions,
    state_arrays,
)


MANIFEST_KEYS = frozenset(
    {
        "artifact_version",
        "phase",
        "status",
        "decision",
        "promotion_authorized",
        "phase25_gate",
        "protocol",
        "inputs",
        "artifact",
        "counts",
        "metrics",
        "latency",
        "immutability",
    }
)
METRIC_KEYS = frozenset(
    {
        "verb_macro_f1",
        "object_accuracy_given_correct_verb",
        "progress_mae",
        "remaining_mae_seconds",
        "interval_coverage",
        "interval_mean_width",
        "phase_macro_f1",
        "completion_f1",
        "tuple_macro_f1",
        "non_background_usable_coverage",
    }
)
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")


def _validate_record(record, *, bytes_field=True):
    fields = {"path", "sha256"}
    if bytes_field:
        fields.add("bytes")
    if not isinstance(record, dict) or set(record) != fields:
        raise ValueError("Phase 26 artifact record schema drifted")
    if (
        not isinstance(record["path"], str)
        or not record["path"]
        or Path(record["path"]).is_absolute()
        or not isinstance(record["sha256"], str)
        or not SHA_PATTERN.fullmatch(record["sha256"])
        or (bytes_field and (not isinstance(record["bytes"], int) or record["bytes"] <= 0))
    ):
        raise ValueError("Phase 26 artifact record value drifted")


def validate_manifest(root: Path, manifest: object) -> dict:
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        raise ValueError("Phase 26 manifest schema drifted")
    if manifest["artifact_version"] != 1 or manifest["phase"] != 26:
        raise ValueError("Phase 26 manifest version drifted")
    if (
        manifest["status"] != "complete_diagnostic_baseline"
        or manifest["decision"] != "stop_r7_diagnostic_only"
        or manifest["promotion_authorized"] is not False
    ):
        raise ValueError("Phase 26 must refuse promotion after failed R6")
    gate = manifest["phase25_gate"]
    if (
        not isinstance(gate, dict)
        or set(gate) != {"path", "sha256", "decision", "all_gates_passed"}
        or gate["decision"] != "stop_causal_progress"
        or gate["all_gates_passed"] is not False
        or not SHA_PATTERN.fullmatch(gate.get("sha256", ""))
    ):
        raise ValueError("Phase 26 does not bind the failed Phase 25 gate")
    protocol = manifest["protocol"]
    if protocol != {
        "source_role": "calibration",
        "subjects": ["P13", "P14"],
        "recordings": ["P13_R02", "P14_R01", "P14_R02"],
        "selection_opened": False,
        "protected_final_opened": False,
    }:
        raise ValueError("Phase 26 protocol scope drifted")
    inputs = manifest["inputs"]
    if not isinstance(inputs, list) or len(inputs) != 4:
        raise ValueError("Phase 26 must bind exactly four inputs")
    for record in inputs:
        _validate_record(record)
    expected_inputs = [
        "docs/inhard_structured_contract_v1.json",
        "outputs/phase25/registered_cpu_eval_s0/progress_predictions.npz",
        "outputs/phase25/registered_cpu_eval_s0/progress_report.json",
        "outputs/phase25/three_seed_gate.json",
    ]
    if [record["path"] for record in inputs] != expected_inputs:
        raise ValueError("Phase 26 input paths drifted")
    contract_path = root / expected_inputs[0]
    if inputs[0]["sha256"] != sha256_file(contract_path):
        raise ValueError("Phase 26 structured contract bytes drifted")
    load_contract(contract_path)
    _validate_record(manifest["artifact"])
    if manifest["artifact"]["path"] != "outputs/phase26/structured_state_s0.npz":
        raise ValueError("Phase 26 artifact path drifted")
    counts = manifest["counts"]
    if (
        not isinstance(counts, dict)
        or set(counts)
        != {
            "updates",
            "recordings",
            "predicted_non_background_updates",
            "usable_non_background_updates",
            "interval_order_repairs",
        }
        or counts["updates"] != 2090
        or counts["recordings"] != 3
        or counts["interval_order_repairs"] != 1
        or not 0 <= counts["usable_non_background_updates"] <= counts[
            "predicted_non_background_updates"
        ] <= counts["updates"]
    ):
        raise ValueError("Phase 26 count contract drifted")
    metrics = manifest["metrics"]
    if not isinstance(metrics, dict) or set(metrics) != METRIC_KEYS:
        raise ValueError("Phase 26 metric schema drifted")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in metrics.values()
    ):
        raise ValueError("Phase 26 metrics must be finite numbers")
    for name in (
        "verb_macro_f1",
        "object_accuracy_given_correct_verb",
        "interval_coverage",
        "phase_macro_f1",
        "completion_f1",
        "tuple_macro_f1",
        "non_background_usable_coverage",
    ):
        if not 0 <= metrics[name] <= 1:
            raise ValueError(f"Phase 26 {name} is outside [0,1]")
    latency = manifest["latency"]
    if (
        not isinstance(latency, dict)
        or set(latency)
        != {
            "device",
            "scope",
            "repetitions",
            "median_total_ms",
            "p95_total_ms",
            "median_per_update_us",
        }
        or latency["device"] != "cpu"
        or latency["repetitions"] < 1
        or any(
            not isinstance(latency[name], (int, float))
            or not math.isfinite(latency[name])
            or latency[name] <= 0
            for name in ("median_total_ms", "p95_total_ms", "median_per_update_us")
        )
    ):
        raise ValueError("Phase 26 latency evidence drifted")
    immutability = manifest["immutability"]
    if (
        not isinstance(immutability, dict)
        or set(immutability)
        != {
            "class_ids_identical",
            "class_probabilities_identical",
            "boundary_probabilities_identical",
            "completion_events_identical",
            "source_class_sha256",
            "artifact_class_sha256",
            "source_boundary_sha256",
            "artifact_boundary_sha256",
