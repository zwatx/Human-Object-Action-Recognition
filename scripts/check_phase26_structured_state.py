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
            "source_completion_event_sha256",
            "artifact_completion_event_sha256",
        }
        or immutability["class_ids_identical"] is not True
        or immutability["class_probabilities_identical"] is not True
        or immutability["boundary_probabilities_identical"] is not True
        or immutability["completion_events_identical"] is not True
        or immutability["source_class_sha256"] != immutability["artifact_class_sha256"]
        or immutability["source_boundary_sha256"]
        != immutability["artifact_boundary_sha256"]
        or immutability["source_completion_event_sha256"]
        != immutability["artifact_completion_event_sha256"]
        or any(
            not SHA_PATTERN.fullmatch(immutability[name])
            for name in (
                "source_class_sha256",
                "artifact_class_sha256",
                "source_boundary_sha256",
                "artifact_boundary_sha256",
                "source_completion_event_sha256",
                "artifact_completion_event_sha256",
            )
        )
    ):
        raise ValueError("Phase 26 temporal immutability evidence drifted")
    return {
        "updates": counts["updates"],
        "promotion_authorized": False,
        "portable": True,
    }


def validate_local_artifact(root: Path, manifest: dict) -> dict:
    artifact_path = root / manifest["artifact"]["path"]
    source_path = root / manifest["inputs"][1]["path"]
    if sha256_file(artifact_path) != manifest["artifact"]["sha256"]:
        raise ValueError("Phase 26 local artifact bytes drifted")
    if sha256_file(source_path) != manifest["inputs"][1]["sha256"]:
        raise ValueError("Phase 26 local Phase 25 source bytes drifted")
    source = load_phase25_predictions(source_path)
    contract = load_contract(root / manifest["inputs"][0]["path"])
    with np.load(artifact_path, allow_pickle=False) as values:
        if set(values.files) != NPZ_KEYS:
            raise ValueError("Phase 26 NPZ fields drifted")
        if any(values[name].dtype.kind == "O" for name in values.files):
            raise ValueError("Phase 26 NPZ contains pickle-dependent object arrays")
        artifact = {name: np.asarray(values[name]) for name in values.files}
    rows = len(source["decoded_class_ids"])
    vector_names = NPZ_KEYS - {
        "artifact_version",
        "state_schema",
        "source_class_probabilities",
    }
    if any(artifact[name].shape != (rows,) for name in vector_names):
        raise ValueError("Phase 26 NPZ vector shapes drifted")
    if artifact["source_class_probabilities"].shape != (rows, 14):
        raise ValueError("Phase 26 source class-probability shape drifted")
    recordings = expand_recordings(
        source["sequence_starts"],
        source["sequence_stops"],
        source["sequence_recordings"],
        rows,
    )
    decoded = source["decoded_class_ids"].astype(np.int64, copy=False)
    confidence = source["class_probabilities"][np.arange(rows), decoded]
    readout_lower = np.minimum(source["progress_lower"], source["progress"])
    readout_upper = np.maximum(source["progress_upper"], source["progress"])
    state = build_structured_state(
        contract,
        recordings=recordings,
        timestamps_seconds=source["update_frames"].astype(np.float64) / 30.0,
        class_ids=decoded,
        class_confidence=confidence,
        boundary_probabilities=source["boundary_probabilities"],
        progress_mean=source["progress"],
        progress_lower=readout_lower,
        progress_upper=readout_upper,
        remaining_seconds=source["remaining_seconds"],
        completion_probabilities=source["completion_probabilities"],
        completion_events=source["completion_events"],
    )
    expected = state_arrays(
        state,
        decoded,
        source["class_probabilities"],
        source["boundary_probabilities"],
        source["completion_events"],
        source["progress"],
        source["progress_lower"],
        source["progress_upper"],
        source["remaining_seconds"],
    )
    for name in NPZ_KEYS:
        equal = (
            np.array_equal(artifact[name], expected[name], equal_nan=True)
            if artifact[name].dtype.kind in {"f", "c"}
            else np.array_equal(artifact[name], expected[name])
        )
        if not equal:
            raise ValueError(f"Phase 26 structured field drifted: {name}")
    if (
        array_sha256(artifact["source_class_probabilities"])
        != manifest["immutability"]["artifact_class_sha256"]
        or array_sha256(artifact["source_boundary_probabilities"])
        != manifest["immutability"]["artifact_boundary_sha256"]
        or array_sha256(artifact["source_completion_events"])
        != manifest["immutability"]["artifact_completion_event_sha256"]
    ):
        raise ValueError("Phase 26 persisted temporal hashes drifted")

    detailed = structured_state_metrics(
        contract,
        recordings=recordings,
        target_class_ids=source["target_class_ids"],
        predicted_class_ids=decoded,
        target_progress=source["target_progress"],
        target_remaining_seconds=source["target_remaining_seconds"],
        target_completion=source["completion_targets"],
        predicted_progress=source["progress"],
        predicted_progress_lower=readout_lower,
        predicted_progress_upper=readout_upper,
        predicted_remaining_seconds=source["remaining_seconds"],
        predicted_completion_events=source["completion_events"],
    )
    recomputed = {
        "verb_macro_f1": detailed["components"]["verb"]["macro_f1"],
        "object_accuracy_given_correct_verb": detailed["components"][
            "object_diagnostic"
        ]["object_accuracy_given_correct_verb"],
        "progress_mae": detailed["progress"]["progress_mae"],
        "remaining_mae_seconds": detailed["progress"]["remaining_mae_seconds"],
        "interval_coverage": detailed["progress"]["interval"]["coverage"],
        "interval_mean_width": detailed["progress"]["interval"]["mean_width"],
        "phase_macro_f1": detailed["phase"]["macro_f1"],
        "completion_f1": detailed["completion_event"]["f1"],
        "tuple_macro_f1": detailed["components"]["decomposed_meta_action_tuple"][
            "pooled"
        ]["macro_f1"],
        "non_background_usable_coverage": float(
            np.mean(artifact["abstain_reason"][decoded != 13] == "none")
        ),
    }
    if any(
        not np.isclose(recomputed[name], manifest["metrics"][name], rtol=0, atol=1e-12)
        for name in METRIC_KEYS
    ):
        raise ValueError("Phase 26 metrics do not recompute from the artifact")
    return {"artifact_validated": True, "pickle_free": True, "metrics_recomputed": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase26_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = json.loads((root / args.manifest).read_text())
    result = validate_manifest(root, manifest)
    artifact_path = root / manifest["artifact"]["path"]
    if artifact_path.exists():
        result.update(validate_local_artifact(root, manifest))
    else:
        result["artifact_validated"] = False
    print(json.dumps(result, indent=2))
    print("PASS: Phase 26 is a frozen diagnostic baseline and cannot promote")


if __name__ == "__main__":
    main()
