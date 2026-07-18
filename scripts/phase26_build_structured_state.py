#!/usr/bin/env python3
"""Build the diagnostic Phase 26 unified structured-state artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from har.evidence import sha256_file
from har.structured_contract import load_contract
from har.structured_state import build_structured_state, structured_state_metrics


ARTIFACT_VERSION = 1
PHASE = 26
DEFAULT_PREDICTIONS = "outputs/phase25/registered_cpu_eval_s0/progress_predictions.npz"
DEFAULT_REPORT = "outputs/phase25/registered_cpu_eval_s0/progress_report.json"
DEFAULT_GATE = "outputs/phase25/three_seed_gate.json"
DEFAULT_CONTRACT = "docs/inhard_structured_contract_v1.json"
DEFAULT_OUTPUT = "outputs/phase26/structured_state_s0.npz"
DEFAULT_MANIFEST = "docs/phase26_results_manifest.json"
NPZ_KEYS = frozenset(
    {
        "artifact_version",
        "state_schema",
        "schema_version",
        "recording",
        "timestamp_seconds",
        "source_class_ids",
        "source_class_probabilities",
        "source_boundary_probabilities",
        "source_completion_events",
        "source_progress_mean",
        "source_progress_lower",
        "source_progress_upper",
        "source_remaining_seconds",
        "actor_role",
        "verb_family",
        "object_class",
        "progress_mean",
        "progress_lower",
        "progress_upper",
        "remaining_time_seconds",
        "action_phase",
        "event",
        "confidence",
        "boundary_probability",
        "completion_probability",
        "abstain_reason",
    }
)


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def artifact_record(root: Path, path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_phase25_predictions(path: Path) -> dict[str, np.ndarray | int]:
    required = {
        "artifact_version",
        "progress",
        "remaining_seconds",
        "progress_lower",
        "progress_upper",
        "completion_probabilities",
        "completion_events",
        "class_probabilities",
        "boundary_probabilities",
        "decoded_class_ids",
        "target_progress",
        "target_remaining_seconds",
        "active_mask",
        "completion_targets",
        "target_class_ids",
        "update_frames",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    with np.load(path, allow_pickle=False) as values:
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"Phase 25 predictions are missing {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != 1:
        raise ValueError("Phase 25 prediction artifact version drifted")
    rows = len(arrays["decoded_class_ids"])
    vector_names = required - {
        "artifact_version",
        "class_probabilities",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    if arrays["class_probabilities"].shape != (rows, 14) or any(
        arrays[name].shape != (rows,) for name in vector_names
    ):
        raise ValueError("Phase 25 prediction array shapes drifted")
    completion_events = arrays["completion_events"]
    if completion_events.dtype.kind not in {"b", "i", "u"} or np.any(
        (completion_events != 0) & (completion_events != 1)
    ):
        raise ValueError("Phase 25 completion events must be boolean")
    arrays["completion_events"] = completion_events.astype(bool, copy=False)
    starts = arrays["sequence_starts"].astype(np.int64, copy=False)
    stops = arrays["sequence_stops"].astype(np.int64, copy=False)
    names = arrays["sequence_recordings"].astype(str, copy=False)
    if (
        starts.shape != stops.shape
        or starts.shape != names.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != rows
        or not np.array_equal(starts[1:], stops[:-1])
        or {name[:3] for name in names} != {"P13", "P14"}
    ):
        raise ValueError("Phase 25 calibration recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def expand_recordings(starts, stops, names, rows):
    recordings = np.full(rows, "", dtype=f"<U{max(len(str(name)) for name in names)}")
    for start, stop, name in zip(starts, stops, names):
        start, stop = int(start), int(stop)
        if not 0 <= start < stop <= rows or np.any(recordings[start:stop] != ""):
            raise ValueError("recording slices overlap or are invalid")
        recordings[start:stop] = str(name)
    if np.any(recordings == ""):
        raise ValueError("recording slices do not cover every update")
    return recordings


def validate_phase25_decision(report: dict, gate: dict, predictions_path: Path) -> None:
    if (
        report.get("artifact_version") != 1
        or report.get("experiment") != "phase25_causal_action_progress"
        or report.get("seed") != 0
        or report.get("split") != "calibration"
        or report.get("selection_or_final_opened") is not False
        or report.get("prediction_artifact", {}).get("sha256")
        != sha256_file(predictions_path)
    ):
        raise ValueError("Phase 25 seed-0 report provenance drifted")
    if (
        gate.get("artifact_version") != 1
        or gate.get("phase") != 25
        or gate.get("stage") != "three_seed_gate"
        or gate.get("decision") != "stop_causal_progress"
        or gate.get("all_gates_passed") is not False
        or gate.get("frozen_temporal_outputs_identical") is not True
    ):
        raise ValueError("Phase 25 failed R6 decision is not frozen")


def state_arrays(
    state: dict,
    source_class,
    source_class_probabilities,
    source_boundary,
    source_completion_events,
    source_progress_mean,
    source_progress_lower,
    source_progress_upper,
    source_remaining,
) -> dict:
    updates = state["updates"]
    values = {
        "artifact_version": np.int64(ARTIFACT_VERSION),
        "state_schema": np.asarray(state["state_schema"]),
        "source_class_ids": np.asarray(source_class),
        "source_class_probabilities": np.asarray(source_class_probabilities),
        "source_boundary_probabilities": np.asarray(source_boundary),
        "source_completion_events": np.asarray(source_completion_events, dtype=bool),
        "source_progress_mean": np.asarray(source_progress_mean),
        "source_progress_lower": np.asarray(source_progress_lower),
        "source_progress_upper": np.asarray(source_progress_upper),
        "source_remaining_seconds": np.asarray(source_remaining),
    }
    mapping = {
        "schema_version": "schema_version",
        "recording": "recording",
        "timestamp_seconds": "timestamp_seconds",
        "actor_role": "actor_role",
        "verb_family": "verb_family",
        "object_class": "object_class",
        "progress_mean": "progress_mean",
        "progress_lower": "progress_lower",
        "progress_upper": "progress_upper",
        "remaining_time_seconds": "remaining_time_seconds",
        "action_phase": "action_phase",
        "event": "event",
        "confidence": "confidence",
        "boundary_probability": "boundary_probability",
        "completion_probability": "completion_probability",
        "abstain_reason": "abstain_reason",
    }
    integer = {"schema_version"}
    floating = {
        "timestamp_seconds",
        "progress_mean",
        "progress_lower",
        "progress_upper",
        "remaining_time_seconds",
        "confidence",
        "boundary_probability",
        "completion_probability",
    }
    for destination, source in mapping.items():
        data = [row[source] for row in updates]
        if destination in integer:
            values[destination] = np.asarray(data, dtype=np.int64)
        elif destination in floating:
            values[destination] = np.asarray(data, dtype=np.float32)
        else:
            values[destination] = np.asarray(data, dtype=str)
    if set(values) != NPZ_KEYS:
        raise ValueError("Phase 26 NPZ field set drifted")
    if (
        not np.array_equal(values["source_class_ids"], source_class)
        or not np.array_equal(
            values["source_boundary_probabilities"], source_boundary
        )
        or not np.array_equal(
            values["source_completion_events"], source_completion_events
        )
    ):
        raise ValueError("structured readout changed source temporal predictions")
    return values


def atomic_save_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_json(value: dict) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def build_phase26(
    root: Path,
    predictions_path: Path,
    report_path: Path,
    gate_path: Path,
    contract_path: Path,
    output_path: Path,
    manifest_path: Path,
    latency_repetitions=10,
) -> dict:
    contract = load_contract(contract_path)
    report = json.loads(report_path.read_text())
    gate = json.loads(gate_path.read_text())
    validate_phase25_decision(report, gate, predictions_path)
    arrays = load_phase25_predictions(predictions_path)
    rows = len(arrays["decoded_class_ids"])
    recordings = expand_recordings(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
        rows,
    )
    timestamps = arrays["update_frames"].astype(np.float64) / 30.0
    decoded = arrays["decoded_class_ids"].astype(np.int64, copy=False)
    probabilities = arrays["class_probabilities"].astype(np.float32, copy=False)
    confidence = probabilities[np.arange(rows), decoded]
    readout_lower = np.minimum(arrays["progress_lower"], arrays["progress"])
    readout_upper = np.maximum(arrays["progress_upper"], arrays["progress"])
    interval_repairs = int(
        np.count_nonzero(
            (readout_lower != arrays["progress_lower"])
            | (readout_upper != arrays["progress_upper"])
        )
    )
    kwargs = {
        "recordings": recordings,
        "timestamps_seconds": timestamps,
        "class_ids": decoded,
        "class_confidence": confidence,
        "boundary_probabilities": arrays["boundary_probabilities"],
        "progress_mean": arrays["progress"],
        "progress_lower": readout_lower,
        "progress_upper": readout_upper,
        "remaining_seconds": arrays["remaining_seconds"],
        "completion_probabilities": arrays["completion_probabilities"],
        "completion_events": arrays["completion_events"],
        "background_id": arrays["background_id"],
        "class_abstain_threshold": 0.0,
        "boundary_threshold": 0.5,
        "completion_threshold": 0.5,
    }
    state = build_structured_state(contract, **kwargs)
    if latency_repetitions < 1:
        raise ValueError("latency repetitions must be positive")
    samples = []
    for _ in range(latency_repetitions):
        start = time.perf_counter_ns()
        build_structured_state(contract, **kwargs)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    latency = {
        "device": "cpu",
        "scope": "structured readout only; source inference excluded",
        "repetitions": latency_repetitions,
        "median_total_ms": float(np.median(samples)),
        "p95_total_ms": float(np.quantile(samples, 0.95)),
        "median_per_update_us": float(np.median(samples) * 1000.0 / rows),
    }

    output_arrays = state_arrays(
        state,
        decoded,
        arrays["class_probabilities"],
        arrays["boundary_probabilities"],
        arrays["completion_events"],
        arrays["progress"],
        arrays["progress_lower"],
        arrays["progress_upper"],
        arrays["remaining_seconds"],
    )
    atomic_save_npz(output_path, output_arrays)
    with np.load(output_path, allow_pickle=False) as persisted:
        if set(persisted.files) != NPZ_KEYS or any(
            persisted[name].dtype.kind == "O" for name in persisted.files
        ):
            raise ValueError("Phase 26 artifact is not strict pickle-free NPZ")
        persisted_class = np.asarray(persisted["source_class_ids"])
        persisted_class_probabilities = np.asarray(
            persisted["source_class_probabilities"]
        )
        persisted_boundary = np.asarray(persisted["source_boundary_probabilities"])
        persisted_completion = np.asarray(persisted["source_completion_events"])
    class_identical = np.array_equal(decoded, persisted_class)
    boundary_identical = np.array_equal(
        arrays["boundary_probabilities"], persisted_boundary
    )
    class_probabilities_identical = np.array_equal(
        arrays["class_probabilities"], persisted_class_probabilities
    )
    completion_events_identical = np.array_equal(
        arrays["completion_events"], persisted_completion
    )
    if (
        not class_identical
        or not class_probabilities_identical
        or not boundary_identical
        or not completion_events_identical
    ):
        raise ValueError("persisted state changed frozen temporal predictions")

    detailed = structured_state_metrics(
        contract,
        recordings=recordings,
        target_class_ids=arrays["target_class_ids"],
        predicted_class_ids=decoded,
        target_progress=arrays["target_progress"],
        target_remaining_seconds=arrays["target_remaining_seconds"],
        target_completion=arrays["completion_targets"],
        predicted_progress=arrays["progress"],
        predicted_progress_lower=readout_lower,
        predicted_progress_upper=readout_upper,
        predicted_remaining_seconds=arrays["remaining_seconds"],
        predicted_completion_events=arrays["completion_events"],
    )
    non_background = decoded != arrays["background_id"]
    abstentions = output_arrays["abstain_reason"]
    usable = non_background & (abstentions == "none")
    metrics = {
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
        "non_background_usable_coverage": float(usable.sum() / non_background.sum())
        if non_background.any()
        else None,
    }
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "phase": PHASE,
        "status": "complete_diagnostic_baseline",
        "decision": "stop_r7_diagnostic_only",
        "promotion_authorized": False,
        "phase25_gate": {
            "path": gate_path.resolve().relative_to(root.resolve()).as_posix(),
            "sha256": sha256_file(gate_path),
            "decision": "stop_causal_progress",
            "all_gates_passed": False,
        },
        "protocol": {
            "source_role": "calibration",
            "subjects": ["P13", "P14"],
            "recordings": arrays["sequence_recordings"].astype(str).tolist(),
            "selection_opened": False,
            "protected_final_opened": False,
        },
        "inputs": [
            artifact_record(root, path)
            for path in (contract_path, predictions_path, report_path, gate_path)
        ],
        "artifact": artifact_record(root, output_path),
        "counts": {
            "updates": rows,
            "recordings": len(arrays["sequence_recordings"]),
            "predicted_non_background_updates": int(non_background.sum()),
            "usable_non_background_updates": int(usable.sum()),
            "interval_order_repairs": interval_repairs,
        },
        "metrics": metrics,
        "latency": latency,
        "immutability": {
            "class_ids_identical": class_identical,
            "class_probabilities_identical": class_probabilities_identical,
            "boundary_probabilities_identical": boundary_identical,
            "completion_events_identical": completion_events_identical,
            "source_class_sha256": array_sha256(arrays["class_probabilities"]),
            "artifact_class_sha256": array_sha256(persisted_class_probabilities),
            "source_boundary_sha256": array_sha256(arrays["boundary_probabilities"]),
            "artifact_boundary_sha256": array_sha256(persisted_boundary),
            "source_completion_event_sha256": array_sha256(
                arrays["completion_events"]
            ),
            "artifact_completion_event_sha256": array_sha256(
                persisted_completion
            ),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(canonical_json(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--gate", default=DEFAULT_GATE)
    parser.add_argument("--contract", default=DEFAULT_CONTRACT)
    parser.add_argument("--out", default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-out", default=DEFAULT_MANIFEST)
    parser.add_argument("--latency-repetitions", type=int, default=10)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = build_phase26(
        root,
        root / args.predictions,
        root / args.report,
        root / args.gate,
        root / args.contract,
        root / args.out,
        root / args.manifest_out,
        args.latency_repetitions,
    )
    print(json.dumps({"metrics": manifest["metrics"], "latency": manifest["latency"]}, indent=2))
    print(f"wrote {root / args.out}")
    print(f"wrote {root / args.manifest_out}")


if __name__ == "__main__":
    main()
