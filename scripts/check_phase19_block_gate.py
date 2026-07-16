#!/usr/bin/env python3
"""Reproduce and evaluate the bounded Checkpoint D BlockGC gate."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import check_phase19_encoder_gate as encoder_gate
from har.protocol import protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from phase19_eval_encoder import ARTIFACT_VERSION
from phase19_profile_encoder import _input_sha256


OPERATORS = ("stgcn", "block_plain", "block_spd")
TOLERANCE = encoder_gate.TOLERANCE
GateError = encoder_gate.GateError

FROZEN_RECIPE = {
    "epochs": 60,
    "batch_size": 32,
    "lr": 0.05,
    "weight_decay": 0.0001,
    "seed": 0,
    "save_state": True,
    "epochs_this_invocation": None,
    "development_protocol": True,
    "logit_adjust": 0.0,
    "balanced_sampler": False,
    "progress_head": False,
    "progress_weight": 0.5,
    "rgb_features": None,
    "factorized_head": False,
    "warmup_epochs": 0,
    "ema": 0.0,
    "augment": None,
    "augment_format": None,
    "duration_feature": False,
    "class_balanced_loss": 0.0,
    "skeleton_streams": None,
    "stream_format": None,
    "adaptive_graph": False,
    "rgb_dim": 0,
}


@contextmanager
def _block_operator_contract():
    """Scope reuse of the frozen evidence loaders to the Block comparison."""

    original = encoder_gate.OPERATORS
    encoder_gate.OPERATORS = OPERATORS
    try:
        yield
    finally:
        encoder_gate.OPERATORS = original


def load_endpoint_reports(paths):
    """Load reports using the frozen Phase-19 lineage and grid validation."""

    with _block_operator_contract():
        endpoints, common = encoder_gate.load_endpoint_reports(paths)
    for operator, endpoint in endpoints.items():
        run = endpoint["run"]
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())
        if (
            config.get("spatial_operator", "stgcn") != operator
            or any(config.get(name) != value for name, value in FROZEN_RECIPE.items())
            or not isinstance(history, list)
            or len(history) != 60
        ):
            raise GateError(f"{operator} source run drifted from the frozen recipe")
        parents_path = Path(str(config.get("parents_json", ""))).resolve()
        expected_parents = (common["source_data"] / "parents.json").resolve()
        if parents_path != expected_parents or not parents_path.is_file():
            raise GateError(f"{operator} source run drifted from the frozen parent graph")
        resume = config.get("resume_state")
        if resume is not None:
            resume_path = Path(str(resume)).resolve()
            if resume_path != (run / "train_state.pt").resolve() or not resume_path.is_file():
                raise GateError(f"{operator} source run has invalid resume provenance")
    return endpoints, common


def load_profile(path, endpoints, common):
    """Recompute the Block profile statistics from the raw timing samples."""

    path = Path(path)
    profile = json.loads(path.read_text())
    if (
        profile.get("artifact_version") != ARTIFACT_VERSION
        or profile.get("seed") != common["seed"]
        or profile.get("device") != "mps"
        or profile.get("protocol") != common["protocol"]
        or profile.get("measurement")
        != {
            "warmup": 50,
            "repetitions": 200,
            "interleaved": True,
            "synchronize_each": True,
        }
    ):
        raise GateError("profile contract drifted")

    artifact = profile.get("sample_artifact", {})
    sample_path = path.parent / str(artifact.get("path", ""))
    if not sample_path.is_file() or artifact.get("sha256") != sha256_file(sample_path):
        raise GateError("profile sample artifact is missing or changed")
    required = {f"{operator}_ms" for operator in OPERATORS} | {"source_window"}
    with np.load(sample_path, allow_pickle=False) as values:
        if set(values.files) != required:
            raise GateError("profile sample artifact is not the exact Block grid")
        samples = {
            operator: np.asarray(values[f"{operator}_ms"])
            for operator in OPERATORS
        }
        source_window = np.asarray(values["source_window"])

    provenance = profile.get("provenance", {})
    source_data = Path(str(provenance.get("source_data", ""))).resolve()
    index_path = source_data / "sequence_index.json"
    train_path = source_data / "train.npz"
    if (
        not index_path.is_file()
        or not train_path.is_file()
        or provenance.get("sequence_index_sha256") != sha256_file(index_path)
        or sha256_file(index_path) != common["index_sha256"]
        or sha256_file(train_path) != common["train_sha256"]
    ):
        raise GateError("profile source data or index drifted")
    index = json.loads(index_path.read_text())
    if protocol_contract(index) != common["protocol"]:
        raise GateError("profile protocol does not reproduce from its source index")

    input_contract = profile.get("input", {})
    source_row = int(input_contract.get("source_row", -1))
    selection_sequences = protocol_partitions(index)["selection"]["sequences"]
    matching_sequences = [
        row
        for row in selection_sequences
        if int(row["start"]) <= source_row < int(row["stop"])
    ]
    first_p15 = next(
        (row for row in selection_sequences if row["recording"].startswith("P15_")),
        None,
    )
    if (
        first_p15 is None
        or len(matching_sequences) != 1
        or not matching_sequences[0]["recording"].startswith("P15_")
        or input_contract.get("recording") != matching_sequences[0]["recording"]
        or source_row != int(first_p15["start"])
    ):
        raise GateError("profile source row is not the frozen first P15 window")
    with np.load(train_path, allow_pickle=False) as values:
        expected_window = np.asarray(values["X"][source_row : source_row + 1])
    if (
        source_window.shape != (1, 3, 45, 21)
        or not np.array_equal(source_window, expected_window)
        or input_contract.get("shape") != list(source_window.shape)
        or input_contract.get("sha256") != _input_sha256(source_window)
    ):
        raise GateError("profile input does not reproduce from the frozen P15 window")

    if set(profile.get("runs", {})) != set(OPERATORS):
        raise GateError("profile runs are not the exact Block grid")
    for operator in OPERATORS:
        values = samples[operator]
        row = profile.get("runs", {}).get(operator, {})
        config_path = Path(str(row.get("run", ""))) / "config.json"
        checkpoint_path = Path(str(row.get("run", ""))) / "best.pt"
        if values.shape != (200,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise GateError(f"invalid {operator} profile samples")
        if (
            not config_path.is_file()
            or not checkpoint_path.is_file()
            or row.get("config_sha256") != sha256_file(config_path)
            or row.get("checkpoint_sha256") != sha256_file(checkpoint_path)
            or row.get("config_sha256") != endpoints[operator]["config_sha256"]
            or row.get("checkpoint_sha256") != endpoints[operator]["checkpoint_sha256"]
            or row.get("parameter_count") != endpoints[operator]["parameter_count"]
        ):
            raise GateError(f"{operator} profile run provenance drifted")
        encoder_gate._same_number(
            row.get("median_ms"), np.median(values), f"{operator}.median_ms"
        )
        encoder_gate._same_number(
            row.get("p95_ms"), np.percentile(values, 95), f"{operator}.p95_ms"
        )

    baseline = profile["runs"]["stgcn"]
    ratios = {}
    for operator in ("block_plain", "block_spd"):
        row = profile["runs"][operator]
        ratios.update(
            {
                f"{operator}_parameters": row["parameter_count"]
                / baseline["parameter_count"],
                f"{operator}_median_latency": row["median_ms"]
                / baseline["median_ms"],
                f"{operator}_p95_latency": row["p95_ms"] / baseline["p95_ms"],
            }
        )
    for name, value in ratios.items():
        encoder_gate._same_number(
            profile.get("ratios_vs_stgcn", {}).get(name), value, name
        )
    return profile, ratios


def endpoint_gate(endpoints, profile, ratios):
    """Apply the pre-registered Block endpoint thresholds."""

    candidate = endpoints["block_spd"]
    control = endpoints["block_plain"]
    baseline = endpoints["stgcn"]
    candidate_vs_baseline = encoder_gate._deltas(
        candidate["metrics"], baseline["metrics"]
    )
    candidate_vs_control = encoder_gate._deltas(
        candidate["metrics"], control["metrics"]
    )

    baseline_recordings = {
        row["recording"]: row for row in baseline["report"]["per_recording"]
    }
    candidate_recordings = {
        row["recording"]: row for row in candidate["report"]["per_recording"]
    }
    if (
        len(baseline_recordings) != 4
        or set(candidate_recordings) != set(baseline_recordings)
    ):
        raise GateError("Block endpoint gate requires the same four recordings")
    recording_deltas = {
        name: candidate_recordings[name]["metrics"]["mixed_window"]["accuracy"]
        - baseline_recordings[name]["metrics"]["mixed_window"]["accuracy"]
        for name in sorted(baseline_recordings)
    }
    subjects = sorted({name.split("_", 1)[0] for name in recording_deltas})
    subject_deltas = {}
    for subject in subjects:
        names = [
            name
            for name in recording_deltas
            if name.split("_", 1)[0] == subject
        ]
        candidate_correct = baseline_correct = 0.0
        candidate_updates = baseline_updates = 0
        for name in names:
            candidate_row = candidate_recordings[name]["metrics"]["mixed_window"]
            baseline_row = baseline_recordings[name]["metrics"]["mixed_window"]
            current_updates = candidate_row["updates"]
            control_updates = baseline_row["updates"]
            if (
                not isinstance(current_updates, int)
                or isinstance(current_updates, bool)
                or current_updates <= 0
                or current_updates != control_updates
            ):
                raise GateError("per-subject pooling requires matching positive updates")
            candidate_correct += candidate_row["accuracy"] * current_updates
            baseline_correct += baseline_row["accuracy"] * control_updates
            candidate_updates += current_updates
            baseline_updates += control_updates
        subject_deltas[subject] = float(
            candidate_correct / candidate_updates
            - baseline_correct / baseline_updates
        )
    candidate_gap = candidate["report"]["generalization_gap"]
    baseline_gap = baseline["report"]["generalization_gap"]
    candidate_decay = candidate["report"]["overfit"]["late_decay"]
    baseline_decay = baseline["report"]["overfit"]["late_decay"]
    checks = {
        "selection_accuracy_delta_at_least_0_01": candidate_vs_baseline["selection"]["accuracy"]
        >= 0.01 - TOLERANCE,
        "selection_macro_f1_delta_at_least_0_01": candidate_vs_baseline["selection"]["macro_f1"]
        >= 0.01 - TOLERANCE,
        "mixed_accuracy_delta_at_least_0_02": candidate_vs_baseline["mixed_window"]["accuracy"]
        >= 0.02 - TOLERANCE,
        "block_spd_nonnegative_vs_block_plain": all(
            candidate_vs_control[subset][metric] >= -TOLERANCE
            for subset, metric in (
                ("selection", "accuracy"),
                ("selection", "macro_f1"),
                ("mixed_window", "accuracy"),
            )
        ),
        "mixed_nonnegative_on_3_of_4_recordings": sum(
            delta >= -TOLERANCE for delta in recording_deltas.values()
        )
        >= 3,
        "mixed_nonnegative_on_both_subjects": len(subject_deltas) == 2
        and all(delta >= -TOLERANCE for delta in subject_deltas.values()),
        "generalization_gap_not_wider_by_0_02": candidate_gap
        <= baseline_gap + 0.02 + TOLERANCE,
        "late_decay_guard": candidate_decay <= baseline_decay + 0.02 + TOLERANCE,
        "block_plain_spd_parameters_equal": control["parameter_count"]
        == candidate["parameter_count"],
        "block_spd_parameter_ratio_at_most_1_10": ratios["block_spd_parameters"]
        <= 1.10 + TOLERANCE,
        "median_latency_ratio_at_most_1_50": ratios["block_spd_median_latency"]
        <= 1.50 + TOLERANCE,
        "p95_latency_ratio_at_most_1_75": ratios["block_spd_p95_latency"]
        <= 1.75 + TOLERANCE,
    }
    passes = all(checks.values())
    return {
        "artifact_version": ARTIFACT_VERSION,
        "seed": candidate["report"]["seed"],
        "comparisons": {
            "block_spd_vs_stgcn": candidate_vs_baseline,
            "block_spd_vs_block_plain": candidate_vs_control,
            "per_recording_mixed_accuracy_delta": recording_deltas,
            "per_subject_mixed_accuracy_delta": subject_deltas,
            "generalization_gap_delta": candidate_gap - baseline_gap,
            "late_decay_delta": candidate_decay - baseline_decay,
            "ratios_vs_stgcn": ratios,
        },
        "checks": checks,
        "passes": passes,
        "decision": "proceed_downstream" if passes else "stop_encoder_branch",
    }


def load_downstream_audits(specs, endpoints, common):
    """Reuse the frozen downstream lineage validation for the Block trio."""

    with _block_operator_contract():
        return encoder_gate.load_downstream_audits(specs, endpoints, common)


def add_downstream_gate(result, audits):
    """Apply the registered temporal-segmentation guardrails after endpoint pass."""

    if not result["passes"]:
        raise GateError("downstream evidence cannot override a failed endpoint gate")
    candidate = audits["block_spd"]
    control = audits["block_plain"]
    baseline = audits["stgcn"]
    checks = {
        "downstream_f1_50_delta_at_least_0_01": candidate["f1_50"]
        - baseline["f1_50"]
        >= 0.01 - TOLERANCE,
        "downstream_f1_50_nonnegative_vs_block_plain": candidate["f1_50"]
        >= control["f1_50"] - TOLERANCE,
        "downstream_macro_f1_delta_at_least_minus_0_005": candidate[
            "frame_macro_f1"
        ]
        - baseline["frame_macro_f1"]
        >= -0.005 - TOLERANCE,
        "downstream_edit_delta_at_least_minus_1_0": candidate["edit_score"]
        - baseline["edit_score"]
        >= -1.0 - TOLERANCE,
    }
    result["comparisons"]["downstream_block_spd_vs_stgcn"] = {
        metric: candidate[metric] - baseline[metric]
        for metric in ("f1_50", "frame_macro_f1", "edit_score")
    }
    result["comparisons"]["downstream_block_spd_vs_block_plain"] = {
        metric: candidate[metric] - control[metric]
        for metric in ("f1_50", "frame_macro_f1", "edit_score")
    }
    result["checks"].update(checks)
    result["passes"] = all(result["checks"].values())
    result["decision"] = (
        "continue_to_seeds_1_2" if result["passes"] else "stop_encoder_branch"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--endpoint-only", action="store_true")
    parser.add_argument("--audit", action="append", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.endpoint_only and args.audit:
        parser.error("--endpoint-only cannot be combined with --audit")
    if not args.endpoint_only and not args.audit:
        parser.error("final gate requires three --audit operator=path values")

    endpoints, common = load_endpoint_reports(args.reports)
    profile, ratios = load_profile(args.profile, endpoints, common)
    result = endpoint_gate(endpoints, profile, ratios)
    if not args.endpoint_only and result["passes"]:
        result = add_downstream_gate(
            result, load_downstream_audits(args.audit, endpoints, common)
        )
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 19 Block gate did not pass")
    print("PASS: Phase 19 Block gate")


if __name__ == "__main__":
    main()
