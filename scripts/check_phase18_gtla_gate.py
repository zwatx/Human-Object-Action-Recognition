#!/usr/bin/env python3
"""Evaluate the Phase 18 previous-state adjustment seed-zero gate."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, audit_stream_predictions, sha256_file
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from phase18_train_gtla_tcn import (
    EXPERIMENT,
    MODEL_NAME,
    RARE_ACTION_IDS,
    RARE_ACTION_LABELS,
    REGISTERED_TAU,
    VARIANTS,
    _json_sha256,
    derive_fit_statistics,
    infer_selection,
    registered_rare_action_ids,
    variant_contract,
)


class GateError(ValueError):
    pass


def validate_history(path, config, report):
    history_path = path.parent / "history.json"
    if not history_path.is_file():
        raise GateError(f"{path}: training history is missing")
    history = json.loads(history_path.read_text())
    epochs = config.get("training_contract", {}).get("epochs")
    required = {
        "optimization_loss",
        "raw_loss",
        "raw_class_loss",
        "boundary_loss",
        "class_accuracy",
    }
    if (
        not isinstance(epochs, int)
        or isinstance(epochs, bool)
        or epochs < 1
        or not isinstance(history, list)
        or len(history) != epochs
        or [row.get("epoch") for row in history] != list(range(epochs))
    ):
        raise GateError(f"{path}: training history is incomplete")
    for row in history:
        for split in ("fit", "selection"):
            metrics = row.get(split, {})
            if not required.issubset(metrics) or any(
                isinstance(metrics[name], bool)
                or not isinstance(metrics[name], (int, float))
                or not math.isfinite(float(metrics[name]))
                for name in required
            ):
                raise GateError(f"{path}: training history metrics drifted")
    losses = np.asarray([row["selection"]["raw_loss"] for row in history])
    best_epoch = int(losses.argmin())
    if (
        config.get("checkpoint_metric") != "selection_raw_ce_plus_boundary_bce"
        or not isinstance(report.get("best_epoch"), int)
        or isinstance(report.get("best_epoch"), bool)
        or report.get("best_epoch") != best_epoch
        or config.get("best_epoch") != best_epoch
        or not np.isclose(
            config.get("best_selection_raw_loss", np.nan),
            losses[best_epoch],
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise GateError(f"{path}: selected checkpoint history drifted")


def reproduce_predictions(
    path,
    checkpoint_path,
    config,
    classes,
    embeddings,
    sequences,
    probabilities,
    boundary_probabilities,
):
    contract = config.get("training_contract", {})
    try:
        model = CausalTCN(
            num_classes=len(classes),
            input_dim=int(contract["input_dim"]),
            hidden_dim=int(contract["hidden_dim"]),
            dropout=float(contract["dropout"]),
            dilations=tuple(contract["dilations"]),
            kernel_size=int(contract["kernel_size"]),
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        pickle.UnpicklingError,
    ) as error:
        raise GateError(f"{path}: selected checkpoint is invalid") from error
    expected_classes, expected_boundaries = infer_selection(
        model, embeddings, sequences, torch.device("cpu")
    )
    expected_classes = np.concatenate(expected_classes)
    expected_boundaries = np.concatenate(expected_boundaries)
    if not np.allclose(
        probabilities, expected_classes, rtol=1e-5, atol=1e-5
    ) or not np.allclose(
        boundary_probabilities, expected_boundaries, rtol=1e-5, atol=1e-5
    ):
        raise GateError(f"{path}: predictions do not reproduce from best.pt")


def _artifact_path(report_path, contract):
    path = (report_path.parent / str(contract.get("path", ""))).resolve()
    if (
        path.parent != report_path.parent
        or not path.is_file()
        or contract.get("sha256") != sha256_file(path)
    ):
        raise GateError(f"{report_path}: artifact is missing or changed")
    return path


def _extract_metrics(audit, recomputed):
    deployed = audit["metrics"]["deployed_decoded"]
    rare_ids = RARE_ACTION_IDS
    rows = {
        row["class_id"]: row
        for row in audit["metrics"]["per_class_segment_iou_50"]
    }
    rare_tp = sum(rows[class_id]["tp"] for class_id in rare_ids)
    rare_fn = sum(rows[class_id]["fn"] for class_id in rare_ids)
    duration = recomputed["recall_by_duration_bucket"]
    short_detected = sum(duration[key]["detected"] for key in ("lt_1s", "1_to_2s"))
    short_segments = sum(duration[key]["segments"] for key in ("lt_1s", "1_to_2s"))
    return {
        "frame_macro_f1": deployed["frame_macro_f1"],
        "f1_50": deployed["f1_50"],
        "edit_score": deployed["edit_score"],
        "frame_accuracy": deployed["frame_accuracy"],
        "bg_fp_rate": deployed["bg_fp_rate"],
        "rare_action_segment_recall_iou_50": (
            rare_tp / (rare_tp + rare_fn) if rare_tp + rare_fn else None
        ),
        "rare_action_segment_support": rare_tp + rare_fn,
        "sub_2s_recall": short_detected / short_segments if short_segments else None,
        "sub_2s_support": short_segments,
        "spurious_flips_per_100_stable_pairs": recomputed[
            "spurious_flip_rate_per_100_stable_pairs"
        ],
    }


def load_reports(paths):
    reports = {}
    common = None
    common_arrays = None
    for value in paths:
        path = Path(value).resolve()
        report = json.loads(path.read_text())
        variant = report.get("variant")
        if variant not in VARIANTS or variant in reports:
            raise GateError(f"unexpected or duplicate variant in {path}")
        protocol = report.get("protocol", {})
        if (
            report.get("experiment") != EXPERIMENT
            or report.get("model") != MODEL_NAME
            or report.get("not_a_gtla_reproduction") is not True
            or report.get("seed") != 0
            or report.get("protocol_id") != PROTOCOL_ID
            or protocol.get("protocol_id") != PROTOCOL_ID
            or protocol.get("checkpoint_role") != "selection"
            or protocol.get("final_used_for_training_or_checkpointing") is not False
            or report.get("split") != "train_subject_selection"
            or report.get("recordings") != 4
            or report.get("training_logit_adjustment_only") is not True
            or report.get("raw_logits_used_for_inference") is not True
            or report.get("final_used_for_training_or_checkpointing") is not False
            or report.get("registered_tau") != REGISTERED_TAU
            or report.get("effective_tau")
            != (0.0 if variant == "ce" else REGISTERED_TAU)
            or report.get("registered_rare_action_labels") != list(RARE_ACTION_LABELS)
            or report.get("registered_rare_action_ids") != list(RARE_ACTION_IDS)
        ):
            raise GateError(f"{path}: Phase 18 protocol or control contract drifted")
        config_path = _artifact_path(path, report.get("config_artifact", {}))
        checkpoint_path = _artifact_path(path, report.get("checkpoint_artifact", {}))
        prediction_path = _artifact_path(path, report.get("prediction_artifact", {}))
        config = json.loads(config_path.read_text())
        if any(
            config.get(key) != report.get(key)
            for key in (
                "experiment",
                "model",
                "variant",
                "seed",
                "registered_tau",
                "effective_tau",
                "protocol",
                "training_contract",
                "fit_statistics_sha256",
                "registered_rare_action_ids",
                "input_provenance",
            )
        ):
            raise GateError(f"{path}: config and report contracts differ")
        validate_history(path, config, report)
        statistics = config.get("fit_statistics", {})
        if _json_sha256(statistics) != report["fit_statistics_sha256"]:
            raise GateError(f"{path}: fit statistics digest does not reproduce")
        counts = np.asarray(statistics.get("segment_counts"))
        eligibility = np.asarray(
            statistics.get("previous_state_eligibility"), dtype=bool
        )
        expected_matrix, expected_tau = variant_contract(
            variant, counts, eligibility
        )
        if (
            expected_tau != report["effective_tau"]
            or not np.allclose(
                np.asarray(config.get("transition_matrix")),
                expected_matrix,
                rtol=0.0,
                atol=0.0,
            )
        ):
            raise GateError(f"{path}: registered control matrix drifted")
        index_path = Path(report["embedding_data"]).resolve() / "sequence_index.json"
        source_data = Path(report["data"]).resolve()
        fit_sources = statistics.get("source_streams", [])
        if sorted(row.get("recording") for row in fit_sources) != sorted(
            protocol.get("fit_recordings", [])
        ):
            raise GateError(f"{path}: fit source recording set drifted")
        for row in fit_sources:
            stream_path = Path(row.get("path", "")).resolve()
            if (
                source_data not in stream_path.parents
                or not stream_path.is_file()
                or row.get("sha256") != sha256_file(stream_path)
            ):
                raise GateError(f"{path}: fit source stream is missing or changed")
        audit = audit_stream_predictions(
            prediction_path,
            path,
            index_path,
            source_data,
            bootstrap_samples=1,
            seed=0,
        )
        with np.load(prediction_path, allow_pickle=False) as values:
            arrays = {
                key: np.asarray(values[key])
                for key in (
                    "target_class_ids",
                    "boundary_targets",
                    "sequence_starts",
                    "sequence_stops",
                    "source_sequence_starts",
                    "source_sequence_stops",
                    "sequence_recordings",
                )
            }
            probabilities = np.asarray(values["class_probabilities"])
            boundary_probabilities = np.asarray(values["boundary_probabilities"])
        recordings = arrays["sequence_recordings"].astype(str).tolist()
        if sorted(recordings) != sorted(protocol.get("selection_recordings", [])):
            raise GateError(f"{path}: selection recording set drifted")
        index = json.loads(index_path.read_text())
        if protocol != protocol_contract(index):
            raise GateError(f"{path}: protocol does not reproduce from the index")
        embedding_root = Path(report["embedding_data"]).resolve()
        embedding_config = json.loads(
            (embedding_root / "embedding_config.json").read_text()
        )
        classes = json.loads((embedding_root / "classes.json").read_text())
        provenance = report["input_provenance"]
        if (
            (embedding_root / "val.npz").exists()
            or embedding_config.get("final_split_cached") is not False
            or embedding_config.get("protocol") != protocol
            or config.get("embedding_config") != embedding_config
            or provenance.get("train_npz_sha256")
            != sha256_file(embedding_root / "train.npz")
            or provenance.get("sequence_index_sha256") != sha256_file(index_path)
            or provenance.get("source_checkpoint_sha256")
            != sha256_file(Path(embedding_config["source_checkpoint"]).resolve())
        ):
            raise GateError(f"{path}: input provenance no longer reproduces")
        with np.load(embedding_root / "train.npz", allow_pickle=False) as values:
            embeddings = np.asarray(values["embeddings"], dtype=np.float32)
            labels = np.asarray(values["y"])
        recomputed_statistics = derive_fit_statistics(
            source_data,
            protocol_partitions(index)["fit"]["sequences"],
            labels,
            len(classes),
            len(classes) - 1,
        )[3]
        if (
            recomputed_statistics != statistics
            or _json_sha256(recomputed_statistics) != report["fit_statistics_sha256"]
        ):
            raise GateError(f"{path}: fit statistics do not reproduce from source")
        indexed = {
            row["recording"]: row for row in index["splits"]["train"]
        }
        local_sequences, class_sequences, boundary_sequences = [], [], []
        for recording, start, stop in zip(
            recordings, arrays["sequence_starts"], arrays["sequence_stops"]
        ):
            row = dict(indexed[recording])
            row["start"], row["stop"] = int(start), int(stop)
            local_sequences.append(row)
            class_sequences.append(probabilities[int(start) : int(stop)])
            boundary_sequences.append(
                boundary_probabilities[int(start) : int(stop)]
            )
        if registered_rare_action_ids(classes) != list(RARE_ACTION_IDS):
            raise GateError(f"{path}: registered rare-action classes drifted")
        reproduce_predictions(
            path,
            checkpoint_path,
            config,
            classes,
            embeddings,
            protocol_partitions(index)["selection"]["sequences"],
            probabilities,
            boundary_probabilities,
        )
        recomputed, _ = aggregate_stream_predictions(
            source_data,
            local_sequences,
            class_sequences,
            boundary_sequences,
            arrays["boundary_targets"],
            len(classes) - 1,
            load_family_map(source_data, classes[:-1]),
            len(classes) - 1,
        )
        if common_arrays is None:
            common_arrays = arrays
        elif any(
            not np.array_equal(arrays[key], common_arrays[key]) for key in arrays
        ):
            raise GateError("Phase 18 controls use different targets or update grids")
        current = {
            "protocol": protocol,
            "training_contract": report["training_contract"],
            "fit_statistics_sha256": report["fit_statistics_sha256"],
            "rare_ids": report["registered_rare_action_ids"],
            "input_provenance": report["input_provenance"],
            "checkpoint_source": report["input_provenance"][
                "source_checkpoint_sha256"
            ],
            "embedding_data": str(embedding_root),
            "source_data": str(source_data),
        }
        if common is None:
            common = current
        elif current != common:
            raise GateError("Phase 18 controls do not share fit and input provenance")
        reports[variant] = {
            "path": str(path),
            "report_sha256": sha256_file(path),
            "config_sha256": sha256_file(config_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "prediction_sha256": sha256_file(prediction_path),
            "metrics": _extract_metrics(audit, recomputed),
        }
    if set(reports) != set(VARIANTS):
        raise GateError(f"Phase 18 gate requires exactly {list(VARIANTS)}")
    return reports


def evaluate_gate(reports):
    candidate = reports["previous_state"]["metrics"]
    frequency = reports["frequency_only"]["metrics"]
    ce = reports["ce"]["metrics"]
    if candidate["rare_action_segment_support"] <= 0 or candidate["sub_2s_support"] <= 0:
        raise GateError("selection lacks registered rare-action or sub-2s support")
    delta = {
        key: candidate[key] - frequency[key]
        for key in (
            "frame_macro_f1",
            "f1_50",
            "edit_score",
            "frame_accuracy",
            "bg_fp_rate",
            "rare_action_segment_recall_iou_50",
            "sub_2s_recall",
            "spurious_flips_per_100_stable_pairs",
        )
    }
    targeted = (
        delta["rare_action_segment_recall_iou_50"], delta["sub_2s_recall"]
    )
    checks = {
        "macro_f1_delta_vs_frequency_at_least_0_005": delta["frame_macro_f1"] >= 0.005 - 1e-12,
        "one_targeted_recall_delta_vs_frequency_at_least_0_020": max(targeted) >= 0.020 - 1e-12,
        "other_targeted_recall_delta_vs_frequency_at_least_minus_0_010": (
            min(targeted) >= -0.010 - 1e-12
        ),
        "f1_50_delta_vs_frequency_at_least_minus_0_005": delta["f1_50"] >= -0.005 - 1e-12,
        "edit_delta_vs_frequency_at_least_minus_1_0": delta["edit_score"] >= -1.0 - 1e-12,
        "frame_accuracy_delta_vs_frequency_at_least_minus_0_005": (
            delta["frame_accuracy"] >= -0.005 - 1e-12
        ),
        "bg_fp_rate_delta_vs_frequency_at_most_0_005": delta["bg_fp_rate"] <= 0.005 + 1e-12,
        "spurious_flip_delta_vs_frequency_at_most_0_5": (
            delta["spurious_flips_per_100_stable_pairs"] <= 0.5 + 1e-12
        ),
    }
    return {
        "artifact_version": 1,
        "experiment": EXPERIMENT,
        "seed": 0,
        "attribution_baseline": "frequency_only",
        "registered_tau": REGISTERED_TAU,
        "reports": reports,
        "previous_state_vs_frequency_only": delta,
        "previous_state_vs_ce_diagnostic": {
            key: candidate[key] - ce[key]
            for key in delta
        },
        "checks": checks,
        "passes": all(checks.values()),
        "decision": (
            "continue_to_additional_seeds"
            if all(checks.values())
            else "stop_previous_state_branch"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = evaluate_gate(load_reports(args.reports))
    if args.out:
        atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 18 previous-state gate did not pass")
    print("PASS: Phase 18 previous-state gate")


if __name__ == "__main__":
    main()
