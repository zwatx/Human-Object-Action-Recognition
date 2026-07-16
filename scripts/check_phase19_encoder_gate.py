#!/usr/bin/env python3
"""Reproduce and evaluate the Checkpoint D encoder evidence gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import audit_stream_predictions, atomic_write_json, sha256_file
from phase19_eval_encoder import (
    ARTIFACT_VERSION,
    NUM_CLASSES,
    _context_masks,
    _history_overfit,
    _json_sha256,
    _safe_stream_path,
    _subset_metrics,
    validate_source_run,
)
from phase19_profile_encoder import PROFILE_OPERATORS, _input_sha256


OPERATORS = tuple(PROFILE_OPERATORS)
TOLERANCE = 1e-10


class GateError(ValueError):
    pass


def _scalar(values, name):
    value = np.asarray(values[name])
    if value.shape != ():
        raise GateError(f"{name} must be scalar")
    return value.item()


def _same_number(actual, expected, name):
    if actual is None or expected is None:
        if actual is expected:
            return
        raise GateError(f"{name} does not reproduce")
    if not np.isclose(float(actual), float(expected), atol=TOLERANCE, rtol=0):
        raise GateError(f"{name} does not reproduce")


def _require_hashed_path(contract, name):
    path = Path(str(contract.get("path", ""))).resolve()
    if not path.is_file() or contract.get("sha256") != sha256_file(path):
        raise GateError(f"{name} is missing or changed")
    return path


def _validate_report_metrics(report, labels, probabilities, masks, sequences):
    expected = {
        "fit": _subset_metrics(labels, probabilities, masks["fit_mask"]),
        "selection": _subset_metrics(labels, probabilities, masks["selection_mask"]),
        "mixed_window": _subset_metrics(
            labels,
            probabilities,
            masks["selection_mask"] & masks["mixed_window_mask"],
            require_nonempty=False,
        ),
        "action_to_action": _subset_metrics(
            labels,
            probabilities,
            masks["selection_mask"] & masks["action_to_action_mask"],
            require_nonempty=False,
        ),
    }
    for subset, row in expected.items():
        reported = report.get("metrics", {}).get(subset, {})
        for metric in ("updates", "accuracy", "macro_f1", "loss"):
            _same_number(reported.get(metric), row.get(metric), f"{subset}.{metric}")
    gap = expected["fit"]["accuracy"] - expected["selection"]["accuracy"]
    _same_number(report.get("generalization_gap"), gap, "generalization_gap")

    reported_recordings = report.get("per_recording", [])
    if len(reported_recordings) != len(sequences):
        raise GateError("per-recording endpoint rows are incomplete")
    for source, reported in zip(sequences, reported_recordings):
        start, stop = int(source["start"]), int(source["stop"])
        if (
            reported.get("recording") != source["recording"]
            or reported.get("source_start") != start
            or reported.get("source_stop") != stop
        ):
            raise GateError("per-recording endpoint alignment drifted")
        base = np.zeros(len(labels), dtype=bool)
        base[start:stop] = True
        for name, mask in (
            ("all", base),
            ("mixed_window", base & masks["mixed_window_mask"]),
            ("action_to_action", base & masks["action_to_action_mask"]),
        ):
            row = _subset_metrics(
                labels, probabilities, mask, require_nonempty=False
            )
            for metric in ("updates", "accuracy", "macro_f1", "loss"):
                _same_number(
                    reported.get("metrics", {}).get(name, {}).get(metric),
                    row.get(metric),
                    f"{source['recording']}.{name}.{metric}",
                )
    return expected


def load_endpoint_reports(paths):
    reports = {}
    common = None
    for path in map(Path, paths):
        report = json.loads(path.read_text())
        operator = report.get("spatial_operator")
        if operator not in OPERATORS or operator in reports:
            raise GateError(f"unexpected or duplicate endpoint operator: {operator}")
        if report.get("artifact_version") != ARTIFACT_VERSION:
            raise GateError(f"{path}: endpoint artifact version drifted")
        provenance = report.get("provenance", {})
        index_path = _require_hashed_path(provenance.get("sequence_index", {}), "sequence index")
        train_path = _require_hashed_path(provenance.get("train_arrays", {}), "train arrays")
        config_path = _require_hashed_path(provenance.get("run_config", {}), "run config")
        history_path = _require_hashed_path(provenance.get("history", {}), "history")
        checkpoint_path = _require_hashed_path(provenance.get("checkpoint", {}), "checkpoint")
        index = json.loads(index_path.read_text())
        protocol = protocol_contract(index)
        if report.get("protocol") != protocol or protocol.get("protocol_id") != PROTOCOL_ID:
            raise GateError(f"{path}: endpoint protocol drifted")
        if provenance.get("protocol_sha256") != _json_sha256(protocol):
            raise GateError(f"{path}: endpoint protocol hash drifted")
        config, history = validate_source_run(
            config_path.parent, train_path.parent.resolve(), index
        )
        config_operator = config.get("spatial_operator", "stgcn")
        if (
            config_operator != operator
            or config.get("protocol") != protocol
            or config.get("seed") != report.get("seed")
            or config.get("parameter_count") != report.get("parameter_count")
            or checkpoint_path.parent != config_path.parent
        ):
            raise GateError(f"{path}: endpoint run provenance drifted")
        if report.get("overfit") != _history_overfit(history):
            raise GateError(f"{path}: overfit summary does not reproduce")

        prediction = report.get("prediction_artifact", {})
        prediction_path = path.parent / str(prediction.get("path", ""))
        if (
            not prediction_path.is_file()
            or prediction.get("sha256") != sha256_file(prediction_path)
        ):
            raise GateError(f"{path}: endpoint predictions are missing or changed")
        required = {
            "artifact_version", "class_probabilities", "predicted_class_ids",
            "target_class_ids", "fit_mask", "selection_mask", "mixed_window_mask",
            "action_to_action_mask", "selection_sequence_starts",
            "selection_sequence_stops", "selection_local_starts",
            "selection_local_stops", "selection_sequence_recordings", "protocol_id",
            "train_npz_sha256", "sequence_index_sha256", "source_config_sha256",
            "source_checkpoint_sha256", "source_stream_manifest_sha256",
        }
        with np.load(prediction_path, allow_pickle=False) as values:
            if not required.issubset(values.files):
                raise GateError(f"{prediction_path}: incomplete prediction artifact")
            probabilities = np.asarray(values["class_probabilities"])
            predictions = np.asarray(values["predicted_class_ids"])
            labels = np.asarray(values["target_class_ids"])
            masks = {
                name: np.asarray(values[name])
                for name in ("fit_mask", "selection_mask", "mixed_window_mask", "action_to_action_mask")
            }
            sequence_arrays = {
                name: np.asarray(values[name])
                for name in (
                    "selection_sequence_starts", "selection_sequence_stops",
                    "selection_local_starts", "selection_local_stops",
                    "selection_sequence_recordings",
                )
            }
            scalars = {name: _scalar(values, name) for name in required - {
                "class_probabilities", "predicted_class_ids", "target_class_ids",
                *masks, *sequence_arrays,
            }}
        updates = len(labels)
        if (
            probabilities.shape != (updates, NUM_CLASSES)
            or predictions.shape != (updates,)
            or any(mask.shape != (updates,) or mask.dtype != np.bool_ for mask in masks.values())
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(1), 1.0, atol=1e-5)
            or not np.array_equal(predictions, probabilities.argmax(1))
            or int(prediction.get("updates", -1)) != updates
            or scalars["artifact_version"] != ARTIFACT_VERSION
            or scalars["protocol_id"] != PROTOCOL_ID
            or scalars["train_npz_sha256"] != sha256_file(train_path)
            or scalars["sequence_index_sha256"] != sha256_file(index_path)
            or scalars["source_config_sha256"] != sha256_file(config_path)
            or scalars["source_checkpoint_sha256"] != sha256_file(checkpoint_path)
        ):
            raise GateError(f"{prediction_path}: endpoint arrays or provenance drifted")
        with np.load(train_path, allow_pickle=False) as values:
            source_labels = np.asarray(values["y"], dtype=np.int64)
            if "boundary" not in values:
                raise GateError(f"{train_path}: boundary targets are missing")
            source_boundaries = np.asarray(values["boundary"], dtype=np.float32)
        if not np.array_equal(labels, source_labels):
            raise GateError(f"{prediction_path}: targets do not match train arrays")
        if source_boundaries.shape != labels.shape:
            raise GateError(f"{train_path}: boundary targets are misaligned")

        partitions = protocol_partitions(index)
        expected_masks = {name: np.zeros(updates, dtype=bool) for name in ("fit_mask", "selection_mask")}
        expected_masks["fit_mask"][partitions["fit"]["indices"]] = True
        expected_masks["selection_mask"][partitions["selection"]["indices"]] = True
        train_streams = [
            _safe_stream_path(train_path.parent, row["stream"])
            for row in index["splits"]["train"]
        ]
        protected_streams = frozenset(
            _safe_stream_path(train_path.parent, row["stream"])
            for row in index["splits"]["val"]
        )
        if protected_streams.intersection(train_streams) or len(set(train_streams)) != len(train_streams):
            raise GateError("endpoint sequence index aliases protected or duplicate streams")
        expected_mixed, expected_action, source_streams = _context_masks(
            train_path.parent,
            index["splits"]["train"],
            labels,
            protected_streams,
        )
        expected_masks.update(
            mixed_window_mask=expected_mixed,
            action_to_action_mask=expected_action,
        )
        if any(not np.array_equal(masks[name], expected_masks[name]) for name in masks):
            raise GateError(f"{prediction_path}: endpoint masks drifted")
        if (
            provenance.get("source_streams") != source_streams
            or provenance.get("source_stream_manifest_sha256") != _json_sha256(source_streams)
            or scalars["source_stream_manifest_sha256"] != _json_sha256(source_streams)
        ):
            raise GateError(f"{prediction_path}: source stream provenance drifted")

        selection_sequences = partitions["selection"]["sequences"]
        starts = np.asarray([row["start"] for row in selection_sequences])
        stops = np.asarray([row["stop"] for row in selection_sequences])
        lengths = stops - starts
        local_starts = np.cumsum([0, *lengths[:-1]], dtype=np.int64)
        expected_sequences = {
            "selection_sequence_starts": starts,
            "selection_sequence_stops": stops,
            "selection_local_starts": local_starts,
            "selection_local_stops": local_starts + lengths,
            "selection_sequence_recordings": np.asarray([row["recording"] for row in selection_sequences]),
        }
        if any(
            not np.array_equal(sequence_arrays[name], expected_sequences[name])
            for name in sequence_arrays
        ):
            raise GateError(f"{prediction_path}: selection sequence grid drifted")
        metrics = _validate_report_metrics(
            report, labels, probabilities, expected_masks, selection_sequences
        )
        current = {
            "seed": report["seed"],
            "protocol": protocol,
            "labels": labels,
            "boundaries": source_boundaries,
            "masks": expected_masks,
            "sequences": expected_sequences,
            "source_data": train_path.parent.resolve(),
            "train_sha256": sha256_file(train_path),
            "index_sha256": sha256_file(index_path),
            "stream_manifest": _json_sha256(source_streams),
        }
        if common is None:
            common = current
        elif (
            current["seed"] != common["seed"]
            or current["protocol"] != common["protocol"]
            or any(not np.array_equal(current[name], common[name]) for name in ("labels", "boundaries"))
            or any(not np.array_equal(current["masks"][name], common["masks"][name]) for name in current["masks"])
            or any(not np.array_equal(current["sequences"][name], common["sequences"][name]) for name in current["sequences"])
            or any(current[name] != common[name] for name in ("train_sha256", "index_sha256", "stream_manifest"))
        ):
            raise GateError("endpoint reports do not share the exact evidence grid")
        reports[operator] = {
            "report": report,
            "metrics": metrics,
            "prediction_path": prediction_path,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "config_sha256": sha256_file(config_path),
            "parameter_count": int(report["parameter_count"]),
            "run": config_path.parent.resolve(),
        }
    if set(reports) != set(OPERATORS):
        raise GateError(f"endpoint gate requires exactly {OPERATORS}")
    return reports, common


def load_profile(path, endpoints, common):
    path = Path(path)
    profile = json.loads(path.read_text())
    if (
        profile.get("artifact_version") != ARTIFACT_VERSION
        or profile.get("seed") != common["seed"]
        or profile.get("device") != "mps"
        or profile.get("protocol") != common["protocol"]
        or profile.get("measurement") != {
            "warmup": 50, "repetitions": 200, "interleaved": True, "synchronize_each": True,
        }
    ):
        raise GateError("profile contract drifted")
    artifact = profile.get("sample_artifact", {})
    sample_path = path.parent / str(artifact.get("path", ""))
    if not sample_path.is_file() or artifact.get("sha256") != sha256_file(sample_path):
        raise GateError("profile sample artifact is missing or changed")
    required = {f"{operator}_ms" for operator in OPERATORS} | {"source_window"}
    with np.load(sample_path, allow_pickle=False) as values:
        if not required.issubset(values.files):
            raise GateError("profile sample artifact is incomplete")
        samples = {operator: np.asarray(values[f"{operator}_ms"]) for operator in OPERATORS}
        source_window = np.asarray(values["source_window"])
    input_contract = profile.get("input", {})
    source_data = Path(profile.get("provenance", {}).get("source_data", "")).resolve()
    index_path = source_data / "sequence_index.json"
    train_path = source_data / "train.npz"
    if (
        not index_path.is_file()
        or not train_path.is_file()
        or profile.get("provenance", {}).get("sequence_index_sha256") != sha256_file(index_path)
        or sha256_file(index_path) != common["index_sha256"]
        or sha256_file(train_path) != common["train_sha256"]
    ):
        raise GateError("profile source data or index drifted")
    index = json.loads(index_path.read_text())
    if protocol_contract(index) != common["protocol"]:
        raise GateError("profile protocol does not reproduce from its source index")
    source_row = int(input_contract.get("source_row", -1))
    matching_sequences = [
        row for row in protocol_partitions(index)["selection"]["sequences"]
        if int(row["start"]) <= source_row < int(row["stop"])
    ]
    first_p15 = next(
        row for row in protocol_partitions(index)["selection"]["sequences"]
        if row["recording"].startswith("P15_")
    )
    if (
        len(matching_sequences) != 1
        or not matching_sequences[0]["recording"].startswith("P15_")
        or input_contract.get("recording") != matching_sequences[0]["recording"]
        or source_row != int(first_p15["start"])
    ):
        raise GateError("profile source row is not inside the claimed P15 recording")
    with np.load(train_path, allow_pickle=False) as values:
        expected_window = np.asarray(values["X"][source_row : source_row + 1])
    if (
        source_window.shape != (1, 3, 45, 21)
        or not np.array_equal(source_window, expected_window)
        or input_contract.get("shape") != list(source_window.shape)
        or input_contract.get("sha256") != _input_sha256(source_window)
    ):
        raise GateError("profile input does not reproduce from the frozen P15 window")
    for operator in OPERATORS:
        values = samples[operator]
        row = profile.get("runs", {}).get(operator, {})
        if values.shape != (200,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise GateError(f"invalid {operator} profile samples")
        config_path = Path(str(row.get("run", ""))) / "config.json"
        checkpoint_path = Path(str(row.get("run", ""))) / "best.pt"
        if (
            not config_path.is_file() or not checkpoint_path.is_file()
            or row.get("config_sha256") != sha256_file(config_path)
            or row.get("checkpoint_sha256") != sha256_file(checkpoint_path)
            or row.get("config_sha256") != endpoints[operator]["config_sha256"]
            or row.get("checkpoint_sha256") != endpoints[operator]["checkpoint_sha256"]
            or row.get("parameter_count") != endpoints[operator]["parameter_count"]
        ):
            raise GateError(f"{operator} profile run provenance drifted")
        _same_number(row.get("median_ms"), np.median(values), f"{operator}.median_ms")
        _same_number(row.get("p95_ms"), np.percentile(values, 95), f"{operator}.p95_ms")
    baseline = profile["runs"]["stgcn"]
    recomputed_ratios = {}
    for operator in ("ctr_static", "ctr_dynamic"):
        row = profile["runs"][operator]
        recomputed_ratios.update({
            f"{operator}_parameters": row["parameter_count"] / baseline["parameter_count"],
            f"{operator}_median_latency": row["median_ms"] / baseline["median_ms"],
            f"{operator}_p95_latency": row["p95_ms"] / baseline["p95_ms"],
        })
    for name, value in recomputed_ratios.items():
        _same_number(profile.get("ratios_vs_stgcn", {}).get(name), value, name)
    return profile, recomputed_ratios


def _deltas(candidate, baseline):
    result = {}
    for subset in ("fit", "selection", "mixed_window", "action_to_action"):
        result[subset] = {
            metric: candidate[subset][metric] - baseline[subset][metric]
            for metric in ("accuracy", "macro_f1")
            if candidate[subset][metric] is not None and baseline[subset][metric] is not None
        }
    return result


def endpoint_gate(endpoints, profile, ratios):
    dynamic = endpoints["ctr_dynamic"]
    static = endpoints["ctr_static"]
    baseline = endpoints["stgcn"]
    dynamic_vs_baseline = _deltas(dynamic["metrics"], baseline["metrics"])
    dynamic_vs_static = _deltas(dynamic["metrics"], static["metrics"])
    baseline_recordings = {
        row["recording"]: row for row in baseline["report"]["per_recording"]
    }
    recording_deltas = {}
    for row in dynamic["report"]["per_recording"]:
        name = row["recording"]
        candidate = row["metrics"]["mixed_window"]["accuracy"]
        control = baseline_recordings[name]["metrics"]["mixed_window"]["accuracy"]
        recording_deltas[name] = candidate - control
    subject_deltas = {}
    for subject in sorted({name[:3] for name in recording_deltas}):
        values = [value for name, value in recording_deltas.items() if name.startswith(subject)]
        subject_deltas[subject] = float(np.mean(values))
    dynamic_gap = dynamic["report"]["generalization_gap"]
    baseline_gap = baseline["report"]["generalization_gap"]
    dynamic_decay = dynamic["report"]["overfit"]["late_decay"]
    baseline_decay = baseline["report"]["overfit"]["late_decay"]
    checks = {
        "selection_accuracy_delta_at_least_0_01": dynamic_vs_baseline["selection"]["accuracy"] >= 0.01 - TOLERANCE,
        "selection_macro_f1_delta_at_least_0_01": dynamic_vs_baseline["selection"]["macro_f1"] >= 0.01 - TOLERANCE,
        "mixed_accuracy_delta_at_least_0_02": dynamic_vs_baseline["mixed_window"]["accuracy"] >= 0.02 - TOLERANCE,
        "dynamic_nonnegative_vs_static": all(
            dynamic_vs_static[subset][metric] >= -TOLERANCE
            for subset, metric in (("selection", "accuracy"), ("selection", "macro_f1"), ("mixed_window", "accuracy"))
        ),
        "mixed_nonnegative_on_3_of_4_recordings": sum(value >= -TOLERANCE for value in recording_deltas.values()) >= 3,
        "mixed_nonnegative_on_both_subjects": len(subject_deltas) == 2 and all(value >= -TOLERANCE for value in subject_deltas.values()),
        "generalization_gap_not_wider_by_0_02": dynamic_gap <= baseline_gap + 0.02 + TOLERANCE,
        "late_decay_guard": dynamic_decay <= baseline_decay + 0.02 + TOLERANCE,
        "static_dynamic_parameters_equal": static["parameter_count"] == dynamic["parameter_count"],
        "dynamic_parameter_ratio_at_most_1_10": ratios["ctr_dynamic_parameters"] <= 1.10 + TOLERANCE,
        "median_latency_ratio_at_most_1_50": ratios["ctr_dynamic_median_latency"] <= 1.50 + TOLERANCE,
        "p95_latency_ratio_at_most_1_75": ratios["ctr_dynamic_p95_latency"] <= 1.75 + TOLERANCE,
    }
    return {
        "artifact_version": ARTIFACT_VERSION,
        "seed": dynamic["report"]["seed"],
        "comparisons": {
            "ctr_dynamic_vs_stgcn": dynamic_vs_baseline,
            "ctr_dynamic_vs_ctr_static": dynamic_vs_static,
            "per_recording_mixed_accuracy_delta": recording_deltas,
            "per_subject_mixed_accuracy_delta": subject_deltas,
            "generalization_gap_delta": dynamic_gap - baseline_gap,
            "late_decay_delta": dynamic_decay - baseline_decay,
            "ratios_vs_stgcn": ratios,
        },
        "checks": checks,
        "passes": all(checks.values()),
        "decision": "run_downstream" if all(checks.values()) else "stop_encoder_branch",
    }


def load_downstream_audits(specs, endpoints, common):
    audits = {}
    common_grid = None
    for spec in specs:
        if "=" not in spec:
            raise GateError("--audit must use operator=path")
        operator, raw_path = spec.split("=", 1)
        if operator not in OPERATORS or operator in audits:
            raise GateError(f"unexpected or duplicate downstream operator: {operator}")
        path = Path(raw_path).resolve()
        audit = json.loads(path.read_text())
        prediction_path = _require_hashed_path(audit.get("provenance", {}).get("prediction", {}), "downstream predictions")
        report_path = _require_hashed_path(audit.get("provenance", {}).get("report", {}), "downstream report")
        index_path = _require_hashed_path(audit.get("provenance", {}).get("sequence_index", {}), "downstream sequence index")
        stream_report = json.loads(report_path.read_text())
        source_data = Path(
            audit.get("provenance", {}).get("source_data", "")
        ).resolve()
        if (
            stream_report.get("split") != "train_subject_selection"
            or stream_report.get("protocol") != common["protocol"]
            or stream_report.get("source_checkpoint_sha256") != endpoints[operator]["checkpoint_sha256"]
            or not source_data.is_dir()
            or source_data != common["source_data"]
            or sha256_file(index_path) != common["index_sha256"]
        ):
            raise GateError(f"{operator}: downstream report provenance drifted")
        temporal_run = Path(str(stream_report.get("run", ""))).resolve()
        embedding_data = Path(str(stream_report.get("embedding_data", ""))).resolve()
        temporal_config_path = temporal_run / "config.json"
        temporal_history_path = temporal_run / "history.json"
        temporal_checkpoint_path = temporal_run / "best.pt"
        temporal_last_path = temporal_run / "last.pt"
        embedding_config_path = embedding_data / "embedding_config.json"
        embedding_artifact_path = embedding_data / "train.npz"
        embedding_index_path = embedding_data / "sequence_index.json"
        required_paths = (
            temporal_config_path, temporal_history_path, temporal_checkpoint_path,
            temporal_last_path, embedding_config_path, embedding_artifact_path,
            embedding_index_path,
        )
        if any(not current.is_file() for current in required_paths):
            raise GateError(f"{operator}: downstream artifact chain is incomplete")
        temporal_config = json.loads(temporal_config_path.read_text())
        temporal_history = json.loads(temporal_history_path.read_text())
        embedding_config = json.loads(embedding_config_path.read_text())
        source_run = Path(str(embedding_config.get("source_run", ""))).resolve()
        if (
            temporal_config.get("data") is None
            or Path(temporal_config["data"]).resolve() != embedding_data
            or temporal_config.get("protocol") != common["protocol"]
            or temporal_config.get("seed") != common["seed"]
            or temporal_config.get("embedding_config") != embedding_config
            or temporal_config.get("embedding_artifact_sha256") != sha256_file(embedding_artifact_path)
            or temporal_config.get("sequence_index_sha256") != sha256_file(embedding_index_path)
            or len(temporal_history) != int(temporal_config.get("epochs", -1))
            or stream_report.get("temporal_checkpoint_sha256") != sha256_file(temporal_checkpoint_path)
            or Path(str(stream_report.get("embedding_data", ""))).resolve() != embedding_data
            or Path(str(stream_report.get("data", ""))).resolve() != common["source_data"]
            or index_path.resolve() != embedding_index_path.resolve()
            or embedding_config.get("protocol") != common["protocol"]
            or embedding_config.get("final_split_cached") is not False
            or Path(str(embedding_config.get("source_data", ""))).resolve() != common["source_data"]
            or source_run != endpoints[operator]["run"]
            or embedding_config.get("source_checkpoint_sha256") != endpoints[operator]["checkpoint_sha256"]
            or embedding_config.get("source_config_sha256") != endpoints[operator]["config_sha256"]
            or embedding_config.get("spatial_operator", "stgcn") != operator
            or embedding_config.get("source_model_parameter_count") != endpoints[operator]["parameter_count"]
            or embedding_config.get("sequence_index_sha256") != common["index_sha256"]
            or sha256_file(embedding_index_path) != common["index_sha256"]
        ):
            raise GateError(f"{operator}: downstream endpoint-to-temporal lineage drifted")
        with np.load(prediction_path, allow_pickle=False) as values:
            required = {
                "target_class_ids", "boundary_targets", "sequence_starts", "sequence_stops",
                "source_sequence_starts", "source_sequence_stops", "sequence_recordings",
            }
            if not required.issubset(values.files):
                raise GateError(f"{operator}: downstream prediction grid is incomplete")
            grid = {name: np.asarray(values[name]) for name in required}
        starts = common["sequences"]["selection_sequence_starts"]
        stops = common["sequences"]["selection_sequence_stops"]
        expected_grid = {
            "target_class_ids": np.concatenate([
                common["labels"][start:stop] for start, stop in zip(starts, stops)
            ]),
            "boundary_targets": np.concatenate([
                common["boundaries"][start:stop] for start, stop in zip(starts, stops)
            ]),
            "sequence_starts": common["sequences"]["selection_local_starts"],
            "sequence_stops": common["sequences"]["selection_local_stops"],
            "source_sequence_starts": starts,
            "source_sequence_stops": stops,
            "sequence_recordings": common["sequences"]["selection_sequence_recordings"],
        }
        if any(not np.array_equal(grid[name], expected_grid[name]) for name in grid):
            raise GateError(f"{operator}: downstream grid is not the frozen selection grid")
        if common_grid is None:
            common_grid = grid
        elif any(not np.array_equal(grid[name], common_grid[name]) for name in grid):
            raise GateError("downstream audits do not share the same target grid")
        reproduced = audit_stream_predictions(
            prediction_path,
            report_path,
            index_path,
            source_data,
            bootstrap_samples=1,
            seed=0,
        )
        metrics = reproduced.get("metrics", {}).get("deployed_decoded", {})
        if any(not np.isfinite(metrics.get(name, np.nan)) for name in ("f1_50", "frame_macro_f1", "edit_score")):
            raise GateError(f"{operator}: downstream audit metrics are incomplete")
        audits[operator] = metrics
    if set(audits) != set(OPERATORS):
        raise GateError(f"final gate requires exactly {OPERATORS} audits")
    return audits


def add_downstream_gate(result, audits):
    dynamic, static, baseline = (
        audits["ctr_dynamic"], audits["ctr_static"], audits["stgcn"]
    )
    checks = {
        "downstream_f1_50_delta_at_least_0_01": dynamic["f1_50"] - baseline["f1_50"] >= 0.01 - TOLERANCE,
        "downstream_f1_50_nonnegative_vs_static": dynamic["f1_50"] >= static["f1_50"] - TOLERANCE,
        "downstream_macro_f1_delta_at_least_minus_0_005": dynamic["frame_macro_f1"] - baseline["frame_macro_f1"] >= -0.005 - TOLERANCE,
        "downstream_edit_delta_at_least_minus_1_0": dynamic["edit_score"] - baseline["edit_score"] >= -1.0 - TOLERANCE,
    }
    result["comparisons"]["downstream_ctr_dynamic_vs_stgcn"] = {
        metric: dynamic[metric] - baseline[metric]
        for metric in ("f1_50", "frame_macro_f1", "edit_score")
    }
    result["comparisons"]["downstream_ctr_dynamic_vs_ctr_static"] = {
        metric: dynamic[metric] - static[metric]
        for metric in ("f1_50", "frame_macro_f1", "edit_score")
    }
    result["checks"].update(checks)
    result["passes"] = all(result["checks"].values())
    result["decision"] = "continue_to_seeds_1_2" if result["passes"] else "stop_encoder_branch"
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
    if not args.endpoint_only:
        result = add_downstream_gate(
            result, load_downstream_audits(args.audit, endpoints, common)
        )
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 19 encoder gate did not pass")
    print("PASS: Phase 19 encoder gate")


if __name__ == "__main__":
    main()
