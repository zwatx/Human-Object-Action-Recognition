"""Artifact-first diagnostics for causal stream predictions.

The audit deliberately works from saved predictions and source timelines.  It
does not run a model, so every result can be reproduced from the SHA256-tracked
inputs recorded in the output JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .causal_seg import boundary_aware_decode, endpoint_targets, window_context_buckets
from .stream_eval import (
    aggregate_frame_metrics,
    edit_score,
    f1_overlap_counts,
    prediction_timeline,
    timeline_to_segments,
)
from .stream_reporting import calibration_metrics, endpoint_subset_metrics


WINDOW_BUCKETS = (
    "background_only",
    "single_action_only",
    "background_plus_action",
    "multiple_action",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    """Write JSON beside its destination and replace it atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _f1(counts: Iterable[int]) -> float:
    true_positive, false_positive, false_negative = counts
    denominator = 2 * true_positive + false_positive + false_negative
    return 2 * true_positive / denominator if denominator else 0.0


def _ranking_metrics(targets: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Binary AUROC and average precision without an additional dependency."""

    targets = np.asarray(targets, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if targets.ndim != 1 or scores.shape != targets.shape:
        raise ValueError("actionness targets and scores must be aligned vectors")
    if not np.isfinite(scores).all():
        raise ValueError("actionness scores contain NaN or infinity")
    positives = int(targets.sum())
    negatives = int((~targets).sum())
    if not positives or not negatives:
        return {
            "positives": positives,
            "negatives": negatives,
            "auroc": None,
            "auprc": None,
        }

    order = np.argsort(-scores, kind="mergesort")
    ordered_targets = targets[order]
    ordered_scores = scores[order]
    # Evaluate at score-group boundaries so tied scores are handled together.
    group_ends = np.flatnonzero(
        np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    )
    true_positive = np.cumsum(ordered_targets)[group_ends]
    false_positive = (group_ends + 1) - true_positive
    tpr = np.r_[0.0, true_positive / positives]
    fpr = np.r_[0.0, false_positive / negatives]
    auroc = float(np.trapezoid(tpr, fpr))
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / positives
    auprc = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return {
        "positives": positives,
        "negatives": negatives,
        "auroc": auroc,
        "auprc": auprc,
    }


def _top_k(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    class_count = probabilities.shape[1]
    order = np.argsort(-probabilities, axis=1, kind="stable")
    return {
        f"top_{k}": float(np.mean(np.any(order[:, :k] == labels[:, None], axis=1)))
        for k in (1, 2, 3)
        if k <= class_count
    }


def _timeline_summary(gt: np.ndarray, prediction: np.ndarray, action_classes: int) -> dict[str, Any]:
    gt_segments = timeline_to_segments(gt)
    predicted_segments = timeline_to_segments(prediction)
    result = aggregate_frame_metrics(gt, prediction, action_classes)
    result["edit_score"] = float(edit_score(gt_segments, predicted_segments))
    result["f1_counts"] = {}
    for overlap in (0.10, 0.25, 0.50):
        counts = f1_overlap_counts(gt_segments, predicted_segments, overlap)
        result[f"f1_{int(overlap * 100)}"] = _f1(counts)
        result["f1_counts"][str(int(overlap * 100))] = {
            "tp": int(counts[0]), "fp": int(counts[1]), "fn": int(counts[2])
        }
    return result


def _combine_timeline_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    total_frames = sum(row[key]["frames"] for row in rows)
    action_classes = rows[0][key]["action_classes"] if rows else 0
    accuracy_correct = sum(row[key]["accuracy_correct"] for row in rows)
    bg_total = sum(row[key]["background_frames"] for row in rows)
    bg_fp = sum(row[key]["background_false_positives"] for row in rows)
    result: dict[str, Any] = {
        "frame_accuracy": accuracy_correct / total_frames if total_frames else 0.0,
        "bg_fp_rate": bg_fp / bg_total if bg_total else 0.0,
        "edit_score": float(np.mean([row[key]["edit_score"] for row in rows])) if rows else 0.0,
    }
    # Macro F1 cannot be averaged across recordings, so aggregate class counts.
    class_counts = np.zeros((action_classes + 1, 3), dtype=np.int64)
    for row in rows:
        class_counts += np.asarray(row[key]["class_counts"], dtype=np.int64)
    per_class_frame_f1 = []
    for true_positive, false_positive, false_negative in class_counts:
        per_class_frame_f1.append(_f1((true_positive, false_positive, false_negative)))
    result["frame_macro_f1"] = float(np.mean(per_class_frame_f1)) if per_class_frame_f1 else 0.0
    result["f1_counts"] = {}
    for overlap in (10, 25, 50):
        counts = [
            sum(row[key]["f1_counts"][str(overlap)][name] for row in rows)
            for name in ("tp", "fp", "fn")
        ]
        result[f"f1_{overlap}"] = _f1(counts)
        result["f1_counts"][str(overlap)] = dict(zip(("tp", "fp", "fn"), counts))
    return result


def _timeline_row(gt: np.ndarray, prediction: np.ndarray, action_classes: int) -> dict[str, Any]:
    summary = _timeline_summary(gt, prediction, action_classes)
    true = np.where(gt < 0, action_classes, gt)
    predicted = np.where(prediction < 0, action_classes, prediction)
    class_counts = []
    for class_id in range(action_classes + 1):
        true_positive = int(np.count_nonzero((true == class_id) & (predicted == class_id)))
        false_positive = int(np.count_nonzero((true != class_id) & (predicted == class_id)))
        false_negative = int(np.count_nonzero((true == class_id) & (predicted != class_id)))
        class_counts.append([true_positive, false_positive, false_negative])
    return {
        **summary,
        "frames": int(len(gt)),
        "accuracy_correct": int(np.count_nonzero(gt == prediction)),
        "background_frames": int(np.count_nonzero(gt < 0)),
        "background_false_positives": int(np.count_nonzero((gt < 0) & (prediction >= 0))),
        "class_counts": class_counts,
        "action_classes": action_classes,
    }


def _per_class_segments(
    segment_counts: dict[int, list[int]], labels: list[str] | None
) -> list[dict[str, Any]]:
    rows = []
    for class_id in sorted(segment_counts):
        true_positive, false_positive, false_negative = segment_counts[class_id]
        rows.append(
            {
                "class_id": class_id,
                "label": labels[class_id] if labels and class_id < len(labels) else None,
                "precision": true_positive / (true_positive + false_positive)
                if true_positive + false_positive else None,
                "recall": true_positive / (true_positive + false_negative)
                if true_positive + false_negative else None,
                "f1": _f1((true_positive, false_positive, false_negative)),
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
            }
        )
    return rows


def percentile_bootstrap(
    rows: list[dict[str, Any]], samples: int = 2000, seed: int = 0,
    unit: str = "recording",
) -> dict[str, Any]:
    """Recording-level percentile intervals for raw and deployed F1@50."""

    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    if unit not in ("recording", "subject"):
        raise ValueError("bootstrap unit must be recording or subject")
    if not rows:
        return {"unit": unit, "samples": samples, "seed": seed, "metrics": {}}
    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = row["recording"] if unit == "recording" else row.get(
            "subject", str(row["recording"]).split("_")[0]
        )
        clusters.setdefault(str(key), []).append(row)
    cluster_values = list(clusters.values())
    generator = np.random.default_rng(seed)
    values = {"raw_f1_50": [], "deployed_f1_50": []}
    for _ in range(samples):
        selected = [
            row
            for index in generator.integers(0, len(cluster_values), len(cluster_values))
            for row in cluster_values[index]
        ]
        for output_name, key in (("raw_f1_50", "raw"), ("deployed_f1_50", "deployed")):
            counts = [
                sum(row[key]["f1_counts"]["50"][name] for row in selected)
                for name in ("tp", "fp", "fn")
            ]
            values[output_name].append(_f1(counts))
    return {
        "unit": unit,
        "clusters": len(cluster_values),
        "method": "percentile",
        "samples": samples,
        "seed": seed,
        "metrics": {
            name: {
                "lower_2_5": float(np.percentile(metric_values, 2.5)),
                "upper_97_5": float(np.percentile(metric_values, 97.5)),
            }
            for name, metric_values in values.items()
        },
    }


def paired_bootstrap_deltas(
    candidate_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    samples: int = 2000,
    seed: int = 0,
    unit: str = "recording",
) -> dict[str, Any]:
    """Paired recording bootstrap for deployed F1@50 candidate minus baseline."""

    candidate = {row["recording"]: row for row in candidate_rows}
    baseline = {row["recording"]: row for row in baseline_rows}
    if len(candidate) != len(candidate_rows) or len(baseline) != len(baseline_rows):
        raise ValueError("paired bootstrap requires unique recording identifiers")
    if set(candidate) != set(baseline):
        missing = sorted(set(candidate) ^ set(baseline))
        raise ValueError(f"paired bootstrap recording sets differ: {missing}")
    recordings = sorted(candidate)
    if not recordings:
        raise ValueError("paired bootstrap needs at least one recording")
    if unit not in ("recording", "subject"):
        raise ValueError("bootstrap unit must be recording or subject")
    clusters: dict[str, list[str]] = {}
    for recording in recordings:
        key = recording if unit == "recording" else candidate[recording].get(
            "subject", recording.split("_")[0]
        )
        clusters.setdefault(str(key), []).append(recording)
    cluster_values = list(clusters.values())
    generator = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        selected = [
            recording
            for index in generator.integers(0, len(cluster_values), len(cluster_values))
            for recording in cluster_values[index]
        ]
        scores = []
        for source in (candidate, baseline):
            counts = [
                sum(source[recording]["deployed"]["f1_counts"]["50"][name] for recording in selected)
                for name in ("tp", "fp", "fn")
            ]
            scores.append(_f1(counts))
        deltas.append(scores[0] - scores[1])
    point_counts = []
    for source in (candidate, baseline):
        point_counts.append([
            sum(row["deployed"]["f1_counts"]["50"][name] for row in source.values())
            for name in ("tp", "fp", "fn")
        ])
    point_delta = _f1(point_counts[0]) - _f1(point_counts[1])
    return {
        "metric": "deployed_f1_50",
        "delta": "candidate_minus_baseline",
        "recordings": len(recordings),
        "unit": unit,
        "clusters": len(cluster_values),
        "samples": samples,
        "seed": seed,
        "point_estimate": point_delta,
        "lower_2_5": float(np.percentile(deltas, 2.5)),
        "upper_97_5": float(np.percentile(deltas, 97.5)),
    }


def _validate_paired_audit_contract(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> None:
    """Require paired audits to describe the same timelines and update grid."""

    candidate_provenance = candidate.get("provenance", {})
    baseline_provenance = baseline.get("provenance", {})
    if (
        candidate_provenance.get("sequence_index", {}).get("sha256")
        != baseline_provenance.get("sequence_index", {}).get("sha256")
    ):
        raise ValueError("paired audits use different sequence indexes")

    def stream_hashes(audit: dict[str, Any]) -> dict[str, str]:
        rows = audit.get("provenance", {}).get("source_streams", [])
        return {str(row.get("recording")): str(row.get("sha256")) for row in rows}

    if stream_hashes(candidate) != stream_hashes(baseline):
        raise ValueError("paired audits use different source timelines")
    for key in ("updates", "recordings", "classes", "background_id", "window", "stride"):
        if candidate.get("contract", {}).get(key) != baseline.get("contract", {}).get(key):
            raise ValueError(f"paired audits differ on contract field {key}")
    candidate_protocol = candidate.get("contract", {}).get("protocol")
    baseline_protocol = baseline.get("contract", {}).get("protocol")
    if candidate_protocol != baseline_protocol:
        raise ValueError("paired audits use different development protocols")

    def recording_shapes(audit: dict[str, Any]) -> dict[str, tuple[int, int]]:
        return {
            str(row["recording"]): (int(row["updates"]), int(row["frames"]))
            for row in audit.get("per_recording", [])
        }

    if recording_shapes(candidate) != recording_shapes(baseline):
        raise ValueError("paired audits use different recording shapes")


def _load_classes(index_path: Path, source_data: Path, background_id: int) -> list[str] | None:
    for parent in (index_path.parent, source_data):
        path = parent / "classes.json"
        if path.exists():
            classes = json.loads(path.read_text())
            labels = [str(row.get("label", row.get("id"))) for row in classes]
            if len(labels) <= background_id:
                raise ValueError(f"{path}: classes do not include background id {background_id}")
            return labels
    return None


def _index_rows(index_path: Path) -> dict[str, dict[str, Any]]:
    index = json.loads(index_path.read_text())
    if not isinstance(index.get("splits"), dict):
        raise ValueError(f"{index_path}: missing splits mapping")
    rows: dict[str, dict[str, Any]] = {}
    for split_rows in index["splits"].values():
        for row in split_rows:
            recording = str(row["recording"])
            if recording in rows:
                raise ValueError(f"{index_path}: duplicate recording {recording}")
            rows[recording] = row
    return rows


def audit_stream_predictions(
    prediction_path: Path,
    report_path: Path,
    index_path: Path,
    source_data: Path,
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
    bootstrap_unit: str = "recording",
    baseline_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and audit one Phase16-style prediction artifact."""

    prediction_path = prediction_path.resolve()
    report_path = report_path.resolve()
    index_path = index_path.resolve()
    source_data = source_data.resolve()
    for path in (prediction_path, report_path, index_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not source_data.is_dir():
        raise FileNotFoundError(source_data)

    report = json.loads(report_path.read_text())
    prediction_contract = report.get("prediction_artifact")
    if not isinstance(prediction_contract, dict):
        raise ValueError(f"{report_path}: missing prediction_artifact contract")
    if prediction_contract.get("path") != prediction_path.name:
        raise ValueError("report prediction artifact path does not match the audited file")

    required = {
        "artifact_version", "class_probabilities", "boundary_probabilities",
        "decoded_class_ids", "target_class_ids", "boundary_targets",
        "sequence_starts", "sequence_stops", "sequence_recordings", "background_id",
    }
    with np.load(prediction_path, allow_pickle=False) as values:
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"prediction artifact is missing arrays: {sorted(missing)}")
        artifact_version = int(np.asarray(values["artifact_version"]).item())
        probabilities = np.asarray(values["class_probabilities"], dtype=np.float64)
        boundary_probabilities = np.asarray(values["boundary_probabilities"], dtype=np.float64)
        deployed = np.asarray(values["decoded_class_ids"], dtype=np.int64)
        labels = np.asarray(values["target_class_ids"], dtype=np.int64)
        boundary_targets = np.asarray(values["boundary_targets"], dtype=np.float64)
        starts = np.asarray(values["sequence_starts"], dtype=np.int64)
        stops = np.asarray(values["sequence_stops"], dtype=np.int64)
        recordings = np.asarray(values["sequence_recordings"]).astype(str)
        background_id = int(np.asarray(values["background_id"]).item())
        source_starts = np.asarray(values["source_sequence_starts"], dtype=np.int64) if "source_sequence_starts" in values else None
        source_stops = np.asarray(values["source_sequence_stops"], dtype=np.int64) if "source_sequence_stops" in values else None

    length = len(labels)
    if artifact_version != int(prediction_contract.get("artifact_version", artifact_version)):
        raise ValueError("prediction artifact version disagrees with report")
    if int(prediction_contract.get("updates", length)) != length:
        raise ValueError("prediction update count disagrees with report")
    if probabilities.ndim != 2 or probabilities.shape[0] != length:
        raise ValueError("class probabilities must have shape (updates, classes)")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1.0, atol=1e-5):
        raise ValueError("class probabilities must be finite, nonnegative, and sum to one")
    if background_id != probabilities.shape[1] - 1:
        raise ValueError("Phase16 audit requires background to be the final class column")
    for name, array in (
        ("boundary probabilities", boundary_probabilities),
        ("decoded classes", deployed),
        ("target classes", labels),
        ("boundary targets", boundary_targets),
    ):
        if array.shape != (length,):
            raise ValueError(f"{name} must align with prediction updates")
    if not np.isfinite(boundary_probabilities).all() or np.any((boundary_probabilities < 0) | (boundary_probabilities > 1)):
        raise ValueError("boundary probabilities must lie in [0, 1]")
    if not np.all(np.isin(boundary_targets, (0.0, 1.0))):
        raise ValueError("boundary targets must be binary")
    if np.any(labels < 0) or np.any(labels >= probabilities.shape[1]) or np.any(deployed < 0) or np.any(deployed >= probabilities.shape[1]):
        raise ValueError("class ids are outside the probability columns")
    if not (starts.shape == stops.shape == recordings.shape):
        raise ValueError("sequence starts, stops, and recordings must align")
    if len(starts) == 0 or starts[0] != 0 or stops[-1] != length or np.any(stops <= starts) or np.any(starts[1:] != stops[:-1]):
        raise ValueError("prediction sequence slices must be contiguous and cover every update")
    if len(set(recordings.tolist())) != len(recordings):
        raise ValueError("prediction sequence recordings must be unique")
    if int(report.get("recordings", len(recordings))) != len(recordings):
        raise ValueError("prediction recording count disagrees with report")
    if (source_starts is None) != (source_stops is None):
        raise ValueError("source sequence starts and stops must be stored together")
    if source_starts is not None and not (
        source_starts.shape == source_stops.shape == recordings.shape
    ):
        raise ValueError("source sequence slices must align with recordings")

    sustain = int(report.get("decoder_sustain", report.get("sustain", 2)))
    boundary_threshold = float(report.get("boundary_threshold", 0.5))
    refractory = int(report.get("decoder_refractory_updates", 1))
    window = int(report.get("window", 45))
    raw = probabilities.argmax(axis=1).astype(np.int64)
    expected_deployed = np.empty_like(deployed)
    for start, stop in zip(starts, stops):
        expected_deployed[start:stop] = boundary_aware_decode(
            probabilities[start:stop], boundary_probabilities[start:stop],
            sustain=sustain, boundary_threshold=boundary_threshold,
            refractory_updates=refractory,
        )
    if not np.array_equal(deployed, expected_deployed):
        raise ValueError("stored decoded classes disagree with the report decoder contract")

    rows_by_recording = _index_rows(index_path)
    labels_text = _load_classes(index_path, source_data, background_id)
    source_hashes = []
    per_recording = []
    all_context = []
    segment_counts = {class_id: [0, 0, 0] for class_id in range(background_id)}
    oracle_keys = (
        "predicted_class_predicted_boundary",
        "predicted_class_gt_interval_boundary",
        "gt_endpoint_class_predicted_boundary",
        "gt_endpoint_class_gt_interval_boundary",
    )

    for sequence_index, (recording, start, stop) in enumerate(zip(recordings, starts, stops)):
        if recording not in rows_by_recording:
            raise ValueError(f"{recording}: absent from sequence index")
        index_row = rows_by_recording[recording]
        expected_length = int(index_row["stop"]) - int(index_row["start"])
        if stop - start != expected_length:
            raise ValueError(f"{recording}: prediction and index lengths differ")
        if source_starts is not None and (source_starts[sequence_index] != int(index_row["start"]) or source_stops[sequence_index] != int(index_row["stop"])):
            raise ValueError(f"{recording}: source sequence slice disagrees with index")
        stream_path = (source_data / str(index_row["stream"])).resolve()
        if not stream_path.is_file() or source_data not in stream_path.parents:
            raise ValueError(f"{recording}: unsafe or missing source stream {stream_path}")
        with np.load(stream_path, allow_pickle=False) as stream:
            if not {"gt", "ends"}.issubset(stream.files):
                raise ValueError(f"{recording}: source stream lacks gt or ends")
            if "recording" in stream and str(np.asarray(stream["recording"]).item()) != recording:
                raise ValueError(f"{recording}: source stream recording identity differs")
            if "window" in stream and int(np.asarray(stream["window"]).item()) != window:
                raise ValueError(f"{recording}: source stream window disagrees with report")
            if "stride" in stream and "stride" in report and int(np.asarray(stream["stride"]).item()) != int(report["stride"]):
                raise ValueError(f"{recording}: source stream stride disagrees with report")
            gt = np.asarray(stream["gt"], dtype=np.int64)
            ends = np.asarray(stream["ends"], dtype=np.int64)
        if ends.shape != (expected_length,):
            raise ValueError(f"{recording}: source stream update count differs")
        if int(index_row.get("updates", expected_length)) != expected_length:
            raise ValueError(f"{recording}: indexed update count is inconsistent")
        if int(index_row.get("frames", len(gt))) != len(gt):
            raise ValueError(f"{recording}: indexed frame count differs from source stream")
        if gt.ndim != 1 or (len(ends) and (ends[0] < 0 or ends[-1] >= len(gt))) or np.any(np.diff(ends) <= 0):
            raise ValueError(f"{recording}: source timeline or endpoint grid is invalid")
        expected_labels, expected_boundaries = endpoint_targets(gt, ends, background_id)
        if not np.array_equal(labels[start:stop], expected_labels):
            raise ValueError(f"{recording}: target classes disagree with source timeline")
        if not np.array_equal(boundary_targets[start:stop], expected_boundaries):
            raise ValueError(f"{recording}: interval-boundary targets disagree with source timeline")

        source_hashes.append({"recording": recording, "path": str(stream_path), "sha256": sha256_file(stream_path)})
        raw_updates = raw[start:stop]
        deployed_updates = deployed[start:stop]
        one_hot_gt = np.eye(probabilities.shape[1], dtype=np.float64)[expected_labels]
        class_sources = (probabilities[start:stop], one_hot_gt)
        boundary_sources = (boundary_probabilities[start:stop], expected_boundaries)
        decoded_oracles = []
        for class_source in class_sources:
            for boundary_source in boundary_sources:
                decoded_oracles.append(boundary_aware_decode(
                    class_source, boundary_source, sustain=sustain,
                    boundary_threshold=boundary_threshold,
                    refractory_updates=refractory,
                ))
        update_sets = {
            "raw": raw_updates,
            "deployed": deployed_updates,
            **dict(zip(oracle_keys, decoded_oracles)),
        }
        timeline_rows = {}
        for key, update_predictions in update_sets.items():
            timeline = prediction_timeline(
                len(gt), ends,
                np.where(update_predictions == background_id, -1, update_predictions),
            )
            timeline_rows[key] = _timeline_row(gt, timeline, background_id)
        context = window_context_buckets(gt, ends, window=window)
        all_context.append(context)
        gt_segments = timeline_to_segments(gt)
        predicted_segments = timeline_to_segments(
            prediction_timeline(len(gt), ends, np.where(deployed_updates == background_id, -1, deployed_updates))
        )
        for class_id in range(background_id):
            counts = f1_overlap_counts(
                [segment for segment in gt_segments if segment[0] == class_id],
                [segment for segment in predicted_segments if segment[0] == class_id],
                0.50,
            )
            for index, value in enumerate(counts):
                segment_counts[class_id][index] += int(value)
        per_recording.append({
            "recording": recording,
            "updates": int(stop - start),
            "frames": int(len(gt)),
            "window_content_counts": {
                bucket: int(np.count_nonzero(context == bucket)) for bucket in WINDOW_BUCKETS
            },
            **timeline_rows,
        })

    context = np.concatenate(all_context)
    endpoint_slices = {
        bucket: {
            "raw": endpoint_subset_metrics(labels, raw, context == bucket, probabilities.shape[1]),
            "deployed": endpoint_subset_metrics(labels, deployed, context == bucket, probabilities.shape[1]),
        }
        for bucket in WINDOW_BUCKETS
    }
    aggregate_raw = _combine_timeline_rows(per_recording, "raw")
    aggregate_deployed = _combine_timeline_rows(per_recording, "deployed")
    report_metric_rows = report.get("metrics")
    if not isinstance(report_metric_rows, list) or len(report_metric_rows) != 1:
        raise ValueError("report must contain exactly one deployed metrics row")
    persisted_metrics = report_metric_rows[0]
    if not np.isclose(
        float(persisted_metrics.get("f1_50", np.nan)),
        aggregate_deployed["f1_50"], rtol=0.0, atol=1e-12,
    ):
        raise ValueError("persisted report F1@50 disagrees with recomputed deployed F1@50")
    persisted_keys = (
        "recall_by_duration_bucket", "transition_recovery",
        "decoded_transition_events", "boundary_recall_by_transition_kind",
        "boundary_counts",
    )
    persisted_diagnostics = {
        key: persisted_metrics[key] for key in persisted_keys if key in persisted_metrics
    }
    calibration = persisted_metrics.get("calibration", {})
    if isinstance(calibration, dict) and "boundary" in calibration:
        persisted_diagnostics["boundary_calibration"] = calibration["boundary"]

    result: dict[str, Any] = {
        "artifact_version": 1,
        "scope": {
            "prediction_grid": "causal endpoint updates expanded forward to the next endpoint",
            "boundary_target": "binary state change anywhere since the previous endpoint; it is not an exact frame boundary",
            "oracle_limit": "the 2x2 oracle only replaces endpoint classes and/or interval-boundary indicators; it does not remove endpoint cadence or recover transitions after the final endpoint",
            "calibration": "probabilities produced directly from raw class logits before temporal decoding",
        },
        "provenance": {
            "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
            "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
            "sequence_index": {"path": str(index_path), "sha256": sha256_file(index_path)},
            "source_data": str(source_data),
            "source_streams": source_hashes,
        },
        "contract": {
            "prediction_artifact_version": artifact_version,
            "updates": length,
            "recordings": len(recordings),
            "classes": probabilities.shape[1],
            "background_id": background_id,
            "window": window,
            "stride": report.get("stride"),
            "protocol": report.get("protocol"),
            "decoder": {"sustain": sustain, "boundary_threshold": boundary_threshold, "refractory_updates": refractory},
        },
        "metrics": {
            "raw_argmax": aggregate_raw,
            "deployed_decoded": aggregate_deployed,
            "oracle_2x2": {key: _combine_timeline_rows(per_recording, key) for key in oracle_keys},
            "top_k_endpoint_accuracy": _top_k(probabilities, labels),
            "actionness": {
                "definition": "1 - background probability; positive when endpoint target is an action",
                **_ranking_metrics(labels != background_id, 1.0 - probabilities[:, background_id]),
            },
            "raw_logit_probability_calibration": calibration_metrics(probabilities, labels),
            "endpoint_by_window_content": endpoint_slices,
            "per_class_segment_iou_50": _per_class_segments(segment_counts, labels_text),
            "persisted_deployed_duration_transition_diagnostics": persisted_diagnostics,
        },
        "per_recording": per_recording,
        "bootstrap_95": percentile_bootstrap(
            per_recording, bootstrap_samples, seed, bootstrap_unit
        ),
    }
    if baseline_audit is not None:
        _validate_paired_audit_contract(result, baseline_audit)
        result["paired_baseline_delta_95"] = paired_bootstrap_deltas(
            per_recording,
            baseline_audit.get("per_recording", []),
            bootstrap_samples,
            seed,
            bootstrap_unit,
        )
        if isinstance(baseline_audit.get("_audit_file"), dict):
            result["provenance"]["paired_baseline_audit"] = baseline_audit[
                "_audit_file"
            ]
    return result
