"""Shared aggregation for causal per-recording stream predictions."""

from __future__ import annotations

import numpy as np

from .causal_seg import (
    TRANSITION_KINDS,
    WINDOW_FRAMES,
    boundary_aware_decode,
    boundary_event_counts,
    duration_bucket_recall,
    endpoint_targets,
    transition_events,
    typed_transition_targets,
    window_context_buckets,
)
from .stream_eval import (
    F1_OVERLAPS,
    aggregate_frame_metrics,
    boundary_mask,
    decompose_errors,
    edit_score,
    f1_overlap_counts,
    onset_stats,
    prediction_timeline,
    timeline_to_segments,
)


def _add_counts(target, source):
    for key, value in source.items():
        target[key] += value


def calibration_metrics(probabilities, labels, bins=15):
    """Return multiclass Brier score and top-label calibration error."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.ndim != 2 or labels.shape != (len(probabilities),):
        raise ValueError("probabilities and labels must be aligned")
    if bins < 1 or (len(labels) and (labels.min() < 0 or labels.max() >= probabilities.shape[1])):
        raise ValueError("labels or calibration bin count are invalid")
    if not len(labels):
        return {"updates": 0, "accuracy": None, "mean_confidence": None,
                "brier": None, "ece": None, "nll": None, "bins": []}
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("class probabilities must sum to one")

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[labels]
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    nll = -np.mean(np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_rows = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        selected = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if selected.any():
            bin_accuracy = float(correct[selected].mean())
            bin_confidence = float(confidence[selected].mean())
            ece += selected.mean() * abs(bin_accuracy - bin_confidence)
            bin_rows.append(
                {
                    "lower": float(lower),
                    "upper": float(upper),
                    "updates": int(selected.sum()),
                    "accuracy": bin_accuracy,
                    "confidence": bin_confidence,
                }
            )
    return {
        "updates": int(len(labels)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "brier": float(brier),
        "ece": float(ece),
        "nll": float(nll),
        "bins": bin_rows,
    }


def binary_calibration_metrics(probabilities, targets, bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets).astype(np.int64)
    if probabilities.ndim != 1 or targets.shape != probabilities.shape:
        raise ValueError("binary probabilities and targets must be aligned vectors")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("binary probabilities must be between zero and one")
    return calibration_metrics(
        np.stack([1.0 - probabilities, probabilities], axis=1), targets, bins=bins
    )


def endpoint_subset_metrics(labels, predictions, selected, num_classes):
    """Endpoint accuracy and supported-class macro F1 for a window subset."""

    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    selected = np.asarray(selected, dtype=bool)
    if labels.shape != predictions.shape or selected.shape != labels.shape:
        raise ValueError("endpoint labels, predictions, and mask must align")
    labels, predictions = labels[selected], predictions[selected]
    if not len(labels):
        return {"updates": 0, "accuracy": None, "macro_f1": None}
    scores = []
    for class_id in range(num_classes):
        support = int(np.count_nonzero(labels == class_id))
        if not support:
            continue
        true_positive = int(np.count_nonzero((labels == class_id) & (predictions == class_id)))
        false_positive = int(np.count_nonzero((labels != class_id) & (predictions == class_id)))
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return {
        "updates": int(len(labels)),
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(np.mean(scores)) if scores else None,
    }


def transition_recovery_events(gt, ends, predictions, background_id, fps, sustain):
    """Measure recovery from exact frame transitions to deployed predictions."""

    gt = np.asarray(gt, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if ends.shape != predictions.shape:
        raise ValueError("transition recovery ends and predictions must align")
    if fps <= 0 or sustain < 1:
        raise ValueError("fps and sustain must be positive")
    rows = transition_events(gt, ends)
    deployed = np.full(len(gt), -10_000, dtype=np.int64)
    for index, end in enumerate(ends):
        stop = ends[index + 1] if index + 1 < len(ends) else len(gt)
        deployed[end:stop] = predictions[index]
    grouped = {kind: [] for kind in TRANSITION_KINDS}
    for position, event in enumerate(rows):
        next_frame = rows[position + 1]["frame"] if position + 1 < len(rows) else len(gt)
        old_label = background_id if event["before"] < 0 else event["before"]
        new_label = background_id if event["after"] < 0 else event["after"]
        start = event["update"]
        persistence_frames = 0
        for frame in range(event["frame"], next_frame):
            if deployed[frame] != old_label:
                break
            persistence_frames += 1
        stable_completion = None
        for index in range(start, len(ends) - sustain + 1):
            completion = index + sustain - 1
            if ends[completion] >= next_frame:
                break
            if np.all(predictions[index : completion + 1] == new_label):
                stable_completion = completion
                break
        grouped[event["kind"]].append(
            {
                "detected": stable_completion is not None,
                "latency_sec": None
                if stable_completion is None
                else (ends[stable_completion] - event["frame"]) / fps,
                "old_state_persistence_sec": persistence_frames / fps,
            }
        )
    return grouped


def decoded_transition_targets(predictions, background_id):
    """Infer typed transition events from consecutive deployed update states."""

    predictions = np.asarray(predictions, dtype=np.int64)
    if predictions.ndim != 1:
        raise ValueError("decoded predictions must be one-dimensional")
    targets = np.zeros((len(predictions), len(TRANSITION_KINDS)), dtype=np.float32)
    for index in range(1, len(predictions)):
        before, after = predictions[index - 1], predictions[index]
        if before == after:
            continue
        if before == background_id and after != background_id:
            targets[index, 0] = 1.0
        elif before != background_id and after == background_id:
            targets[index, 1] = 1.0
        else:
            targets[index, 2] = 1.0
    return targets


def summarize_transition_recovery(events):
    result = {}
    for kind in TRANSITION_KINDS:
        rows = events[kind]
        latencies = [row["latency_sec"] for row in rows if row["latency_sec"] is not None]
        persistence = [row["old_state_persistence_sec"] for row in rows]
        result[kind] = {
            "eligible_events": len(rows),
            "stable_detections": len(latencies),
            "stable_detection_rate": len(latencies) / len(rows) if rows else None,
            "latency_sec_median": float(np.median(latencies)) if latencies else None,
            "latency_sec_mean": float(np.mean(latencies)) if latencies else None,
            "old_state_persistence_sec_mean": float(np.mean(persistence))
            if persistence
            else None,
        }
    return result


def aggregate_stream_predictions(
    source_data,
    sequences,
    class_probabilities,
    boundary_probabilities,
    boundary_targets,
    num_action_classes,
    family_of,
    background_id,
    update_stride=15,
    fps=30.0,
    sustain=2,
    boundary_threshold=0.5,
    boundary_tolerance_updates=1,
    decoder_refractory_updates=1,
    boundary_tolerance_frames=15,
    typed_transition_probabilities=None,
    window_frames=WINDOW_FRAMES,
):
    """Aggregate aligned causal update predictions with the Phase16 metrics."""

    if not (
        len(sequences) == len(class_probabilities) == len(boundary_probabilities)
    ):
        raise ValueError("each sequence needs class and boundary predictions")
    if typed_transition_probabilities is None:
        typed_transition_probabilities = [None] * len(sequences)
    elif len(typed_transition_probabilities) != len(sequences):
        raise ValueError("each sequence needs typed transition predictions")
    all_gt, all_pred, edits = [], [], []
    f1_counts = {overlap: [0, 0, 0] for overlap in F1_OVERLAPS}
    decomposition = None
    onset = {
        "segments": 0,
        "detected": 0,
        "skipped_short_segments": 0,
        "latencies_sec": [],
        "latency_fracs": [],
    }
    boundary_counts = [0, 0, 0]
    duration_counts = {
        key: {"detected": 0, "segments": 0}
        for key in ("lt_1s", "1_to_2s", "2_to_4s", "ge_4s")
    }
    decoded_transition_counts = {
        kind: [0, 0, 0] for kind in TRANSITION_KINDS
    }
    boundary_recall_counts = {kind: [0, 0] for kind in TRANSITION_KINDS}
    typed_head_counts = {kind: [0, 0, 0] for kind in TRANSITION_KINDS}
    all_typed_probabilities = []
    all_typed_targets = []
    recovery_events = {kind: [] for kind in TRANSITION_KINDS}
    all_class_probabilities = []
    all_boundary_probabilities = []
    all_boundary_targets = []
    all_endpoint_labels = []
    all_update_predictions = []
    all_context_buckets = []
    flips = possible_flips = spurious_flips = stable_pairs = 0
    cadence_excluded_transitions = 0
    per_recording = []

    for sequence, class_probs, boundary_probs, typed_probs in zip(
        sequences,
        class_probabilities,
        boundary_probabilities,
        typed_transition_probabilities,
    ):
        start, stop = int(sequence["start"]), int(sequence["stop"])
        class_probs = np.asarray(class_probs)
        boundary_probs = np.asarray(boundary_probs)
        expected = stop - start
        if class_probs.shape[0] != expected or boundary_probs.shape != (expected,):
            raise ValueError(f"{sequence['recording']}: prediction length mismatch")
        decoded = boundary_aware_decode(
            class_probs,
            boundary_probs,
            sustain=sustain,
            boundary_threshold=boundary_threshold,
            refractory_updates=decoder_refractory_updates,
        )
        predictions = np.where(decoded == background_id, -1, decoded)
        with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
        if len(ends) != expected:
            raise ValueError(f"{sequence['recording']}: prepared stream drifted")
        endpoint_labels, _ = endpoint_targets(gt, ends, background_id)
        typed_targets = typed_transition_targets(gt, ends)
        if typed_probs is not None:
            typed_probs = np.asarray(typed_probs)
            if typed_probs.shape != typed_targets.shape:
                raise ValueError(
                    f"{sequence['recording']}: typed transition prediction shape mismatch"
                )
            all_typed_probabilities.append(typed_probs)
            all_typed_targets.append(typed_targets)
        if len(ends):
            cadence_excluded_transitions += int(
                np.count_nonzero(gt[ends[-1] + 1 :] != gt[ends[-1] : -1])
            )
        context_buckets = window_context_buckets(gt, ends, window=window_frames)
        decoded_typed_targets = decoded_transition_targets(decoded, background_id)
        all_class_probabilities.append(class_probs)
        all_boundary_probabilities.append(boundary_probs)
        all_boundary_targets.append(boundary_targets[start:stop])
        all_endpoint_labels.append(endpoint_labels)
        all_update_predictions.append(decoded)
        all_context_buckets.append(context_buckets)
        if len(decoded) > 1:
            changed_predictions = decoded[1:] != decoded[:-1]
            stable_truth = ~np.any(typed_targets[1:].astype(bool), axis=1)
            flips += int(np.count_nonzero(changed_predictions))
            possible_flips += len(decoded) - 1
            spurious_flips += int(np.count_nonzero(changed_predictions & stable_truth))
            stable_pairs += int(np.count_nonzero(stable_truth))
        current_recovery = transition_recovery_events(
            gt, ends, decoded, background_id, fps, sustain
        )
        for kind in TRANSITION_KINDS:
            recovery_events[kind].extend(current_recovery[kind])

        timeline = prediction_timeline(len(gt), ends, predictions)
        all_gt.append(gt)
        all_pred.append(timeline)
        gt_segments = timeline_to_segments(gt)
        pred_segments = timeline_to_segments(timeline)
        edits.append(edit_score(gt_segments, pred_segments))
        current_f1_counts = {}
        for overlap in F1_OVERLAPS:
            counts = f1_overlap_counts(gt_segments, pred_segments, overlap)
            current_f1_counts[str(int(overlap * 100))] = {
                "tp": counts[0], "fp": counts[1], "fn": counts[2]
            }
            for index, value in enumerate(counts):
                f1_counts[overlap][index] += value
        current_decomposition = decompose_errors(
            gt, timeline, boundary_mask(gt, boundary_tolerance_frames), family_of
        )
        if decomposition is None:
            decomposition = current_decomposition
        else:
            _add_counts(decomposition, current_decomposition)
        current_onset = onset_stats(
            sequence["segments"], ends, predictions, update_stride, sustain, fps
        )
        for key in ("segments", "detected", "skipped_short_segments"):
            onset[key] += current_onset[key]
        onset["latencies_sec"].extend(current_onset["latencies_sec"])
        onset["latency_fracs"].extend(current_onset["latency_fracs"])
        current_boundary = boundary_event_counts(
            boundary_targets[start:stop],
            boundary_probs,
            threshold=boundary_threshold,
            tolerance=boundary_tolerance_updates,
        )
        for index, value in enumerate(current_boundary):
            boundary_counts[index] += value
        for kind_index, kind in enumerate(TRANSITION_KINDS):
            recall_counts = boundary_event_counts(
                typed_targets[:, kind_index],
                boundary_probs,
                threshold=boundary_threshold,
                tolerance=boundary_tolerance_updates,
            )
            boundary_recall_counts[kind][0] += recall_counts[0]
            boundary_recall_counts[kind][1] += recall_counts[2]
            decoded_counts = boundary_event_counts(
                typed_targets[1:, kind_index],
                decoded_typed_targets[1:, kind_index],
                threshold=0.5,
                tolerance=boundary_tolerance_updates,
            )
            for index, value in enumerate(decoded_counts):
                decoded_transition_counts[kind][index] += value
            if typed_probs is not None:
                head_counts = boundary_event_counts(
                    typed_targets[:, kind_index],
                    typed_probs[:, kind_index],
                    threshold=boundary_threshold,
                    tolerance=boundary_tolerance_updates,
                )
                for index, value in enumerate(head_counts):
                    typed_head_counts[kind][index] += value
        current_duration = duration_bucket_recall(
            sequence["segments"], ends, predictions, sustain=sustain, fps=fps
        )
        for key, values in current_duration.items():
            duration_counts[key]["detected"] += values["detected"]
            duration_counts[key]["segments"] += values["segments"]
        per_recording.append(
            {
                "recording": sequence["recording"],
                "updates": expected,
                "boundary_events": {
                    "tp": current_boundary[0],
                    "fp": current_boundary[1],
                    "fn": current_boundary[2],
                },
                "edit_score": edits[-1],
                "f1_counts": current_f1_counts,
                "window_context_counts": {
                    bucket: int(np.count_nonzero(context_buckets == bucket))
                    for bucket in (
                        "background_only",
                        "single_action_only",
                        "background_plus_action",
                        "multiple_action",
                    )
                },
            }
        )

    metrics = aggregate_frame_metrics(
        np.concatenate(all_gt), np.concatenate(all_pred), num_action_classes
    )
    metrics["threshold"] = 0.0
    metrics["edit_score"] = float(np.mean(edits))
    for overlap, (true_positive, false_positive, false_negative) in f1_counts.items():
        denominator = 2 * true_positive + false_positive + false_negative
        metrics[f"f1_{int(overlap * 100)}"] = (
            2 * true_positive / denominator if denominator else 0.0
        )
    metrics["segments"] = onset["segments"]
    metrics["detected_segments"] = onset["detected"]
    metrics["detection_rate"] = (
        onset["detected"] / onset["segments"] if onset["segments"] else 0.0
    )
    metrics["skipped_short_segments"] = onset["skipped_short_segments"]
    metrics["latency_sec_median"] = (
        float(np.median(onset["latencies_sec"])) if onset["latencies_sec"] else None
    )
    metrics["latency_sec_mean"] = (
        float(np.mean(onset["latencies_sec"])) if onset["latencies_sec"] else None
    )
    metrics["latency_fraction_median"] = (
        float(np.median(onset["latency_fracs"])) if onset["latency_fracs"] else None
    )
    metrics["error_decomposition"] = decomposition
    denominator = 2 * boundary_counts[0] + boundary_counts[1] + boundary_counts[2]
    metrics["boundary_f1"] = 2 * boundary_counts[0] / denominator if denominator else 0.0
    metrics["boundary_counts"] = {
        "tp": boundary_counts[0],
        "fp": boundary_counts[1],
        "fn": boundary_counts[2],
    }
    metrics["recall_by_duration_bucket"] = {
        key: {
            **values,
            "recall": values["detected"] / values["segments"]
            if values["segments"]
            else None,
        }
        for key, values in duration_counts.items()
    }
    class_probs = np.concatenate(all_class_probabilities)
    boundary_probs = np.concatenate(all_boundary_probabilities)
    endpoint_labels = np.concatenate(all_endpoint_labels)
    update_predictions = np.concatenate(all_update_predictions)
    context_buckets = np.concatenate(all_context_buckets)
    metrics["calibration"] = {
        "class": calibration_metrics(class_probs, endpoint_labels),
        "boundary": binary_calibration_metrics(
            boundary_probs, np.concatenate(all_boundary_targets)
        ),
    }
    metrics["endpoint_by_window_content"] = {
        bucket: endpoint_subset_metrics(
            endpoint_labels,
            update_predictions,
            context_buckets == bucket,
            num_action_classes + 1,
        )
        for bucket in (
            "background_only",
            "single_action_only",
            "background_plus_action",
            "multiple_action",
        )
    }
    metrics["update_flip_rate_per_100"] = (
        100.0 * flips / possible_flips if possible_flips else 0.0
    )
    metrics["spurious_flip_rate_per_100_stable_pairs"] = (
        100.0 * spurious_flips / stable_pairs if stable_pairs else 0.0
    )
    metrics["cadence_excluded_transitions_after_final_update"] = cadence_excluded_transitions
    metrics["transition_recovery"] = summarize_transition_recovery(recovery_events)
    metrics["boundary_recall_by_transition_kind"] = {}
    for kind, (true_positive, false_negative) in boundary_recall_counts.items():
        metrics["boundary_recall_by_transition_kind"][kind] = {
            "recall": true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else None,
            "tp": true_positive,
            "fn": false_negative,
        }
    metrics["decoded_transition_events"] = {}
    for kind, (true_positive, false_positive, false_negative) in decoded_transition_counts.items():
        denominator = 2 * true_positive + false_positive + false_negative
        metrics["decoded_transition_events"][kind] = {
            "f1": 2 * true_positive / denominator if denominator else 0.0,
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        }
    if all_typed_probabilities:
        flat_typed_probabilities = np.concatenate(all_typed_probabilities)
        flat_typed_targets = np.concatenate(all_typed_targets)
        metrics["typed_head_transition_events"] = {}
        metrics["typed_head_calibration"] = {}
        for kind_index, kind in enumerate(TRANSITION_KINDS):
            true_positive, false_positive, false_negative = typed_head_counts[kind]
            denominator = 2 * true_positive + false_positive + false_negative
            metrics["typed_head_transition_events"][kind] = {
                "f1": 2 * true_positive / denominator if denominator else 0.0,
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
            }
            metrics["typed_head_calibration"][kind] = binary_calibration_metrics(
                flat_typed_probabilities[:, kind_index],
                flat_typed_targets[:, kind_index],
            )
    return metrics, per_recording
