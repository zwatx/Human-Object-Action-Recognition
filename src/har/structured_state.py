"""Versioned structured-state readout over frozen causal predictions."""

from __future__ import annotations

import numpy as np

from .action_progress import (
    completion_event_metrics,
    decode_completion_events,
    interval_metrics,
    phase_ids,
    regression_metrics,
)
from .structured_contract import validate_contract
from .structured_reporting import structured_component_metrics


ARTIFACT_VERSION = 1
STATE_SCHEMA = "har_structured_state_v1"
PHASE_NAMES = np.asarray(["starting", "ongoing", "finishing"], dtype=object)
UPDATE_KEYS = frozenset(
    {
        "schema_version",
        "recording",
        "timestamp_seconds",
        "source_class_id",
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


def _aligned_vectors(**values):
    arrays = {name: np.asarray(value) for name, value in values.items()}
    if any(array.ndim != 1 for array in arrays.values()):
        raise ValueError("structured-state inputs must be one-dimensional")
    if len({len(array) for array in arrays.values()}) > 1:
        raise ValueError("structured-state inputs must align")
    return arrays


def _validate_timestamps(recordings, timestamps):
    if not np.isfinite(timestamps).all() or np.any(timestamps < 0):
        raise ValueError("timestamps must be finite and nonnegative")
    last = {}
    for recording, timestamp in zip(recordings, timestamps):
        key = str(recording)
        if not key:
            raise ValueError("recording ids must be non-empty")
        if key in last and float(timestamp) <= last[key]:
            raise ValueError(f"timestamps are not strictly increasing for {key}")
        last[key] = float(timestamp)


def _event_name(previous_class, class_id, boundary, completion, background_id):
    if completion:
        return "completion"
    if not boundary:
        return "none"
    if class_id == background_id:
        return "offset"
    if previous_class is None or previous_class == background_id:
        return "onset"
    if previous_class != class_id:
        return "transition"
    return "boundary"


def build_structured_state(
    contract: dict,
    *,
    recordings,
    timestamps_seconds,
    class_ids,
    class_confidence,
    boundary_probabilities,
    progress_mean,
    progress_lower,
    progress_upper,
    remaining_seconds,
    completion_probabilities,
    completion_events=None,
    background_id=13,
    class_abstain_threshold=0.0,
    boundary_threshold=0.5,
    completion_threshold=0.5,
    completion_rise_lookback_updates=1,
    completion_refractory_updates=1,
) -> dict:
    """Construct immutable per-update records from aligned causal predictions."""

    validate_contract(contract)
    arrays = _aligned_vectors(
        recordings=recordings,
        timestamps=np.asarray(timestamps_seconds, dtype=np.float64),
        class_ids=class_ids,
        class_confidence=np.asarray(class_confidence, dtype=np.float64),
        boundary=np.asarray(boundary_probabilities, dtype=np.float64),
        progress_mean=np.asarray(progress_mean, dtype=np.float64),
        progress_lower=np.asarray(progress_lower, dtype=np.float64),
        progress_upper=np.asarray(progress_upper, dtype=np.float64),
        remaining=np.asarray(remaining_seconds, dtype=np.float64),
        completion=np.asarray(completion_probabilities, dtype=np.float64),
    )
    recordings_array = arrays["recordings"]
    timestamps = arrays["timestamps"]
    decoded = arrays["class_ids"]
    if not np.issubdtype(decoded.dtype, np.integer):
        raise ValueError("decoded class ids must be integers")
    if len(decoded) and (decoded.min() < 0 or decoded.max() >= len(contract["meta_classes"])):
        raise ValueError("decoded class id has no structured mapping")
    if background_id != 13:
        raise ValueError("background id drifted from the frozen contract")
    _validate_timestamps(recordings_array, timestamps)

    for name in ("class_confidence", "boundary", "completion"):
        values = arrays[name]
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{name} values must be finite and between zero and one")
    for name, threshold in (
        ("class abstain", class_abstain_threshold),
        ("boundary", boundary_threshold),
        ("completion", completion_threshold),
    ):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"{name} threshold must be between zero and one")
    if completion_rise_lookback_updates < 0 or completion_refractory_updates < 0:
        raise ValueError("completion decoder lookback and refractory must be nonnegative")

    decoded_completion = np.zeros(len(decoded), dtype=bool)
    for recording in dict.fromkeys(str(value) for value in recordings_array):
        selected = np.asarray(
            [str(value) == recording for value in recordings_array], dtype=bool
        )
        decoded_completion[selected] = decode_completion_events(
            arrays["completion"][selected],
            decoded[selected],
            background_id,
            threshold=completion_threshold,
            rise_lookback_updates=completion_rise_lookback_updates,
            refractory_updates=completion_refractory_updates,
        )
    if completion_events is not None:
        supplied = np.asarray(completion_events)
        if supplied.shape != decoded.shape or supplied.ndim != 1:
            raise ValueError("supplied completion events must align")
        if supplied.dtype.kind not in {"b", "i", "u"} or np.any(
            (supplied != 0) & (supplied != 1)
        ):
            raise ValueError("supplied completion events must be boolean")
        if not np.array_equal(supplied.astype(bool), decoded_completion):
            raise ValueError("supplied completion events disagree with the registered decoder")

    active = decoded != background_id
    for name in ("progress_mean", "progress_lower", "progress_upper", "remaining"):
        if not np.isfinite(arrays[name][active]).all():
            raise ValueError(f"active {name} values must be finite")
    mean = arrays["progress_mean"]
    lower = arrays["progress_lower"]
    upper = arrays["progress_upper"]
    remaining = arrays["remaining"]
    if np.any(
        active
        & (
            (lower < 0)
            | (lower > mean)
            | (mean > upper)
            | (upper > 1)
            | (remaining < 0)
        )
    ):
        raise ValueError("active progress interval or remaining time is invalid")

    actor = contract["fixed_fields"]["actor_role"]["value"]
    meta = {int(row["id"]): row for row in contract["meta_classes"]}
    updates = []
    previous_by_recording = {}
    for index in range(len(decoded)):
        recording = str(recordings_array[index])
        class_id = int(decoded[index])
        fields = meta[class_id]["fields"]
        is_background = class_id == background_id
        confidence = float(arrays["class_confidence"][index])
        object_class = fields["object_class"]["value"]
        if is_background:
            abstain_reason = "background"
        elif confidence < class_abstain_threshold:
            abstain_reason = "low_class_confidence"
        elif object_class == "unknown":
            abstain_reason = "unsupported_object"
        else:
            abstain_reason = "none"

        boundary = bool(arrays["boundary"][index] >= boundary_threshold)
        completion = bool(decoded_completion[index])
        event = _event_name(
            previous_by_recording.get(recording),
            class_id,
            boundary,
            completion,
            background_id,
        )
        previous_by_recording[recording] = class_id
        if is_background:
            output_mean = output_lower = output_upper = output_remaining = float("nan")
            phase = "none"
        else:
            output_mean = float(mean[index])
            output_lower = float(lower[index])
            output_upper = float(upper[index])
            output_remaining = float(remaining[index])
            phase = str(PHASE_NAMES[int(phase_ids([output_mean])[0])])
        updates.append(
            {
                "schema_version": ARTIFACT_VERSION,
                "recording": recording,
                "timestamp_seconds": float(timestamps[index]),
                "source_class_id": class_id,
                "actor_role": actor,
                "verb_family": fields["verb_family"]["value"],
                "object_class": object_class,
                "progress_mean": output_mean,
                "progress_lower": output_lower,
                "progress_upper": output_upper,
                "remaining_time_seconds": output_remaining,
                "action_phase": phase,
                "event": event,
                "confidence": confidence,
                "boundary_probability": float(arrays["boundary"][index]),
                "completion_probability": float(arrays["completion"][index]),
                "abstain_reason": abstain_reason,
            }
        )
    if any(set(update) != UPDATE_KEYS for update in updates):
        raise ValueError("structured-state update schema drifted")
    return {
        "artifact_version": ARTIFACT_VERSION,
        "state_schema": STATE_SCHEMA,
        "updates": updates,
    }


def _macro_f1(labels, predictions):
    classes = sorted(set(labels.tolist()))
    scores = []
    for class_id in classes:
        true_positive = int(
            np.count_nonzero((labels == class_id) & (predictions == class_id))
        )
        false_positive = int(
            np.count_nonzero((labels != class_id) & (predictions == class_id))
        )
        false_negative = int(
            np.count_nonzero((labels == class_id) & (predictions != class_id))
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else None


def _completion_metrics_by_recording(targets, events, recordings, tolerance):
    counts = {"tp": 0, "fp": 0, "fn": 0}
    for recording in sorted(set(recordings.tolist())):
        selected = recordings == recording
        row = completion_event_metrics(
            targets[selected],
            events[selected].astype(np.float32),
            threshold=0.5,
            tolerance=tolerance,
        )
        for key in counts:
            counts[key] += row[key]
    precision = (
        counts["tp"] / (counts["tp"] + counts["fp"])
        if counts["tp"] + counts["fp"]
        else 0.0
    )
    recall = (
        counts["tp"] / (counts["tp"] + counts["fn"])
        if counts["tp"] + counts["fn"]
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        **counts,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def structured_state_metrics(
    contract: dict,
    *,
    recordings,
    target_class_ids,
    predicted_class_ids,
    target_progress,
    target_remaining_seconds,
    target_completion,
    predicted_progress,
    predicted_progress_lower,
    predicted_progress_upper,
    predicted_remaining_seconds,
    predicted_completion_events,
    background_id=13,
    completion_tolerance=1,
) -> dict:
    """Evaluate the structured readout while reusing the frozen R5 metrics."""

    validate_contract(contract)
    arrays = _aligned_vectors(
        recordings=recordings,
        target_class_ids=target_class_ids,
        predicted_class_ids=predicted_class_ids,
        target_progress=np.asarray(target_progress, dtype=np.float64),
        target_remaining=np.asarray(target_remaining_seconds, dtype=np.float64),
        target_completion=np.asarray(target_completion, dtype=np.float64),
        predicted_progress=np.asarray(predicted_progress, dtype=np.float64),
        lower=np.asarray(predicted_progress_lower, dtype=np.float64),
        upper=np.asarray(predicted_progress_upper, dtype=np.float64),
        predicted_remaining=np.asarray(predicted_remaining_seconds, dtype=np.float64),
        completion_event=np.asarray(predicted_completion_events),
    )
    labels = arrays["target_class_ids"]
    predictions = arrays["predicted_class_ids"]
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(
        predictions.dtype, np.integer
    ):
        raise ValueError("state metric class ids must be integers")
    if len(labels) and (
        labels.min() < 0
        or predictions.min() < 0
        or labels.max() >= 14
        or predictions.max() >= 14
    ):
        raise ValueError("state metric class id has no structured mapping")
    if background_id != 13:
        raise ValueError("background id drifted from the frozen contract")
    if not np.isfinite(arrays["target_completion"]).all():
        raise ValueError("completion targets must be finite")
    if arrays["completion_event"].dtype.kind not in {"b", "i", "u"} or np.any(
        (arrays["completion_event"] != 0) & (arrays["completion_event"] != 1)
    ):
        raise ValueError("predicted completion events must be boolean")

    active = (
        (labels != background_id)
        & np.isfinite(arrays["target_progress"])
        & np.isfinite(arrays["target_remaining"])
    )
    for name in ("predicted_progress", "lower", "upper", "predicted_remaining"):
        if not np.isfinite(arrays[name][active]).all():
            raise ValueError(f"active {name} values must be finite")
    if np.any(
        active
        & (
            (arrays["lower"] < 0)
            | (arrays["lower"] > arrays["predicted_progress"])
            | (arrays["predicted_progress"] > arrays["upper"])
            | (arrays["upper"] > 1)
            | (arrays["predicted_remaining"] < 0)
        )
    ):
        raise ValueError("predicted progress interval or remaining time is invalid")

    true_phase = phase_ids(arrays["target_progress"][active])
    predicted_phase = phase_ids(arrays["predicted_progress"][active])
    phase = {
        "eligible": int(active.sum()),
        "accuracy": float(np.mean(true_phase == predicted_phase)) if active.any() else None,
        "macro_f1": _macro_f1(true_phase, predicted_phase),
    }
    regression = regression_metrics(
        arrays["target_progress"],
        arrays["target_remaining"],
        arrays["predicted_progress"],
        arrays["predicted_remaining"],
        active,
    )
    interval = interval_metrics(
        arrays["target_progress"], arrays["lower"], arrays["upper"], active
    )
    completion = _completion_metrics_by_recording(
        arrays["target_completion"],
        arrays["completion_event"].astype(bool),
        arrays["recordings"],
        completion_tolerance,
    )
    return {
        "components": structured_component_metrics(
            labels, predictions, arrays["recordings"], contract
        ),
        "phase": phase,
        "progress": {**regression, "interval": interval},
        "completion_event": completion,
    }
