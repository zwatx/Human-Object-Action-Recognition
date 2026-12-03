"""Label-only window-purity analysis for the registered model-recovery gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


ARTIFACT_VERSION = 1
TARGET_CLASSES = {
    2: "Take screwdriver",
    3: "Put down screwdriver",
    8: "Take component",
    9: "Put down component",
}
GATE_SUBJECTS = frozenset(
    {"P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12"}
)
AUDIT_SUBJECTS = frozenset({"P13", "P14"})
FORBIDDEN_SUBJECTS = frozenset({"P02", "P05", "P06", "P07", "P15", "P16"})
WINDOWS = (30, 45)
UPDATE_STRIDE = 5


class WindowPurityError(ValueError):
    """The label-only gate input or protocol violated its contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def causal_update_ends(length: int, stride: int = UPDATE_STRIDE) -> np.ndarray:
    if length < 1 or stride < 1:
        raise WindowPurityError("timeline length and stride must be positive")
    return np.arange(stride, length, stride, dtype=np.int64)


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "minimum": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(median(values)),
        "minimum": float(min(values)),
    }


def summarize_recording(
    gt: np.ndarray,
    segments: list[dict],
    *,
    window: int,
    stride: int = UPDATE_STRIDE,
) -> dict:
    gt = np.asarray(gt, dtype=np.int64)
    if gt.ndim != 1 or not len(gt):
        raise WindowPurityError("ground-truth timeline must be one-dimensional")
    if window < 1:
        raise WindowPurityError("window must be positive")

    ends = causal_update_ends(len(gt), stride)
    endpoint_labels = gt[ends]
    target_mask = np.isin(endpoint_labels, list(TARGET_CLASSES))
    target_ends = ends[target_mask]
    target_labels = endpoint_labels[target_mask]
    purities: dict[int, list[float]] = {
        class_id: [] for class_id in TARGET_CLASSES
    }
    mixed_by_class = {class_id: 0 for class_id in TARGET_CLASSES}

    for end, label_value in zip(target_ends, target_labels):
        label = int(label_value)
        start = max(0, int(end) - window + 1)
        history = gt[start : int(end) + 1]
        purities[label].append(float(np.mean(history == label)))
        action_labels = np.unique(history[history >= 0])
        mixed_by_class[label] += int(len(action_labels) >= 2)

    target_segments = [
        segment
        for segment in segments
        if int(segment.get("class_id", -1)) in TARGET_CLASSES
    ]
    retained = 0
    short_retained = 0
    short_total = 0
    onset_delays = []
    offset_delays = []
    for segment in target_segments:
        start = int(segment["start"])
        end = int(segment["end"])
        if end < start:
            raise WindowPurityError("target segment has a negative duration")
        covered = bool(np.any((ends >= start) & (ends <= end)))
        retained += int(covered)
        duration = end - start + 1
        if duration < 45:
            short_total += 1
            short_retained += int(covered)
        next_onset = ends[np.searchsorted(ends, start)] if np.any(ends >= start) else None
        next_offset = (
            ends[np.searchsorted(ends, end + 1)]
            if np.any(ends >= end + 1)
            else None
        )
        if next_onset is not None:
            onset_delays.append(int(next_onset) - start)
        if next_offset is not None:
            offset_delays.append(int(next_offset) - (end + 1))

    per_class = {}
    total_mixed = 0
    total_windows = 0
    all_purities = []
    for class_id, label in TARGET_CLASSES.items():
        values = purities[class_id]
        count = len(values)
        mixed = mixed_by_class[class_id]
        total_mixed += mixed
        total_windows += count
        all_purities.extend(values)
        per_class[str(class_id)] = {
            "label": label,
            "target_windows": count,
            "mixed_action_windows": mixed,
            "mixed_action_rate": mixed / count if count else None,
            "label_purity_ceiling": _distribution(values),
        }

    return {
        "window_frames": window,
        "stride_frames": stride,
        "target_windows": total_windows,
        "mixed_action_windows": total_mixed,
        "mixed_action_rate": (
            total_mixed / total_windows if total_windows else None
        ),
        "label_purity_ceiling": _distribution(all_purities),
        "per_class": per_class,
        "target_events": len(target_segments),
        "target_events_retained": retained,
        "target_event_retention": (
            retained / len(target_segments) if target_segments else None
        ),
        "short_target_events": short_total,
        "short_target_events_retained": short_retained,
        "short_target_event_retention": (
            short_retained / short_total if short_total else None
        ),
        "boundary_alignment_frames": {
            "onset_delay": _distribution(onset_delays),
            "offset_delay": _distribution(offset_delays),
            "maximum_possible_delay": stride - 1,
        },
    }


def _merge_recording_summaries(rows: list[dict], window: int) -> dict:
    if not rows:
        raise WindowPurityError("subject group has no recordings")
    per_class = {}
    total_windows = sum(int(row["target_windows"]) for row in rows)
    total_mixed = sum(int(row["mixed_action_windows"]) for row in rows)
    total_events = sum(int(row["target_events"]) for row in rows)
    retained_events = sum(int(row["target_events_retained"]) for row in rows)
    short_events = sum(int(row["short_target_events"]) for row in rows)
    retained_short = sum(int(row["short_target_events_retained"]) for row in rows)
    for class_id, label in TARGET_CLASSES.items():
        class_rows = [row["per_class"][str(class_id)] for row in rows]
        count = sum(int(row["target_windows"]) for row in class_rows)
        mixed = sum(int(row["mixed_action_windows"]) for row in class_rows)
        weighted_purity = sum(
            int(row["label_purity_ceiling"]["count"])
            * float(row["label_purity_ceiling"]["mean"] or 0.0)
            for row in class_rows
        )
        per_class[str(class_id)] = {
            "label": label,
            "target_windows": count,
            "mixed_action_windows": mixed,
            "mixed_action_rate": mixed / count if count else None,
            "label_purity_ceiling_mean": (
                weighted_purity / count if count else None
            ),
        }
    weighted_overall_purity = sum(
        int(row["label_purity_ceiling"]["count"])
        * float(row["label_purity_ceiling"]["mean"] or 0.0)
        for row in rows
    )
    onset_values = [
        float(row["boundary_alignment_frames"]["onset_delay"]["mean"])
        for row in rows
        if row["boundary_alignment_frames"]["onset_delay"]["mean"] is not None
    ]
    offset_values = [
        float(row["boundary_alignment_frames"]["offset_delay"]["mean"])
        for row in rows
        if row["boundary_alignment_frames"]["offset_delay"]["mean"] is not None
    ]
    return {
        "window_frames": window,
        "stride_frames": UPDATE_STRIDE,
        "recordings": len(rows),
        "target_windows": total_windows,
        "mixed_action_windows": total_mixed,
        "mixed_action_rate": (
            total_mixed / total_windows if total_windows else None
        ),
        "label_purity_ceiling_mean": (
            weighted_overall_purity / total_windows if total_windows else None
        ),
        "per_class": per_class,
        "target_events": total_events,
        "target_events_retained": retained_events,
        "target_event_retention": (
            retained_events / total_events if total_events else None
        ),
        "short_target_events": short_events,
        "short_target_events_retained": retained_short,
        "short_target_event_retention": (
            retained_short / short_events if short_events else None
        ),
        "boundary_alignment_frames": {
            "mean_onset_delay": float(np.mean(onset_values)),
            "mean_offset_delay": float(np.mean(offset_values)),
            "maximum_possible_delay": UPDATE_STRIDE - 1,
        },
    }


def _group_report(
    data_root: Path,
    sequences: list[dict],
    subjects: frozenset[str],
) -> dict:
    selected = [
        sequence
        for sequence in sequences
        if str(sequence["recording"])[:3] in subjects
    ]
    observed_subjects = {str(sequence["recording"])[:3] for sequence in selected}
    if observed_subjects != set(subjects):
        raise WindowPurityError(
            f"subject group is incomplete: expected={sorted(subjects)} "
            f"observed={sorted(observed_subjects)}"
        )
    rows_by_window = {window: [] for window in WINDOWS}
    source_streams = []
    for sequence in selected:
        stream_path = data_root / str(sequence["stream"])
        if not stream_path.is_file():
            raise WindowPurityError(f"source stream is missing: {stream_path}")
        with np.load(stream_path, allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"], dtype=np.int64)
            recording = str(np.asarray(stream["recording"]).item())
        if recording != str(sequence["recording"]):
            raise WindowPurityError(
                f"stream recording drifted for {sequence['recording']}"
            )
        expected_frames = sequence.get("frames")
        if expected_frames is not None and len(gt) != int(expected_frames):
            raise WindowPurityError(
                f"timeline length drifted for {sequence['recording']}"
            )
        for window in WINDOWS:
            rows_by_window[window].append(
                summarize_recording(
                    gt,
                    list(sequence["segments"]),
                    window=window,
                )
            )
        source_streams.append(
            {
                "path": stream_path.as_posix(),
                "sha256": sha256_file(stream_path),
            }
        )
    return {
        "subjects": sorted(subjects),
        "source_streams": source_streams,
        "windows": {
            str(window): _merge_recording_summaries(rows, window)
            for window, rows in rows_by_window.items()
        },
    }


def gate_decision(gate_group: dict) -> dict:
    window_30 = gate_group["windows"]["30"]
    window_45 = gate_group["windows"]["45"]
    mixed_45 = float(window_45["mixed_action_rate"])
    mixed_reduction = (
        (mixed_45 - float(window_30["mixed_action_rate"])) / mixed_45
        if mixed_45
        else 0.0
    )
    class_9_delta = (
        float(
            window_30["per_class"]["9"]["label_purity_ceiling_mean"]
        )
        - float(
            window_45["per_class"]["9"]["label_purity_ceiling_mean"]
        )
    )
    checks = {
        "mixed_action_rate_reduced_at_least_25_percent": (
            mixed_reduction >= 0.25
        ),
        "window30_retains_at_least_95_percent_target_events": (
            float(window_30["target_event_retention"]) >= 0.95
        ),
        "class9_label_purity_ceiling_improves_at_least_0_10": (
            class_9_delta >= 0.10
        ),
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "metrics": {
            "mixed_action_rate_relative_reduction": mixed_reduction,
            "window30_target_event_retention": window_30[
                "target_event_retention"
            ],
            "window30_short_target_event_retention": window_30[
                "short_target_event_retention"
            ],
            "class9_label_purity_ceiling_delta": class_9_delta,
        },
        "passed": passed,
        "training_authorized": passed,
        "decision": (
            "authorize_one_seed0_window30_stride5_run"
            if passed
            else "close_current_data_skeleton_development"
        ),
    }


def build_window_purity_report(data_root: Path) -> dict:
    data_root = Path(data_root)
    index_path = data_root / "sequence_index.json"
    if not index_path.is_file():
        raise WindowPurityError(f"sequence index is missing: {index_path}")
    index = json.loads(index_path.read_text())
    if index.get("protected_final_redacted") is not True:
        raise WindowPurityError("window gate requires a protected-final redacted index")
    sequences = list(index.get("splits", {}).get("screen", []))
    subjects = {str(sequence["recording"])[:3] for sequence in sequences}
    if subjects & FORBIDDEN_SUBJECTS or subjects != set(
        GATE_SUBJECTS | AUDIT_SUBJECTS
    ):
        raise WindowPurityError("screen split subject contract drifted")

    gate_group = _group_report(data_root, sequences, GATE_SUBJECTS)
    audit_group = _group_report(data_root, sequences, AUDIT_SUBJECTS)
    decision = gate_decision(gate_group)
    return {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "har_window30_vs45_label_purity_gate",
        "protocol": {
            "decision_subjects": sorted(GATE_SUBJECTS),
            "audit_only_subjects": sorted(AUDIT_SUBJECTS),
            "excluded_subjects": sorted(FORBIDDEN_SUBJECTS),
            "window_frames": list(WINDOWS),
            "stride_frames": UPDATE_STRIDE,
            "endpoint_grid": "stride, 2*stride, ... strictly before timeline end",
            "label_purity_ceiling": (
                "mean share of each causal trailing window equal to its "
                "endpoint target label"
            ),
            "mixed_action_window": (
                "at least two distinct non-background action labels in the "
                "causal trailing window"
            ),
            "target_event_retention": (
                "target segment contains at least one stride-5 causal update"
            ),
            "audit_only_excluded_from_decision": True,
        },
        "source": {
            "sequence_index": {
                "path": index_path.as_posix(),
                "sha256": sha256_file(index_path),
            },
            "protected_final_redacted": True,
        },
        "decision_fit": gate_group,
        "calibration_audit_only": audit_group,
        "gate": decision,
        "protected_final_opened": False,
        "selection_subjects_opened": False,
    }
