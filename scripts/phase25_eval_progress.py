#!/usr/bin/env python3
"""Evaluate a Phase 25 progress head on P13/P14 calibration subjects only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from har.action_progress import (
    ARTIFACT_VERSION,
    CausalProgressHead,
    apply_isotonic_clock,
    completion_event_metrics,
    decode_completion_events,
    duration_clock,
    interval_metrics,
    monotonic_progress,
    regression_metrics,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import CALIBRATION_SUBJECTS
from har.train import get_device
from phase25_train_progress import validate_cache


BATCH_SIZE = 512
INTERVAL_COVERAGE = 0.80
COMPLETION_THRESHOLD = 0.5
COMPLETION_TOLERANCE_UPDATES = 1
COMPLETION_RISE_LOOKBACK_UPDATES = 1
COMPLETION_REFRACTORY_UPDATES = 1
COMPLETION_DECODER_CONFIG = {
    "name": "active_exit_rising_edge_v1",
    "threshold": COMPLETION_THRESHOLD,
    "rise_lookback_updates": COMPLETION_RISE_LOOKBACK_UPDATES,
    "refractory_updates": COMPLETION_REFRACTORY_UPDATES,
    "reset_scope": "recording",
}


def load_calibration_arrays(data: Path) -> dict[str, np.ndarray | int]:
    with np.load(Path(data) / "calibration.npz", allow_pickle=False) as values:
        required = {
            "artifact_version",
            "features",
            "class_probabilities",
            "boundary_probabilities",
            "decoded_class_ids",
            "decoded_age_seconds",
            "target_progress",
            "target_remaining_seconds",
            "active_mask",
            "completion_targets",
            "target_class_ids",
            "boundary_targets",
            "update_frames",
            "sequence_starts",
            "sequence_stops",
            "sequence_recordings",
            "background_id",
        }
        missing = required - set(values.files)
        if missing:
            raise ValueError(
                f"calibration progress cache is missing arrays: {sorted(missing)}"
            )
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != ARTIFACT_VERSION:
        raise ValueError("calibration progress artifact version drifted")
    features = arrays["features"]
    rows = len(features)
    if features.shape != (rows, 143) or not np.isfinite(features).all():
        raise ValueError("calibration progress features are invalid")
    expected_shapes = {
        "class_probabilities": (rows, 14),
        **{
            name: (rows,)
            for name in (
                "boundary_probabilities",
                "decoded_class_ids",
                "decoded_age_seconds",
                "target_progress",
                "target_remaining_seconds",
                "active_mask",
                "completion_targets",
                "target_class_ids",
                "boundary_targets",
                "update_frames",
            )
        },
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"calibration {name} shape drifted")
    probabilities = arrays["class_probabilities"]
    boundaries = arrays["boundary_probabilities"]
    active = arrays["active_mask"].astype(bool)
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(1), 1.0, atol=1e-5)
        or not np.isfinite(boundaries).all()
        or np.any((boundaries < 0) | (boundaries > 1))
        or not np.isfinite(arrays["decoded_age_seconds"]).all()
        or np.any(arrays["decoded_age_seconds"] < 0)
        or not active.any()
        or not np.isfinite(arrays["target_progress"][active]).all()
        or not np.isfinite(arrays["target_remaining_seconds"][active]).all()
    ):
        raise ValueError("calibration predictions or targets are invalid")
    starts = arrays["sequence_starts"].astype(np.int64)
    stops = arrays["sequence_stops"].astype(np.int64)
    recordings = arrays["sequence_recordings"].astype(str)
    if (
        starts.shape != stops.shape
        or starts.shape != recordings.shape
        or not len(starts)
        or starts[0] != 0
        or stops[-1] != rows
        or not np.array_equal(starts[1:], stops[:-1])
        or {recording[:3] for recording in recordings}
        != set(CALIBRATION_SUBJECTS)
    ):
        raise ValueError("calibration recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def validate_run(data: Path, run: Path, cache_config: dict) -> dict:
    config = json.loads((Path(run) / "config.json").read_text())
    if (
        config.get("artifact_version") != ARTIFACT_VERSION
        or config.get("experiment") != "phase25_causal_action_progress"
        or Path(config.get("data", "")).resolve() != Path(data).resolve()
        or config.get("checkpoint_role") != "fit_internal_holdout"
        or config.get("calibration_used_for_training_or_checkpointing") is not False
        or config.get("selection_or_final_opened") is not False
        or config.get("protocol") != cache_config.get("protocol")
        or config.get("cache_config_sha256") != sha256_file(Path(data) / "config.json")
        or config.get("cache_sequence_index_sha256")
        != sha256_file(Path(data) / "sequence_index.json")
        or config.get("fit_artifact_sha256") != sha256_file(Path(data) / "fit.npz")
        or not (Path(run) / "best.pt").is_file()
    ):
        raise ValueError("Phase 25 progress run provenance drifted")
    return config


def infer(model, features, device, batch_size):
    outputs = [[] for _ in range(5)]
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(
                features[start : start + batch_size].astype(np.float32, copy=False)
            ).to(device)
            for destination, value in zip(outputs, model(batch)):
                destination.append(value.cpu().numpy())
    if not outputs[0]:
        raise ValueError("calibration cache has no progress rows")
    return tuple(np.concatenate(parts) for parts in outputs)


def subject_masks(arrays: dict) -> dict[str, np.ndarray]:
    masks = {
        subject: np.zeros(len(arrays["features"]), dtype=bool)
        for subject in sorted(CALIBRATION_SUBJECTS)
    }
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        masks[str(recording)[:3]][int(start) : int(stop)] = True
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("calibration subject has no rows")
    return masks


def monotonic_by_recording(values, arrays):
    output = np.asarray(values, dtype=np.float32).copy()
    decoded = arrays["decoded_class_ids"].astype(np.int64)
    background_id = int(arrays["background_id"])
    for start, stop in zip(arrays["sequence_starts"], arrays["sequence_stops"]):
        start, stop = int(start), int(stop)
        output[start:stop] = monotonic_progress(
            output[start:stop], decoded[start:stop], background_id
        )
    return output


def recording_violation_rate(values, arrays, subject):
    violations = comparable = 0
    decoded = arrays["decoded_class_ids"].astype(np.int64)
    background_id = int(arrays["background_id"])
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        if str(recording)[:3] != subject:
            continue
        start, stop = int(start), int(stop)
        local_values = np.asarray(values[start:stop], dtype=np.float32)
        local_decoded = decoded[start:stop]
        pairs = (
            (local_decoded[1:] == local_decoded[:-1])
            & (local_decoded[1:] != background_id)
        )
        violations += int((np.diff(local_values)[pairs] < -1e-7).sum())
        comparable += int(pairs.sum())
    return violations / comparable if comparable else 0.0


def conformal_expansion(target, lower, upper, mask, coverage=INTERVAL_COVERAGE):
    target = np.asarray(target, dtype=np.float32)
    lower = np.asarray(lower, dtype=np.float32)
    upper = np.asarray(upper, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(target)
    if not mask.any() or not 0 < coverage < 1:
        raise ValueError("conformal calibration needs active targets and valid coverage")
    scores = np.maximum.reduce(
        [lower[mask] - target[mask], target[mask] - upper[mask], np.zeros(mask.sum())]
    )
    rank = min(len(scores) - 1, math.ceil((len(scores) + 1) * coverage) - 1)
    return float(np.partition(scores, rank)[rank])


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def validate_frozen_identity(source_class, source_boundary,
                             artifact_class, artifact_boundary) -> dict:
    class_identical = np.array_equal(source_class, artifact_class)
    boundary_identical = np.array_equal(source_boundary, artifact_boundary)
    if not class_identical or not boundary_identical:
        raise ValueError("progress evaluation changed frozen temporal outputs")
    return {
        "class_probabilities_identical": True,
        "boundary_probabilities_identical": True,
        "source_class_sha256": _array_sha256(source_class),
        "artifact_class_sha256": _array_sha256(artifact_class),
        "source_boundary_sha256": _array_sha256(source_boundary),
        "artifact_boundary_sha256": _array_sha256(artifact_boundary),
    }


def _event_counts_to_metrics(metrics):
    tp = sum(row["tp"] for row in metrics)
    fp = sum(row["fp"] for row in metrics)
    fn = sum(row["fn"] for row in metrics)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def completion_metrics_by_recording(arrays, probabilities, subject):
    rows = []
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        if str(recording)[:3] != subject:
            continue
        start, stop = int(start), int(stop)
        rows.append(
            completion_event_metrics(
                arrays["completion_targets"][start:stop],
                probabilities[start:stop],
                COMPLETION_THRESHOLD,
                COMPLETION_TOLERANCE_UPDATES,
            )
        )
    if not rows:
        raise ValueError(f"calibration subject {subject} has no recordings")
    return _event_counts_to_metrics(rows)


def decode_completion_by_recording(arrays, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.shape != arrays["decoded_class_ids"].shape:
        raise ValueError("completion probabilities do not align with decoded classes")
    events = np.zeros(len(probabilities), dtype=bool)
    for start, stop in zip(arrays["sequence_starts"], arrays["sequence_stops"]):
        start, stop = int(start), int(stop)
        events[start:stop] = decode_completion_events(
            probabilities[start:stop],
            arrays["decoded_class_ids"][start:stop],
            int(arrays["background_id"]),
            threshold=COMPLETION_THRESHOLD,
            rise_lookback_updates=COMPLETION_RISE_LOOKBACK_UPDATES,
            refractory_updates=COMPLETION_REFRACTORY_UPDATES,
        )
    return events


def _atomic_save_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def evaluate_progress(data: Path, run: Path, out: Path, batch_size=BATCH_SIZE,
                      device=None) -> dict:
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    data, run, out = Path(data).resolve(), Path(run).resolve(), Path(out).resolve()
    cache_config, index = validate_cache(data)
    run_config = validate_run(data, run, cache_config)
    arrays = load_calibration_arrays(data)
    indexed_recordings = [
        row["recording"] for row in index["roles"]["calibration"]
    ]
    if indexed_recordings != arrays["sequence_recordings"].astype(str).tolist():
        raise ValueError("calibration artifact and sequence index order drifted")
    selected_device = torch.device(device) if device else get_device()
    model = CausalProgressHead(
        input_dim=run_config["input_dim"], hidden_dim=run_config["hidden_dim"]
    ).to(selected_device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=selected_device))
    raw_progress, remaining, lower, upper, completion_logits = infer(
        model, arrays["features"], selected_device, batch_size
    )
    completion_probabilities = torch.sigmoid(
        torch.from_numpy(completion_logits)
    ).numpy()
    decoded = arrays["decoded_class_ids"].astype(np.int64)
    background_id = int(arrays["background_id"])
    prediction_active = decoded != background_id
    raw_progress = raw_progress.astype(np.float32)
    remaining = remaining.astype(np.float32)
    lower = lower.astype(np.float32)
    upper = upper.astype(np.float32)
    raw_progress[~prediction_active] = 0.0
    remaining[~prediction_active] = 0.0
    lower[~prediction_active] = 0.0
    upper[~prediction_active] = 0.0
    progress = monotonic_by_recording(raw_progress, arrays)
    completion_events = decode_completion_by_recording(
        arrays, completion_probabilities
    )
    boundary_only_completion_events = decode_completion_by_recording(
        arrays, arrays["boundary_probabilities"]
    )

    masks = subject_masks(arrays)
    expansions = {}
    calibrated_lower = lower.copy()
    calibrated_upper = upper.copy()
    subjects = sorted(masks)
    for subject in subjects:
        source_subject = next(value for value in subjects if value != subject)
        source_mask = masks[source_subject] & arrays["active_mask"].astype(bool)
        expansion = conformal_expansion(
            arrays["target_progress"], lower, upper, source_mask
        )
        expansions[subject] = {
            "source_subject": source_subject,
            "expansion": expansion,
        }
        target = masks[subject] & prediction_active
        calibrated_lower[target] = np.maximum(0.0, lower[target] - expansion)
        calibrated_upper[target] = np.minimum(1.0, upper[target] + expansion)
    calibrated_lower[~prediction_active] = 0.0
    calibrated_upper[~prediction_active] = 0.0

    clock = json.loads((data / "clock.json").read_text())
    isotonic_progress, isotonic_remaining = apply_isotonic_clock(
        arrays["decoded_age_seconds"], clock["isotonic"]
    )
    duration_progress, duration_remaining = duration_clock(
        decoded,
        arrays["decoded_age_seconds"],
        np.asarray(clock["class_median_duration_seconds"], dtype=np.float32),
        float(clock["global_median_duration_seconds"]),
        background_id,
    )
    isotonic_progress[~prediction_active] = 0.0
    isotonic_remaining[~prediction_active] = 0.0

    subject_reports = {}
    candidate_events = []
    baseline_events = []
    active_targets = arrays["active_mask"].astype(bool)
    for subject, subject_mask in masks.items():
        metric_mask = subject_mask & active_targets
        controls = {
            "elapsed_isotonic": regression_metrics(
                arrays["target_progress"],
                arrays["target_remaining_seconds"],
                isotonic_progress,
                isotonic_remaining,
                metric_mask,
            ),
            "predicted_class_duration": regression_metrics(
                arrays["target_progress"],
                arrays["target_remaining_seconds"],
                duration_progress,
                duration_remaining,
                metric_mask,
            ),
        }
        candidate = regression_metrics(
            arrays["target_progress"],
            arrays["target_remaining_seconds"],
            progress,
            remaining,
            metric_mask,
        )
        best_progress = min(
            (value["progress_mae"], name) for name, value in controls.items()
        )
        best_remaining = min(
            (value["remaining_mae_seconds"], name)
            for name, value in controls.items()
        )
        candidate_event = completion_metrics_by_recording(
            arrays, completion_events, subject
        )
        baseline_event = completion_metrics_by_recording(
            arrays, boundary_only_completion_events, subject
        )
        candidate_events.append(candidate_event)
        baseline_events.append(baseline_event)
        subject_reports[subject] = {
            "updates": int(subject_mask.sum()),
            "controls": controls,
            "best_control": {
                "progress_mae": best_progress[0],
                "progress_source": best_progress[1],
                "remaining_mae_seconds": best_remaining[0],
                "remaining_source": best_remaining[1],
            },
            "candidate": candidate,
            "improvement": {
                "progress_relative": (
                    (best_progress[0] - candidate["progress_mae"]) / best_progress[0]
                    if best_progress[0] > 0 else 0.0
                ),
                "remaining_seconds": (
                    best_remaining[0] - candidate["remaining_mae_seconds"]
                ),
            },
            "monotonic": {
                "raw_violation_rate": recording_violation_rate(
                    raw_progress, arrays, subject
                ),
                "decoded_violation_rate": recording_violation_rate(
                    progress, arrays, subject
                ),
            },
            "interval_80": {
                **interval_metrics(
                    arrays["target_progress"],
                    calibrated_lower,
                    calibrated_upper,
                    metric_mask,
                ),
                **expansions[subject],
            },
            "completion_event": {
                "candidate": candidate_event,
                "boundary_only": baseline_event,
                "f1_improvement": candidate_event["f1"] - baseline_event["f1"],
            },
        }

    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / "progress_predictions.npz"
    _atomic_save_npz(
        prediction_path,
        artifact_version=np.int64(ARTIFACT_VERSION),
        raw_progress=raw_progress,
        progress=progress.astype(np.float32),
        remaining_seconds=remaining,
        progress_lower=calibrated_lower,
        progress_upper=calibrated_upper,
        completion_probabilities=completion_probabilities.astype(np.float32),
        completion_events=completion_events,
        boundary_only_completion_events=boundary_only_completion_events,
        prediction_active_mask=prediction_active,
        class_probabilities=arrays["class_probabilities"],
        boundary_probabilities=arrays["boundary_probabilities"],
        decoded_class_ids=decoded,
        target_progress=arrays["target_progress"],
        target_remaining_seconds=arrays["target_remaining_seconds"],
        active_mask=active_targets,
        completion_targets=arrays["completion_targets"],
        target_class_ids=arrays["target_class_ids"],
        update_frames=arrays["update_frames"],
        sequence_starts=arrays["sequence_starts"],
        sequence_stops=arrays["sequence_stops"],
        sequence_recordings=arrays["sequence_recordings"],
        background_id=np.int64(background_id),
    )
    with np.load(prediction_path, allow_pickle=False) as saved:
        frozen_identity = validate_frozen_identity(
            arrays["class_probabilities"],
            arrays["boundary_probabilities"],
            np.asarray(saved["class_probabilities"]),
            np.asarray(saved["boundary_probabilities"]),
        )
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase25_causal_action_progress",
        "seed": run_config["seed"],
        "split": "calibration",
        "subjects": subject_reports,
        "crossfit_interval": {
            "nominal_coverage": INTERVAL_COVERAGE,
            "method": "other_calibration_subject_nonnegative_conformal_expansion",
        },
        "completion_event": {
            "decoder": COMPLETION_DECODER_CONFIG,
            "tolerance_updates": COMPLETION_TOLERANCE_UPDATES,
            "candidate_pooled": _event_counts_to_metrics(candidate_events),
            "boundary_only_pooled": _event_counts_to_metrics(baseline_events),
        },
        "frozen_identity": frozen_identity,
        "protocol": cache_config["protocol"],
        "accessed_roles": ["calibration"],
        "calibration_used_for_training_or_checkpointing": False,
        "selection_or_final_opened": False,
        "source": {
            "cache_config_sha256": sha256_file(data / "config.json"),
            "calibration_artifact_sha256": sha256_file(data / "calibration.npz"),
            "clock_sha256": sha256_file(data / "clock.json"),
            "checkpoint_sha256": sha256_file(run / "best.pt"),
        },
        "prediction_artifact": {
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": len(arrays["features"]),
        },
    }
    atomic_write_json(out / "progress_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase25_progress_dev_s0")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    report = evaluate_progress(
        Path(args.data), Path(args.run), Path(args.out), args.batch_size, args.device
    )
    print(json.dumps({
        subject: {
            "candidate": row["candidate"],
            "best_control": row["best_control"],
            "interval_80": row["interval_80"],
        }
        for subject, row in report["subjects"].items()
    }, indent=2))
    print("wrote", Path(args.out) / "progress_report.json")


if __name__ == "__main__":
    main()
