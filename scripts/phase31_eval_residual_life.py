#!/usr/bin/env python3
"""Evaluate the frozen Phase 31 table once on P13/P14 calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from har.action_progress import (
    apply_isotonic_clock,
    duration_clock,
    interval_metrics,
    regression_metrics,
)
from har.evidence import atomic_write_json, sha256_file
from har.residual_life import predict_residual_life
from phase25_eval_progress import (
    load_calibration_arrays,
    recording_violation_rate,
    subject_masks,
    validate_frozen_identity,
)
from phase25_train_progress import validate_cache
from phase31_fit_residual_life import (
    FROZEN_BOUNDARY_BINS,
    FROZEN_MIN_SUPPORT,
)


MIN_CLOCK_PROGRESS_RELATIVE_IMPROVEMENT = 0.15
MIN_CLOCK_REMAINING_IMPROVEMENT_SECONDS = 0.15
MIN_BOUNDARY_PROGRESS_RELATIVE_IMPROVEMENT = 0.01
MIN_BOUNDARY_REMAINING_IMPROVEMENT_SECONDS = 0.02
MAX_MONOTONIC_VIOLATION_RATE = 0.02
MIN_INTERVAL_COVERAGE = 0.75
MAX_INTERVAL_COVERAGE = 0.90


def _atomic_save_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def validate_frozen_fit(data: Path, fit: Path) -> tuple[dict, dict]:
    report = json.loads((fit / "fit_report.json").read_text())
    table_path = fit / "residual_life_table.json"
    table = json.loads(table_path.read_text())
    protocol = report.get("protocol", {})
    candidate = report.get("registered_candidate", {})
    provenance = report.get("provenance", {})
    if (
        report.get("artifact_version") != 1
        or report.get("phase") != 31
        or report.get("experiment") != "phase31_boundary_conditioned_residual_life"
        or report.get("status") != "fit_candidate_frozen"
        or protocol.get("calibration_opened") is not False
        or protocol.get("selection_opened") is not False
        or protocol.get("protected_final_opened") is not False
        or candidate != {
            "boundary_bins": FROZEN_BOUNDARY_BINS,
            "min_support": FROZEN_MIN_SUPPORT,
        }
        or report.get("internal_holdout", {}).get("pre_gate", {}).get("passed") is not True
        or provenance.get("cache_config_sha256") != sha256_file(data / "config.json")
        or provenance.get("cache_sequence_index_sha256")
        != sha256_file(data / "sequence_index.json")
        or provenance.get("fit_artifact_sha256") != sha256_file(data / "fit.npz")
        or provenance.get("table_sha256") != sha256_file(table_path)
    ):
        raise ValueError("Phase 31 frozen FIT evidence drifted")
    if (
        table.get("boundary_bins") != FROZEN_BOUNDARY_BINS
        or table.get("min_support") != FROZEN_MIN_SUPPORT
    ):
        raise ValueError("Phase 31 frozen table configuration drifted")
    return report, table


def _predict(table: dict, arrays: dict, use_boundary: bool) -> dict:
    return predict_residual_life(
        table,
        arrays["decoded_class_ids"],
        arrays["decoded_age_seconds"],
        arrays["boundary_probabilities"],
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        int(arrays["background_id"]),
        use_boundary=use_boundary,
    )


def evaluate_phase31(data: Path, fit: Path, out: Path) -> dict:
    data, fit, out = Path(data), Path(fit), Path(out)
    cache_config, index = validate_cache(data)
    fit_report, table = validate_frozen_fit(data, fit)
    arrays = load_calibration_arrays(data)
    indexed_recordings = [
        row["recording"] for row in index["roles"]["calibration"]
    ]
    if indexed_recordings != arrays["sequence_recordings"].astype(str).tolist():
        raise ValueError("Phase 31 calibration artifact order drifted")

    candidate = _predict(table, arrays, use_boundary=True)
    ablation = _predict(table, arrays, use_boundary=False)
    decoded = arrays["decoded_class_ids"].astype(np.int64)
    background_id = int(arrays["background_id"])
    prediction_active = decoded != background_id
    active_targets = arrays["active_mask"].astype(bool)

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

    reports = {}
    masks = subject_masks(arrays)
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
        candidate_metrics = regression_metrics(
            arrays["target_progress"],
            arrays["target_remaining_seconds"],
            candidate["progress"],
            candidate["remaining_seconds"],
            metric_mask,
        )
        ablation_metrics = regression_metrics(
            arrays["target_progress"],
            arrays["target_remaining_seconds"],
            ablation["progress"],
            ablation["remaining_seconds"],
            metric_mask,
        )
        best_progress = min(
            (metrics["progress_mae"], name) for name, metrics in controls.items()
        )
        best_remaining = min(
            (metrics["remaining_mae_seconds"], name)
            for name, metrics in controls.items()
        )
        clock_progress_improvement = (
            (best_progress[0] - candidate_metrics["progress_mae"])
            / best_progress[0]
            if best_progress[0] else 0.0
        )
        clock_remaining_improvement = (
            best_remaining[0] - candidate_metrics["remaining_mae_seconds"]
        )
        boundary_progress_improvement = (
            (ablation_metrics["progress_mae"] - candidate_metrics["progress_mae"])
            / ablation_metrics["progress_mae"]
            if ablation_metrics["progress_mae"] else 0.0
        )
        boundary_remaining_improvement = (
            ablation_metrics["remaining_mae_seconds"]
            - candidate_metrics["remaining_mae_seconds"]
        )
        decoded_violation_rate = recording_violation_rate(
            candidate["progress"], arrays, subject
        )
        interval = interval_metrics(
            arrays["target_progress"],
            candidate["progress_lower"],
            candidate["progress_upper"],
            metric_mask,
        )
        gates = {
            "clock_progress": bool(
                clock_progress_improvement
                >= MIN_CLOCK_PROGRESS_RELATIVE_IMPROVEMENT
            ),
            "clock_remaining": bool(
                clock_remaining_improvement
                >= MIN_CLOCK_REMAINING_IMPROVEMENT_SECONDS
            ),
            "boundary_progress": bool(
                boundary_progress_improvement
                >= MIN_BOUNDARY_PROGRESS_RELATIVE_IMPROVEMENT
            ),
            "boundary_remaining": bool(
                boundary_remaining_improvement
                >= MIN_BOUNDARY_REMAINING_IMPROVEMENT_SECONDS
            ),
            "monotonic": bool(
                decoded_violation_rate < MAX_MONOTONIC_VIOLATION_RATE
            ),
            "interval_80": bool(
                MIN_INTERVAL_COVERAGE
                <= interval["coverage"]
                <= MAX_INTERVAL_COVERAGE
            ),
        }
        reports[subject] = {
            "updates": int(subject_mask.sum()),
            "controls": controls,
            "best_control": {
                "progress_mae": best_progress[0],
                "progress_source": best_progress[1],
                "remaining_mae_seconds": best_remaining[0],
                "remaining_source": best_remaining[1],
            },
            "candidate": candidate_metrics,
            "class_age_ablation": ablation_metrics,
            "clock_improvement": {
                "progress_relative": float(clock_progress_improvement),
                "remaining_seconds": float(clock_remaining_improvement),
            },
            "boundary_contribution": {
                "progress_relative": float(boundary_progress_improvement),
                "remaining_seconds": float(boundary_remaining_improvement),
            },
            "monotonic": {
                "raw_violation_rate": recording_violation_rate(
                    candidate["raw_progress"], arrays, subject
                ),
                "decoded_violation_rate": decoded_violation_rate,
            },
            "interval_80": interval,
            "gates": {**gates, "passed": all(gates.values())},
        }

    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / "residual_life_predictions.npz"
    _atomic_save_npz(
        prediction_path,
        artifact_version=np.int64(1),
        progress=candidate["progress"],
        raw_progress=candidate["raw_progress"],
        remaining_seconds=candidate["remaining_seconds"],
        progress_lower=candidate["progress_lower"],
        progress_upper=candidate["progress_upper"],
        ablation_progress=ablation["progress"],
        ablation_remaining_seconds=ablation["remaining_seconds"],
        class_probabilities=arrays["class_probabilities"],
        boundary_probabilities=arrays["boundary_probabilities"],
        decoded_class_ids=decoded,
        target_progress=arrays["target_progress"],
        target_remaining_seconds=arrays["target_remaining_seconds"],
        active_mask=active_targets,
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
    passed = all(row["gates"]["passed"] for row in reports.values())
    decision = "promote_to_selection" if passed else "stop_at_calibration"
    report = {
        "artifact_version": 1,
        "phase": 31,
        "experiment": "phase31_boundary_conditioned_residual_life",
        "status": "complete_promoted" if passed else "complete_not_promoted",
        "decision": decision,
        "subjects": reports,
        "gate_thresholds": {
            "clock_progress_relative_improvement": MIN_CLOCK_PROGRESS_RELATIVE_IMPROVEMENT,
            "clock_remaining_improvement_seconds": MIN_CLOCK_REMAINING_IMPROVEMENT_SECONDS,
            "boundary_progress_relative_improvement": MIN_BOUNDARY_PROGRESS_RELATIVE_IMPROVEMENT,
            "boundary_remaining_improvement_seconds": MIN_BOUNDARY_REMAINING_IMPROVEMENT_SECONDS,
            "max_monotonic_violation_rate": MAX_MONOTONIC_VIOLATION_RATE,
            "interval_coverage_range": [MIN_INTERVAL_COVERAGE, MAX_INTERVAL_COVERAGE],
        },
        "gate_summary": {
            "passed": sum(
                value
                for row in reports.values()
                for key, value in row["gates"].items()
                if key != "passed"
            ),
            "failed": sum(
                not value
                for row in reports.values()
                for key, value in row["gates"].items()
                if key != "passed"
            ),
            "subjects_passed": sum(row["gates"]["passed"] for row in reports.values()),
            "subjects_total": len(reports),
        },
        "frozen_identity": frozen_identity,
        "fallback_counts": candidate["fallback_counts"],
        "protocol": {
            "protocol_id": cache_config["protocol"]["protocol_id"],
            "fit_report_status": fit_report["status"],
            "accessed_roles": ["calibration"],
            "calibration_used_for_training_or_checkpointing": False,
            "selection_opened": False,
            "protected_final_opened": False,
        },
        "source": {
            "cache_config_sha256": sha256_file(data / "config.json"),
            "calibration_artifact_sha256": sha256_file(data / "calibration.npz"),
            "clock_sha256": sha256_file(data / "clock.json"),
            "fit_report_sha256": sha256_file(fit / "fit_report.json"),
            "table_sha256": sha256_file(fit / "residual_life_table.json"),
        },
        "prediction_artifact": {
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": len(decoded),
        },
    }
    atomic_write_json(out / "evaluation_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase25_progress_dev_s0")
    parser.add_argument("--fit", default="outputs/phase31")
    parser.add_argument("--out", default="outputs/phase31")
    args = parser.parse_args()
    report = evaluate_phase31(Path(args.data), Path(args.fit), Path(args.out))
    print(json.dumps({
        subject: {
            "candidate": row["candidate"],
            "clock_improvement": row["clock_improvement"],
            "boundary_contribution": row["boundary_contribution"],
            "interval_80": row["interval_80"],
            "gates": row["gates"],
        }
        for subject, row in report["subjects"].items()
    }, indent=2))
    print(f"{report['decision']}: {report['gate_summary']}")


if __name__ == "__main__":
    main()
