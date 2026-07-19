#!/usr/bin/env python3
"""Screen and freeze the Phase 31 residual-life table using FIT only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from har.action_progress import (
    apply_isotonic_clock,
    fit_isotonic_clock,
    regression_metrics,
)
from har.evidence import atomic_write_json, sha256_file
from har.protocol import FIT_SUBJECTS, PROTOCOL_ID
from har.residual_life import fit_residual_life_table, predict_residual_life
from phase25_train_progress import validate_cache


INTERNAL_HOLDOUT_SUBJECTS = frozenset({"P11", "P12"})
BOUNDARY_BIN_GRID = (2, 4, 5, 10)
MIN_SUPPORT_GRID = (5, 10, 20, 40, 80)
FROZEN_BOUNDARY_BINS = 2
FROZEN_MIN_SUPPORT = 10
MIN_PROGRESS_RELATIVE_IMPROVEMENT = 0.05
MIN_REMAINING_IMPROVEMENT_SECONDS = 0.05


def load_fit_arrays(data: Path) -> dict[str, np.ndarray | int]:
    """Load the required FIT arrays without opening calibration."""

    required = {
        "artifact_version",
        "class_probabilities",
        "boundary_probabilities",
        "decoded_class_ids",
        "decoded_age_seconds",
        "target_progress",
        "target_remaining_seconds",
        "active_mask",
        "sequence_starts",
        "sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    with np.load(Path(data) / "fit.npz", allow_pickle=False) as values:
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"Phase 31 FIT cache is missing arrays: {sorted(missing)}")
        arrays = {name: np.asarray(values[name]) for name in required}
    if int(arrays["artifact_version"]) != 1:
        raise ValueError("Phase 31 FIT artifact version drifted")
    rows = len(arrays["decoded_class_ids"])
    expected = {
        "class_probabilities": (rows, 14),
        "boundary_probabilities": (rows,),
        "decoded_class_ids": (rows,),
        "decoded_age_seconds": (rows,),
        "target_progress": (rows,),
        "target_remaining_seconds": (rows,),
        "active_mask": (rows,),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Phase 31 FIT {name} shape drifted")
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
        raise ValueError("Phase 31 FIT predictions or targets are invalid")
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
        or {recording[:3] for recording in recordings} != set(FIT_SUBJECTS)
    ):
        raise ValueError("Phase 31 FIT recording slices drifted")
    arrays["background_id"] = int(arrays["background_id"])
    return arrays


def subject_row_mask(arrays: dict, subjects: frozenset[str]) -> np.ndarray:
    mask = np.zeros(len(arrays["decoded_class_ids"]), dtype=bool)
    for start, stop, recording in zip(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
    ):
        if str(recording)[:3] in subjects:
            mask[int(start) : int(stop)] = True
    return mask


def _fit_table(arrays: dict, fit_mask: np.ndarray, bins: int, support: int) -> dict:
    return fit_residual_life_table(
        arrays["decoded_class_ids"],
        arrays["decoded_age_seconds"],
        arrays["boundary_probabilities"],
        arrays["target_progress"],
        arrays["target_remaining_seconds"],
        arrays["active_mask"],
        fit_mask,
        boundary_bins=bins,
        min_support=support,
    )


def _predict(table: dict, arrays: dict, use_boundary: bool = True) -> dict:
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


def fit_phase31(data: Path, out: Path) -> dict:
    data, out = Path(data), Path(out)
    cache_config, _ = validate_cache(data)
    arrays = load_fit_arrays(data)
    holdout = subject_row_mask(arrays, INTERNAL_HOLDOUT_SUBJECTS)
    if not holdout.any() or holdout.all():
        raise ValueError("Phase 31 internal FIT holdout is invalid")
    internal_train = ~holdout
    evaluation_mask = holdout & arrays["active_mask"].astype(bool)

    isotonic = fit_isotonic_clock(
        arrays["decoded_age_seconds"][internal_train],
        arrays["target_progress"][internal_train],
        arrays["target_remaining_seconds"][internal_train],
        arrays["active_mask"][internal_train],
    )
    isotonic_progress, isotonic_remaining = apply_isotonic_clock(
        arrays["decoded_age_seconds"], isotonic
    )
    isotonic_metrics = regression_metrics(
        arrays["target_progress"],
        arrays["target_remaining_seconds"],
        isotonic_progress,
        isotonic_remaining,
        evaluation_mask,
    )

    grid = []
    candidates = {}
    for bins in BOUNDARY_BIN_GRID:
        for support in MIN_SUPPORT_GRID:
            table = _fit_table(arrays, internal_train, bins, support)
            prediction = _predict(table, arrays)
            metrics = regression_metrics(
                arrays["target_progress"],
                arrays["target_remaining_seconds"],
                prediction["progress"],
                prediction["remaining_seconds"],
                evaluation_mask,
            )
            row = {
                "boundary_bins": bins,
                "min_support": support,
                **metrics,
            }
            grid.append(row)
            candidates[(bins, support)] = (table, prediction, metrics)
    winner = min(
        grid,
        key=lambda row: (
            row["progress_mae"],
            row["remaining_mae_seconds"],
            row["boundary_bins"],
            row["min_support"],
        ),
    )
    if (winner["boundary_bins"], winner["min_support"]) != (
        FROZEN_BOUNDARY_BINS,
        FROZEN_MIN_SUPPORT,
    ):
        raise ValueError("Phase 31 strict FIT screen no longer reproduces the registered winner")
    table, _, candidate_metrics = candidates[
        (FROZEN_BOUNDARY_BINS, FROZEN_MIN_SUPPORT)
    ]
    ablation = _predict(table, arrays, use_boundary=False)
    ablation_metrics = regression_metrics(
        arrays["target_progress"],
        arrays["target_remaining_seconds"],
        ablation["progress"],
        ablation["remaining_seconds"],
        evaluation_mask,
    )
    progress_improvement = (
        isotonic_metrics["progress_mae"] - candidate_metrics["progress_mae"]
    ) / isotonic_metrics["progress_mae"]
    remaining_improvement = (
        isotonic_metrics["remaining_mae_seconds"]
        - candidate_metrics["remaining_mae_seconds"]
    )
    pre_gate = {
        "progress_relative_improvement": float(progress_improvement),
        "remaining_improvement_seconds": float(remaining_improvement),
        "progress_pass": bool(
            progress_improvement >= MIN_PROGRESS_RELATIVE_IMPROVEMENT
        ),
        "remaining_pass": bool(
            remaining_improvement >= MIN_REMAINING_IMPROVEMENT_SECONDS
        ),
    }
    pre_gate["passed"] = pre_gate["progress_pass"] and pre_gate["remaining_pass"]
    if not pre_gate["passed"]:
        raise ValueError("Phase 31 candidate failed the registered internal FIT pre-gate")

    frozen_table = _fit_table(
        arrays,
        np.ones(len(arrays["decoded_class_ids"]), dtype=bool),
        FROZEN_BOUNDARY_BINS,
        FROZEN_MIN_SUPPORT,
    )
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / "residual_life_table.json"
    atomic_write_json(table_path, frozen_table)
    report = {
        "artifact_version": 1,
        "phase": 31,
        "experiment": "phase31_boundary_conditioned_residual_life",
        "status": "fit_candidate_frozen",
        "protocol": {
            "protocol_id": PROTOCOL_ID,
            "fit_subjects": sorted(FIT_SUBJECTS),
            "internal_train_subjects": sorted(FIT_SUBJECTS - INTERNAL_HOLDOUT_SUBJECTS),
            "internal_holdout_subjects": sorted(INTERNAL_HOLDOUT_SUBJECTS),
            "calibration_opened": False,
            "selection_opened": False,
            "protected_final_opened": False,
        },
        "registered_candidate": {
            "boundary_bins": FROZEN_BOUNDARY_BINS,
            "min_support": FROZEN_MIN_SUPPORT,
        },
        "internal_holdout": {
            "rows": int(evaluation_mask.sum()),
            "elapsed_isotonic": isotonic_metrics,
            "candidate": candidate_metrics,
            "class_age_ablation": ablation_metrics,
            "pre_gate": pre_gate,
        },
        "grid": grid,
        "provenance": {
            "cache_config_sha256": sha256_file(data / "config.json"),
            "cache_sequence_index_sha256": sha256_file(data / "sequence_index.json"),
            "fit_artifact_sha256": sha256_file(data / "fit.npz"),
            "table_sha256": sha256_file(table_path),
            "cache_protocol": cache_config["protocol"],
        },
    }
    atomic_write_json(out / "fit_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase25_progress_dev_s0")
    parser.add_argument("--out", default="outputs/phase31")
    args = parser.parse_args()
    report = fit_phase31(Path(args.data), Path(args.out))
    gate = report["internal_holdout"]["pre_gate"]
    print(
        "PASS: Phase 31 FIT candidate frozen "
        f"({gate['progress_relative_improvement']:.1%} progress, "
        f"{gate['remaining_improvement_seconds']:.3f}s remaining improvement)"
    )


if __name__ == "__main__":
    main()
