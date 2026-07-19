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
