"""Registered promotion gates for the clean and dense skeleton checkpoints."""

from __future__ import annotations

import numpy as np

from .protocol import SELECTION_SUBJECTS


METRICS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score")


def mean_metrics(reports):
    if len(reports) != 3:
        raise ValueError("registered gates require exactly three seeds")
    return {
        metric: float(np.mean([report["metrics"][0][metric] for report in reports]))
        for metric in METRICS
    }


def subject_f1(per_recording, subject):
    counts = [0, 0, 0]
    for row in per_recording:
        if row["recording"][:3] != subject:
            continue
        values = row["f1_counts"]["50"]
        counts[0] += values["tp"]
        counts[1] += values["fp"]
        counts[2] += values["fn"]
    denominator = 2 * counts[0] + counts[1] + counts[2]
    return 2 * counts[0] / denominator if denominator else 0.0


def clean_baseline_gate(records):
    """Require three complete v2 runs without judging their absolute score."""

    if len(records) != 3:
        raise ValueError("Phase 32 requires exactly three seed records")
    checks = {
        "three_distinct_seeds": len({row["seed"] for row in records}) == 3,
        "all_runs_complete": all(
            row["epochs_completed"] == row["epochs"]
            and row["endpoint_epochs_completed"] == row["endpoint_epochs"]
            for row in records
        ),
        "calibration_checkpoint_only": all(
            row["protocol"].get("checkpoint_role") == "calibration"
            and row["protocol"].get("selection_used_for_training_or_checkpointing") is False
            for row in records
        ),
        "selection_evaluated_once": all(row["selection_evaluations"] == 1 for row in records),
        "protected_final_closed": all(row["protected_final_opened"] is False for row in records),
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "decision": "open_dense_skeleton" if passed else "finish_clean_baseline",
    }


def dense_skeleton_gate(candidate_reports, baseline_reports):
    candidate = mean_metrics(candidate_reports)
    baseline = mean_metrics(baseline_reports)
    deltas = {metric: candidate[metric] - baseline[metric] for metric in METRICS}
    subjects = {
        subject: float(
            np.mean(
                [
                    subject_f1(candidate_report["per_recording"], subject)
                    - subject_f1(baseline_report["per_recording"], subject)
                    for candidate_report, baseline_report in zip(
                        candidate_reports, baseline_reports
                    )
                ]
            )
        )
        for subject in sorted(SELECTION_SUBJECTS)
    }
    checks = {
        "macro_f1_at_least_plus_0_050": deltas["frame_macro_f1"] >= 0.05,
        "f1_50_at_least_plus_0_040": deltas["f1_50"] >= 0.04,
        "frame_accuracy_at_least_plus_0_030": deltas["frame_accuracy"] >= 0.03,
        "edit_no_worse_than_minus_2": deltas["edit_score"] >= -2.0,
        "both_selection_subjects_nonnegative": all(value >= 0 for value in subjects.values()),
    }
    passed = all(checks.values())
    return {
        "baseline_mean": baseline,
        "candidate_mean": candidate,
        "deltas": deltas,
        "subject_f1_50_deltas": subjects,
        "checks": checks,
        "passed": passed,
        "decision": "open_domain_video" if passed else "stop_dense_skeleton",
    }
