#!/usr/bin/env python3
"""Aggregate three Phase 35 seeds and apply the frozen fusion gate."""

import argparse
import json
from pathlib import Path

import numpy as np

from har.domain_video import factorized_fusion_gate
from har.evidence import atomic_write_json
from har.protocol import SELECTION_SUBJECTS
from phase23_video_probe import subject_f1


METRICS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score")


def load_report(path, *, mode, shuffle=False, missing=False):
    report = json.loads(Path(path).read_text())
    if report.get("mode") != mode:
        raise ValueError(f"{path}: unexpected fusion mode")
    if report.get("shuffle_video") is not shuffle:
        raise ValueError(f"{path}: unexpected shuffle control")
    if report.get("force_missing_video") is not missing:
        raise ValueError(f"{path}: unexpected missing-video control")
    if report.get("protected_final_opened") is not False:
        raise ValueError(f"{path}: protected final was opened")
    return report


def mean_metrics(reports):
    return {
        metric: float(np.mean([report["metrics"][0][metric] for report in reports]))
        for metric in METRICS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-roots", nargs=3, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    reports = {name: [] for name in ("skeleton", "gated", "shuffle", "missing")}
    for root_value in args.seed_roots:
        root = Path(root_value)
        reports["skeleton"].append(
            load_report(root / "skeleton/stream_report.json", mode="skeleton")
        )
        reports["gated"].append(
            load_report(root / "gated/stream_report.json", mode="gated")
        )
        reports["shuffle"].append(
            load_report(
                root / "shuffle/stream_report.json", mode="gated", shuffle=True
            )
        )
        reports["missing"].append(
            load_report(
                root / "missing/stream_report.json", mode="gated", missing=True
            )
        )
    means = {name: mean_metrics(rows) for name, rows in reports.items()}
    subjects = {
        subject: float(
            np.mean(
                [
                    subject_f1(gated["per_recording"], subject)
                    - subject_f1(skeleton["per_recording"], subject)
                    for gated, skeleton in zip(reports["gated"], reports["skeleton"])
                ]
            )
        )
        for subject in sorted(SELECTION_SUBJECTS)
    }
    missing_exact = all(
        report.get("missing_video_exact_skeleton") is True
        for report in reports["missing"]
    )
    gate = factorized_fusion_gate(
        means["gated"], means["skeleton"], means["shuffle"], missing_exact, subjects
    )
    gate.update(
        {
            "artifact_version": 1,
            "experiment": "phase35_factorized_causal_fusion",
            "seeds": 3,
            "mean_metrics": means,
            "subject_f1_50_deltas": subjects,
            "protected_final_authorized": gate["passed"],
        }
    )
    atomic_write_json(Path(args.out), gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
