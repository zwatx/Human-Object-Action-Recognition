#!/usr/bin/env python3
"""Compare three dense skeleton seeds with the clean stride-15 baseline."""

import argparse
import json
from pathlib import Path

from har.accuracy_gates import dense_skeleton_gate
from har.evidence import atomic_write_json, sha256_file


def load_reports(roots):
    reports, hashes = [], []
    for root in roots:
        path = Path(root) / "selection/stream_report.json"
        report = json.loads(path.read_text())
        if report.get("split") != "train_subject_selection":
            raise ValueError(f"{path}: report is not selection-only")
        if report.get("protocol", {}).get("checkpoint_role") != "calibration":
            raise ValueError(f"{path}: report was not calibration-checkpointed")
        reports.append(report)
        hashes.append(sha256_file(path))
    return reports, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-roots", nargs=3, required=True)
    parser.add_argument("--candidate-roots", nargs=3, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    baseline, baseline_hashes = load_reports(args.baseline_roots)
    candidate, candidate_hashes = load_reports(args.candidate_roots)
    gate = dense_skeleton_gate(candidate, baseline)
    gate.update(
        {
            "artifact_version": 1,
            "experiment": "phase33_native_dense_skeleton",
            "baseline_report_sha256": baseline_hashes,
            "candidate_report_sha256": candidate_hashes,
            "protected_final_opened": False,
        }
    )
    atomic_write_json(Path(args.out), gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
