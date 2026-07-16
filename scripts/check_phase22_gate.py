"""Validate the registered three-seed Phase 22 adaptive-cadence gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from har.evidence import atomic_write_json, sha256_file, validate_receipt


GATES = {
    "f1_50_delta": (">=", 0.010),
    "frame_macro_f1_delta": (">=", 0.005),
    "edit_score_delta": (">=", -1.0),
    "latency_improvement_sec": (">=", 0.15),
    "short_action_recall_delta": (">=", 0.05),
    "update_ratio": ("<=", 1.5),
}


def evaluate_gate(summaries):
    if [row.get("seed") for row in summaries] != [0, 1, 2]:
        raise ValueError("Phase 22 requires exactly ordered seeds 0, 1, and 2")
    baseline = {
        key: float(np.mean([row["modes"]["fixed15"][key] for row in summaries]))
        for key in (
            "f1_50",
            "frame_macro_f1",
            "edit_score",
            "latency_sec_median",
            "short_action_recall",
        )
    }
    candidate = {
        key: float(np.mean([row["modes"]["adaptive"][key] for row in summaries]))
        for key in baseline
    }
    ceiling = {
        key: float(np.mean([row["modes"]["fixed5"][key] for row in summaries]))
        for key in baseline
    }
    observed = {
        "f1_50_delta": candidate["f1_50"] - baseline["f1_50"],
        "frame_macro_f1_delta": candidate["frame_macro_f1"]
        - baseline["frame_macro_f1"],
        "edit_score_delta": candidate["edit_score"] - baseline["edit_score"],
        "latency_improvement_sec": baseline["latency_sec_median"]
        - candidate["latency_sec_median"],
        "short_action_recall_delta": candidate["short_action_recall"]
        - baseline["short_action_recall"],
        "update_ratio": float(np.mean([row["update_ratio"] for row in summaries])),
    }
    rows = []
    for metric, (operator, threshold) in GATES.items():
        value = observed[metric]
        passed = value >= threshold if operator == ">=" else value <= threshold
        rows.append(
            {
                "metric": metric,
                "operator": operator,
                "threshold": threshold,
                "observed": value,
                "passed": bool(passed),
            }
        )
    promoted = all(row["passed"] for row in rows)
    return {
        "artifact_version": 1,
        "phase": 22,
        "seeds": [0, 1, 2],
        "baseline_fixed15_mean": baseline,
        "candidate_adaptive_mean": candidate,
        "compute_ceiling_fixed5_mean": ceiling,
        "gate_rows": rows,
        "all_gates_passed": promoted,
        "decision": "promote_adaptive_cadence" if promoted else "stop_adaptive_cadence",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/phase22")
    parser.add_argument("--out", default="outputs/phase22/gate.json")
    args = parser.parse_args()
    root = Path(args.root)
    summaries = []
    for seed in range(3):
        run = root / f"seed{seed}"
        summary_path = run / "summary.json"
        receipt_path = run / "selection_evaluation_receipt.json"
        summary = json.loads(summary_path.read_text())
        receipt = json.loads(receipt_path.read_text())
        validate_receipt(Path.cwd(), receipt)
        if summary.get("seed") != seed:
            raise ValueError(f"seed {seed} summary identity drifted")
        if receipt["details"] != {
            "phase": 22,
            "seed": seed,
            "protected_final_opened": False,
            "selection_subjects": ["P15", "P16"],
        }:
            raise ValueError(f"seed {seed} selection receipt drifted")
        for mode in ("fixed15", "adaptive", "fixed5"):
            report = json.loads((run / mode / "stream_report.json").read_text())
            if report.get("split") != "train_subject_selection":
                raise ValueError(f"seed {seed} {mode} used a non-selection split")
            if report.get("mode") != mode:
                raise ValueError(f"seed {seed} mode identity drifted")
        summaries.append(summary)
    result = evaluate_gate(summaries)
    result["inputs"] = [
        {
            "path": str(root / f"seed{seed}" / "summary.json"),
            "sha256": sha256_file(root / f"seed{seed}" / "summary.json"),
        }
        for seed in range(3)
    ]
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
