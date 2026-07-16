"""Evaluate the registered Phase 16 continuation or promotion gate."""

import argparse
import json
import math
from pathlib import Path


T1_REPORTS = [
    "outputs/phase15/t1_inhard_base/stream_report.json",
    "outputs/phase15/t1_inhard_base_s1/stream_report.json",
    "outputs/phase15/t1_inhard_base_s2/stream_report.json",
]
S0_REPORTS = [
    f"outputs/phase15/s0_inhard_t1_s15_s{seed}/stream_report.json"
    for seed in range(3)
]
METRICS = (
    "frame_accuracy",
    "frame_macro_f1",
    "f1_50",
    "edit_score",
    "latency_sec_median",
)


class GateError(ValueError):
    pass


def load_row(path, candidate=False):
    path = Path(path)
    if not path.is_file():
        raise GateError(f"missing report: {path}")
    report = json.loads(path.read_text())
    expected = {
        "dataset": "inhard",
        "stride": 15,
        "recordings": 9,
        "window": 45 if candidate else 60,
    }
    if candidate:
        expected["causal_memory_updates"] = 12
    for field, value in expected.items():
        if report.get(field) != value:
            raise GateError(
                f"{path}: {field}={report.get(field)!r}, expected {value!r}"
            )
    rows = [row for row in report.get("metrics", []) if row.get("threshold") == 0.0]
    if len(rows) != 1:
        raise GateError(f"{path}: expected exactly one tau-zero row")
    values = {}
    for metric in METRICS:
        value = rows[0].get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise GateError(f"{path}: {metric} must be finite")
        values[metric] = float(value)
    values["path"] = path.as_posix()
    return values


def mean(rows):
    return {metric: sum(row[metric] for row in rows) / len(rows) for metric in METRICS}


def gate(candidate, baseline, seed_count):
    if seed_count == 2:
        thresholds = {
            "f1_50": 0.015,
            "edit_score": 2.0,
            "frame_macro_f1": 0.005,
            "frame_accuracy": -0.005,
        }
        kind = "continuation"
    elif seed_count == 3:
        thresholds = {
            "f1_50": 0.020,
            "edit_score": 3.0,
            "frame_macro_f1": 0.010,
            "frame_accuracy": -0.005,
        }
        kind = "promotion"
    else:
        raise GateError("registered gate requires exactly two or three seeds")
    deltas = {metric: candidate[metric] - baseline[metric] for metric in METRICS}
    rows = {
        metric: {
            "candidate": candidate[metric],
            "baseline": baseline[metric],
            "delta": deltas[metric],
            "required": threshold,
            "passes": deltas[metric] + 1e-12 >= threshold,
        }
        for metric, threshold in thresholds.items()
    }
    rows["latency_sec_median"] = {
        "candidate": candidate["latency_sec_median"],
        "baseline": baseline["latency_sec_median"],
        "delta": deltas["latency_sec_median"],
        "required": "no regression",
        "passes": candidate["latency_sec_median"] <= baseline["latency_sec_median"] + 1e-12,
    }
    return {"kind": kind, "passes": all(row["passes"] for row in rows.values()), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--candidate-pattern",
        default="outputs/phase16/temporal_stream_s{seed}/stream_report.json",
    )
    args = parser.parse_args()
    if args.seeds not in ([0, 1], [0, 1, 2]):
        raise GateError("seeds must be exactly 0 1 or 0 1 2")
    root = Path(args.root)
    candidate_rows = [
        load_row(root / args.candidate_pattern.format(seed=seed), candidate=True)
        for seed in args.seeds
    ]
    t1_rows = [load_row(root / T1_REPORTS[seed]) for seed in args.seeds]
    s0_rows = [load_row(root / S0_REPORTS[seed]) for seed in args.seeds]
    candidate_mean = mean(candidate_rows)
    t1_mean = mean(t1_rows)
    s0_mean = mean(s0_rows)
    result = {
        "seeds": args.seeds,
        "candidate_mean": candidate_mean,
        "t1_promotion_baseline_mean": t1_mean,
        "s0_diagnostic_mean": s0_mean,
        "vs_t1": gate(candidate_mean, t1_mean, len(args.seeds)),
        "vs_s0_diagnostic_deltas": {
            metric: candidate_mean[metric] - s0_mean[metric] for metric in METRICS
        },
    }
    print(json.dumps(result, indent=2))
    if not result["vs_t1"]["passes"]:
        raise SystemExit(f"FAIL: Phase 16 {result['vs_t1']['kind']} gate did not pass")
    print(f"PASS: Phase 16 {result['vs_t1']['kind']} gate")


if __name__ == "__main__":
    main()
