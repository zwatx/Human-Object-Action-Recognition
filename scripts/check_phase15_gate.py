"""Recompute the frozen Phase 15 S1 promotion decision from stream reports."""

import hashlib
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    "s0": [
        f"outputs/phase15/s0_inhard_t1_s15_s{seed}/stream_report.json"
        for seed in range(3)
    ],
    "s1": [
        f"outputs/phase15/s1_inhard_t1_s15_live_fusion_s{seed}/stream_report.json"
        for seed in range(3)
    ],
    "t1": [
        "outputs/phase15/t1_inhard_base/stream_report.json",
        "outputs/phase15/t1_inhard_base_s1/stream_report.json",
        "outputs/phase15/t1_inhard_base_s2/stream_report.json",
    ],
}
METRICS = ("frame_accuracy", "frame_macro_f1", "f1_50")


class GateError(ValueError):
    """A frozen stream report is missing or violates the registered protocol."""


def _load_tau_zero(path):
    path = Path(path)
    if not path.is_file():
        raise GateError(f"missing stream report: {path}")
    try:
        report = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"unreadable stream report: {path}: {exc}") from exc
    expected = {"dataset": "inhard", "window": 60, "stride": 15, "recordings": 9}
    for field, value in expected.items():
        if report.get(field) != value:
            raise GateError(
                f"{path}: {field} is {report.get(field)!r}, expected {value!r}"
            )
    rows = [row for row in report.get("metrics", []) if row.get("threshold") == 0.0]
    if len(rows) != 1:
        raise GateError(f"{path}: expected exactly one tau=0 metric row")
    values = {}
    for metric in METRICS:
        value = rows[0].get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise GateError(f"{path}: {metric} must be finite")
        values[metric] = float(value)
    values["path"] = path.as_posix()
    values["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return values


def _mean(rows):
    return {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in METRICS
    }


def _gate(candidate, baseline):
    deltas = {metric: candidate[metric] - baseline[metric] for metric in METRICS}
    passes = (
        deltas["frame_accuracy"] >= -0.005
        and deltas["frame_macro_f1"] >= 0.01
        and deltas["f1_50"] >= 0.01
    )
    return {"passes": passes, "deltas": deltas}


def evaluate_frozen_gate(root=REPO_ROOT):
    root = Path(root)
    rows = {
        name: [_load_tau_zero(root / relative) for relative in paths]
        for name, paths in REPORTS.items()
    }
    means = {name: _mean(items) for name, items in rows.items()}
    return {
        "rows": rows,
        "means": means,
        "seed0_gate": _gate(rows["s1"][0], rows["s0"][0]),
        "vs_s0": _gate(means["s1"], means["s0"]),
        "vs_t1": _gate(means["s1"], means["t1"]),
    }


def main():
    result = evaluate_frozen_gate()
    if not result["seed0_gate"]["passes"]:
        raise SystemExit("FAIL: S1 seed 0 does not pass its registered continuation gate")
    promoted = result["vs_s0"]["passes"] and result["vs_t1"]["passes"]
    if promoted:
        raise SystemExit("FAIL: frozen documentation says non-promotion, but reports pass")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("means", "seed0_gate", "vs_s0", "vs_t1")
            },
            indent=2,
        )
    )
    print("PASS: seed 0 continued; three-seed S1 is not promoted")


if __name__ == "__main__":
    main()
