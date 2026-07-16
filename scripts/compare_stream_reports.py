"""Build a compact, protocol-checked scoreboard for streaming HAR reports."""

import argparse
import json
import math
from pathlib import Path


DEFAULT_REPORTS = (
    (
        "Phase15 T1",
        (
            "outputs/phase15/t1_inhard_base/stream_report.json",
            "outputs/phase15/t1_inhard_base_s1/stream_report.json",
            "outputs/phase15/t1_inhard_base_s2/stream_report.json",
        ),
    ),
    (
        "Phase15 stride15",
        tuple(
            f"outputs/phase15/s0_inhard_t1_s15_s{seed}/stream_report.json"
            for seed in range(3)
        ),
    ),
    ("Phase16 endpoint", "outputs/phase16/endpoint_stream_s0/stream_report.json"),
    (
        "Phase16 TCN",
        (
            "outputs/phase16/temporal_stream_s0/stream_report.json",
            "outputs/phase16/temporal_stream_s1/stream_report.json",
        ),
    ),
    ("Adaptive context", "outputs/ssnet/stream_s0/stream_report.json"),
    (
        "Adaptive gated + TCN",
        (
            "outputs/ssnet/stream_s0_gated_fusion/stream_report.json",
            "outputs/ssnet/stream_s1_gated_fusion/stream_report.json",
        ),
    ),
)
METRICS = (
    ("f1_50", "F1@50", True),
    ("frame_macro_f1", "Macro-F1", True),
    ("edit_score", "Edit", True),
    ("frame_accuracy", "Frame acc.", True),
    ("bg_fp_rate", "BG FP", False),
    ("latency_sec_median", "Latency (s)", False),
    ("short_recall", "<1s recall", True),
)


class ComparisonError(ValueError):
    pass


def parse_spec(spec):
    if "=" not in spec:
        raise ComparisonError("report arguments must be LABEL=PATH")
    label, path = spec.split("=", 1)
    if not label.strip() or not path.strip():
        raise ComparisonError("report label and path must be non-empty")
    paths = tuple(value.strip() for value in path.split(",") if value.strip())
    if not paths:
        raise ComparisonError("report path must be non-empty")
    return label.strip(), paths


def _finite(value, name, required=True):
    if value is None and not required:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{name} must be finite")
    return float(value)


def load_report(label, path):
    path = Path(path)
    if not path.is_file():
        raise ComparisonError(f"missing report: {path}")
    report = json.loads(path.read_text())
    rows = [row for row in report.get("metrics", []) if row.get("threshold") == 0.0]
    if len(rows) != 1:
        raise ComparisonError(f"{path}: expected exactly one threshold-zero row")
    metrics = rows[0]
    short = metrics.get("recall_by_duration_bucket", {}).get("lt_1s", {}).get("recall")
    values = {
        "f1_50": _finite(metrics.get("f1_50"), f"{path}: f1_50"),
        "frame_macro_f1": _finite(
            metrics.get("frame_macro_f1"), f"{path}: frame_macro_f1"
        ),
        "edit_score": _finite(metrics.get("edit_score"), f"{path}: edit_score"),
        "frame_accuracy": _finite(
            metrics.get("frame_accuracy"), f"{path}: frame_accuracy"
        ),
        "bg_fp_rate": _finite(
            metrics.get("bg_fp_rate"), f"{path}: bg_fp_rate", required=False
        ),
        "latency_sec_median": _finite(
            metrics.get("latency_sec_median"),
            f"{path}: latency_sec_median",
            required=False,
        ),
        "short_recall": _finite(short, f"{path}: short recall", required=False),
    }
    return {
        "label": label,
        "path": path.as_posix(),
        "protocol": {
            key: report.get(key)
            for key in ("dataset", "split", "stride", "recordings")
        },
        "metrics": values,
    }


def load_group(label, paths):
    if isinstance(paths, (str, Path)):
        paths = (paths,)
    rows = [load_report(label, path) for path in paths]
    expected = rows[0]["protocol"]
    for row in rows[1:]:
        if row["protocol"] != expected:
            raise ComparisonError(f"{label}: seed report protocols differ")
    metrics = {}
    for key, _, _ in METRICS:
        values = [row["metrics"][key] for row in rows]
        metrics[key] = (
            sum(values) / len(values) if all(value is not None for value in values) else None
        )
    return {
        "label": label,
        "paths": [row["path"] for row in rows],
        "seed_count": len(rows),
        "protocol": expected,
        "metrics": metrics,
    }


def compare(rows, baseline_label):
    if not rows:
        raise ComparisonError("at least one report is required")
    labels = [row["label"] for row in rows]
    if len(labels) != len(set(labels)):
        raise ComparisonError("report labels must be unique")
    baseline = next((row for row in rows if row["label"] == baseline_label), None)
    if baseline is None:
        raise ComparisonError(f"baseline label not found: {baseline_label}")
    expected = baseline["protocol"]
    for row in rows:
        for field in ("dataset", "split", "stride", "recordings"):
            if row["protocol"][field] != expected[field]:
                raise ComparisonError(
                    f"{row['label']}: {field}={row['protocol'][field]!r}, "
                    f"expected {expected[field]!r}"
                )
        row["deltas_vs_baseline"] = {
            key: None
            if row["metrics"][key] is None or baseline["metrics"][key] is None
            else row["metrics"][key] - baseline["metrics"][key]
            for key, _, _ in METRICS
        }
    ranked = sorted(rows, key=lambda row: row["metrics"]["f1_50"], reverse=True)
    return {
        "primary_metric": "f1_50",
        "primary_metric_reason": "segment overlap quality at 50% IoU",
        "baseline": baseline_label,
        "protocol": expected,
        "ranking": [row["label"] for row in ranked],
        "rows": rows,
    }


def markdown(result):
    headers = ["Method", "Seeds"] + [
        f"{label} {'↑' if higher else '↓'}" for _, label, higher in METRICS
    ]
    lines = [
        "# Streaming HAR comparison",
        "",
        f"Primary metric: **F1@50**. Baseline: **{result['baseline']}**.",
        "",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append(
        "| " + " | ".join(["---", "---:"] + ["---:"] * len(METRICS)) + " |"
    )
    for row in result["rows"]:
        cells = [row["label"], str(row["seed_count"])]
        for key, _, _ in METRICS:
            value = row["metrics"][key]
            cells.append("—" if value is None else f"{value:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Deltas versus baseline", ""])
    lines.append(
        "| Method | ΔF1@50 | ΔMacro-F1 | ΔEdit | ΔFrame acc. | ΔBG FP | "
        "ΔLatency | Δ<1s recall |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in result["rows"]:
        cells = [row["label"]]
        for key, _, _ in METRICS:
            value = row["deltas_vs_baseline"][key]
            cells.append("—" if value is None else f"{value:+.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "All rows use the same dataset, split, update stride, and recording count. "
            "F1@50 is ranked; lower background false-positive rate and latency are better.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", default=[])
    parser.add_argument("--baseline", default="Phase15 T1")
    parser.add_argument("--out", default="outputs/comparisons/major_stream_metrics.json")
    parser.add_argument("--markdown", default="outputs/comparisons/major_stream_metrics.md")
    args = parser.parse_args()

    if args.report:
        specs = [parse_spec(spec) for spec in args.report]
    else:
        specs = []
        for label, paths in DEFAULT_REPORTS:
            paths = (paths,) if isinstance(paths, str) else paths
            existing = tuple(path for path in paths if Path(path).is_file())
            if existing:
                specs.append((label, existing))
    rows = [load_group(label, paths) for label, paths in specs]
    result = compare(rows, args.baseline)
    out = Path(args.out)
    markdown_path = Path(args.markdown)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    markdown_path.write_text(markdown(result))
    print(markdown(result))
    print("wrote", out, "and", markdown_path)


if __name__ == "__main__":
    main()
