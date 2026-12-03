#!/usr/bin/env python3
"""Audit a saved Phase16-style stream prediction artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json, sha256_file
from har.stream_audit import audit_stream_predictions


def _existing_reference(value: str, report_path: Path) -> Path:
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, report_path.parent / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"could not resolve {value!r} from cwd or report directory")


def _infer_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    prediction = Path(args.prediction).expanduser().resolve()
    report = Path(args.report).expanduser().resolve() if args.report else prediction.with_name("stream_report.json")
    if not report.is_file():
        raise FileNotFoundError(f"report not found; pass --report explicitly: {report}")
    report_data = json.loads(report.read_text())
    prediction_contract = report_data.get("prediction_artifact", {})
    if prediction_contract.get("path") and prediction_contract["path"] != prediction.name:
        raise ValueError("report prediction_artifact.path does not name --prediction")

    if args.index:
        index = Path(args.index).expanduser().resolve()
    else:
        data_reference = report_data.get("embedding_data") or report_data.get("fusion_data")
        if not data_reference:
            raise ValueError("cannot infer sequence index; pass --index")
        index = _existing_reference(data_reference, report) / "sequence_index.json"
    if args.source_data:
        source_data = Path(args.source_data).expanduser().resolve()
    else:
        if not report_data.get("data"):
            raise ValueError("cannot infer source streams; pass --source-data")
        source_data = _existing_reference(report_data["data"], report)
    return prediction, report, index, source_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate provenance and compute endpoint-grid stream diagnostics."
    )
    parser.add_argument("prediction", help="Phase16-style stream_predictions.npz")
    parser.add_argument("--report", help="stream_report.json; defaults beside prediction")
    parser.add_argument("--index", help="sequence_index.json; inferred from report when possible")
    parser.add_argument("--source-data", help="directory containing indexed source streams")
    parser.add_argument("--baseline", help="previous audit JSON for paired recording deltas")
    parser.add_argument("--out", help="output JSON; defaults to stream_audit.json beside prediction")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-unit", choices=("recording", "subject"), default="recording")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    prediction, report, index, source_data = _infer_paths(args)
    baseline = None
    if args.baseline:
        baseline_path = Path(args.baseline).expanduser().resolve()
        baseline = json.loads(baseline_path.read_text())
        baseline["_audit_file"] = {
            "path": str(baseline_path),
            "sha256": sha256_file(baseline_path),
        }
    result = audit_stream_predictions(
        prediction,
        report,
        index,
        source_data,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        bootstrap_unit=args.bootstrap_unit,
        baseline_audit=baseline,
    )
    output = Path(args.out).expanduser().resolve() if args.out else prediction.with_name("stream_audit.json")
    atomic_write_json(output, result)
    print(json.dumps({
        "output": str(output),
        "raw_f1_50": result["metrics"]["raw_argmax"]["f1_50"],
        "deployed_f1_50": result["metrics"]["deployed_decoded"]["f1_50"],
    }, indent=2))


if __name__ == "__main__":
    main()
