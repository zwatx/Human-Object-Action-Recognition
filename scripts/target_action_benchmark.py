#!/usr/bin/env python3
"""Build the frozen four-action descriptive benchmark packet."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from har.target_benchmark import build_report, render_html, report_csv


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions", default="docs/phase38_target_probe_predictions.npz"
    )
    parser.add_argument(
        "--probe-manifest", default="docs/phase38_target_probe_manifest.json"
    )
    parser.add_argument(
        "--sequence-index", default="data/phase18_embeddings_dev_s0/sequence_index.json"
    )
    parser.add_argument(
        "--stream-root", default="data/processed_xsubject_phase16/streams"
    )
    parser.add_argument("--output", default="docs/target_action_benchmark")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=380003)
    args = parser.parse_args()

    report = build_report(
        Path(args.predictions).resolve(),
        Path(args.probe_manifest).resolve(),
        Path(args.sequence_index).resolve(),
        Path(args.stream_root).resolve(),
        resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    output = Path(args.output).resolve()
    _atomic_write(
        output / "benchmark.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(output / "benchmark.csv", report_csv(report))
    _atomic_write(output / "benchmark.html", render_html(report) + "\n")
    print(
        f"wrote {output}: ordered macro-F1="
        f"{report['metrics']['ordered']['macro_f1']:.4f}, "
        f"best={report['conclusion']['best_condition_by_macro_f1']}"
    )


if __name__ == "__main__":
    main()
