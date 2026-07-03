"""Recompute object-identity metrics in existing reports from saved predictions.

Applies the corrected pooled definition (docs/phase3_metric_fix_proposal.md) to
run reports without retraining: patches object_identity in each report.json from
its val_preds.npz, then re-runs har.aggregate for every *_summary.json found.

Usage: PYTHONPATH=src .venv/bin/python scripts/recompute_object_metrics.py outputs/phase0 outputs/phase1 outputs/phase3
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from har.evaluate import object_identity_metrics  # noqa: E402


def patch_report(run: Path) -> None:
    report_path = run / "report.json"
    report = json.load(open(report_path))
    preds = np.load(run / "val_preds.npz")
    classes = json.load(open(Path(report["data"]) / "classes.json"))
    labels = [c["label"] for c in classes]
    report["object_identity"] = object_identity_metrics(preds["y_true"], preds["y_pred"], labels)
    json.dump(report, open(report_path, "w"), indent=2)
    pooled = report["object_identity"]["pooled"]
    print(
        f"{run}: confusion {pooled['object_confusion_rate']:.4f}"
        f" cross_verb {pooled['cross_verb_rate']:.4f}"
        f" supergroup {pooled['takeput_supergroup_confusion_rate']:.4f}"
    )


def main() -> None:
    roots = [Path(p) for p in sys.argv[1:]]
    if not roots:
        sys.exit("usage: recompute_object_metrics.py <outputs dir> [...]")
    summaries = []
    for root in roots:
        for report_path in sorted(root.rglob("report.json")):
            run = report_path.parent
            if (run / "val_preds.npz").exists():
                patch_report(run)
            else:
                print(f"{run}: no val_preds.npz, skipped")
        summaries.extend(sorted(root.rglob("*_summary.json")))
    for summary_path in summaries:
        runs = json.load(open(summary_path))["runs"]
        subprocess.run(
            [sys.executable, "-m", "har.aggregate", "--runs", *runs, "--out", str(summary_path)],
            check=True,
        )


if __name__ == "__main__":
    main()
