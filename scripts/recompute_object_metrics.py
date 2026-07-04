"""Recompute object-identity metrics in existing reports from saved predictions.

Applies the corrected pooled definition (docs/phase3_metric_fix_proposal.md) to
run reports without retraining: patches object_identity in each report.json from
its val_preds.npz, then re-runs har.aggregate for every *_summary.json found.

Usage: PYTHONPATH=src .venv/bin/python scripts/recompute_object_metrics.py [--check] outputs/phase0 outputs/phase1 outputs/phase3
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from har.evaluate import object_identity_metrics  # noqa: E402


def load_groups(data_dir: Path):
    groups_path = data_dir / "verb_groups.json"
    return json.load(open(groups_path)) if groups_path.exists() else None


def recomputed_object_identity(report, preds):
    data_dir = Path(report["data"])
    classes = json.load(open(data_dir / "classes.json"))
    labels = [c["label"] for c in classes]
    return object_identity_metrics(preds["y_true"], preds["y_pred"], labels, groups=load_groups(data_dir))


def patch_report(run: Path, check=False) -> bool:
    report_path = run / "report.json"
    report = json.load(open(report_path))
    preds = np.load(run / "val_preds.npz")
    new_metrics = recomputed_object_identity(report, preds)
    same = report.get("object_identity") == new_metrics
    if check:
        status = "OK" if same else "DIFF"
        print(f"{run}: {status}")
        return same
    report["object_identity"] = new_metrics
    json.dump(report, open(report_path, "w"), indent=2)
    pooled = new_metrics["pooled"]
    print(
        f"{run}: confusion {pooled['object_confusion_rate']:.4f}"
        f" cross_verb {pooled['cross_verb_rate']:.4f}"
        f" supergroup {pooled['takeput_supergroup_confusion_rate']:.4f}"
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="recompute metrics without writing; exit non-zero if any report differs")
    ap.add_argument("roots", nargs="+", help="output directories to scan")
    args = ap.parse_args()
    roots = [Path(p) for p in args.roots]
    if not roots:
        sys.exit("usage: recompute_object_metrics.py <outputs dir> [...]")
    summaries = []
    ok = True
    for root in roots:
        for report_path in sorted(root.rglob("report.json")):
            run = report_path.parent
            if (run / "val_preds.npz").exists():
                ok = patch_report(run, check=args.check) and ok
            else:
                print(f"{run}: no val_preds.npz, skipped")
        summaries.extend(sorted(root.rglob("*_summary.json")))
    if args.check:
        if not ok:
            raise SystemExit(1)
        return
    for summary_path in summaries:
        runs = json.load(open(summary_path))["runs"]
        subprocess.run(
            [sys.executable, "-m", "har.aggregate", "--runs", *runs, "--out", str(summary_path)],
            check=True,
        )


if __name__ == "__main__":
    main()
