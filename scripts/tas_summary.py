"""Summarise tas_causal.py runs: selection score on folds f1-f4, report on calib.

Usage: PYTHONPATH=src python scripts/tas_summary.py outputs/tas/s1_cv5_allfit_s0 outputs/tas/s2_*
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tas_causal import stream_metrics  # noqa: E402

KEYS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
        "background_false_positive_rate", "short_action_recall_majority")
SHORT = ("acc", "mF1", "F1@50", "edit", "target", "bgFP", "short")


def load(run, folds):
    gts, preds = {}, {}
    for fold in folds:
        z = np.load(Path(run) / f"pred_{fold}.npz")
        for key in z.files:
            if key.startswith("gt_"):
                rec = key[3:]
                gts[rec], preds[rec] = z[key], z[f"pred_{rec}"]
    return gts, preds


def main():
    rows = {}
    print(f"{'run':26s} {'split':6s} " + " ".join(f"{s:>7s}" for s in SHORT))
    for run in sys.argv[1:]:
        if not (Path(run) / "pred_calib.npz").exists():
            continue
        rows[run] = {}
        for split, folds in (("f1-f4", ("f1", "f2", "f3", "f4")), ("calib", ("calib",))):
            m = stream_metrics(*load(run, folds))
            rows[run][split] = m
            print(f"{Path(run).name:26s} {split:6s} " + " ".join(
                f"{m[k] * (1 if k == 'edit_score' else 100):7.2f}" for k in KEYS))
    Path("outputs/tas/summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
