"""Step 2: post-hoc causal decoders over saved tas_causal.py probabilities.

Decoder settings are chosen on the pooled out-of-fold predictions of folds f1-f4
only, then applied unchanged to the calib fold (P13/P14), so the comparison with
the true-S3 calibration reference does not tune on its own test subjects.

Usage: PYTHONPATH=src python scripts/tas_decode.py --runs outputs/tas/s1_cv5_allfit_s0 ...
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tas_causal import BG, stream_metrics  # noqa: E402

DECIM = 2
SELECT_FOLDS = ("f1", "f2", "f3", "f4")


def ema(prob, alpha):
    out = np.empty_like(prob)
    acc = prob[0]
    for t in range(len(prob)):
        acc = alpha * prob[t] + (1 - alpha) * acc if t else prob[0]
        out[t] = acc
    return out


def hysteresis(labels, hold):
    """Switch to a new label only after it has been argmax for `hold` frames."""
    out = np.empty_like(labels)
    cur, cand, run = labels[0], labels[0], 0
    for t, lab in enumerate(labels):
        if lab == cur:
            run = 0
        elif lab == cand:
            run += 1
        else:
            cand, run = lab, 1
        if lab != cur and run >= hold:
            cur, run = lab, 0
        out[t] = cur
    return out


def decode(prob15, length30, alpha, hold):
    p = ema(prob15.astype(np.float32), alpha) if alpha < 1 else prob15
    lab = hysteresis(p.argmax(1), hold) if hold > 1 else p.argmax(1)
    lab30 = lab[np.minimum(np.arange(length30) // DECIM, len(lab) - 1)]
    return np.where(lab30 == BG, -1, lab30)


def load(run):
    folds = {}
    for path in sorted(Path(run).glob("pred_*.npz")):
        z = np.load(path)
        recs = [k[3:] for k in z.files if k.startswith("gt_")]
        folds[path.stem[5:]] = {r: (z[f"gt_{r}"], z[f"prob15_{r}"]) for r in recs}
    return folds


def score(folds, names, alpha, hold):
    gts, preds = {}, {}
    for f in names:
        for rec, (gt, prob) in folds[f].items():
            gts[rec], preds[rec] = gt, decode(prob, len(gt), alpha, hold)
    return stream_metrics(gts, preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/tas/step2_decoders.json")
    args = ap.parse_args()
    grid = list(itertools.product((1.0, 0.5, 0.3, 0.2), (1, 2, 3, 4, 6)))
    report = {"grid": grid, "runs": {}}
    for run in args.runs:
        folds = load(run)
        sel = {f"{a}_{h}": score(folds, SELECT_FOLDS, a, h) for a, h in grid}
        # Selection objective: mean of the main segmental + frame metrics.
        def objective(m):
            return m["f1_50"] + m["edit_score"] / 100 + m["frame_macro_f1"]
        best = max(sel, key=lambda k: objective(sel[k]))
        a, h = map(float, best.split("_"))
        calib = {"raw": score(folds, ("calib",), 1.0, 1), "selected": score(folds, ("calib",), a, int(h))}
        report["runs"][run] = {"selected": best, "selection_metrics": sel[best],
                               "selection_raw": sel["1.0_1"], "calib": calib}
        keys = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
                "background_false_positive_rate", "short_action_recall_majority")
        print(run, "selected alpha,hold =", best)
        for name, m in (("sel raw", sel["1.0_1"]), ("sel best", sel[best]),
                        ("calib raw", calib["raw"]), ("calib dec", calib["selected"])):
            print(f"  {name:10s}", " ".join(f"{k[:12]}={m[k]:.4f}" for k in keys))
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
