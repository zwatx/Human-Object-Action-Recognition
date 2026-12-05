"""Step 2: post-hoc causal decoders over saved tas_causal.py probabilities.

Decoder settings are chosen on the pooled out-of-fold predictions of folds f1-f4
only, then applied unchanged to the calib fold (P13/P14), so the comparison with
the true-S3 calibration reference does not tune on its own test subjects.

Decoders: EMA smoothing, and the repository's margin-or-persistence rule
(har.online_decoding) with an optional boundary bonus from the action-start head
(runs trained without the head use a zero boundary signal).

Usage: PYTHONPATH=src python scripts/tas_decode.py --runs outputs/tas/s1_cv5_allfit_s0 ...
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from har.online_decoding import decode_recording  # noqa: E402
from tas_causal import BG, stream_metrics  # noqa: E402

SELECT_FOLDS = ("f1", "f2", "f3", "f4")
KEYS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
        "background_false_positive_rate", "short_action_recall_majority", "onset_latency_median_s")


def ema(prob, alpha):
    out = np.empty_like(prob)
    acc = prob[0]
    for t in range(len(prob)):
        acc = alpha * prob[t] + (1 - alpha) * acc if t else prob[0]
        out[t] = acc
    return out


def grid():
    yield ("argmax", ())
    for alpha in (0.5, 0.3, 0.2):
        yield ("ema", (alpha,))
    for sustain, margin, bonus in itertools.product((2, 3, 4), (0.5, 1.0, 2.0), (0.0, 1.0, 2.0, 4.0)):
        yield ("mop", (sustain, margin, bonus))


def decode(prob15, bnd15, length30, method, params, decim):
    prob = prob15.astype(np.float64)
    if method == "argmax":
        lab = prob.argmax(1)
    elif method == "ema":
        lab = ema(prob, params[0]).argmax(1)
    else:
        sustain, margin, bonus = params
        lab = decode_recording(prob, bnd15, "margin_or_persistence",
                               {"sustain": sustain, "log_margin": margin, "boundary_bonus": bonus})
    lab30 = lab[np.minimum(np.arange(length30) // decim, len(lab) - 1)]  # hold the latest model frame
    return np.where(lab30 == BG, -1, lab30)


def load(run):
    decim = int(json.loads((Path(run) / "results.json").read_text())["args"]["decim"])
    folds = {"_decim": decim}
    for path in sorted(Path(run).glob("pred_*.npz")):
        z = np.load(path)
        recs = [k[3:] for k in z.files if k.startswith("gt_")]
        folds[path.stem[5:]] = {
            r: (z[f"gt_{r}"], z[f"prob15_{r}"],
                z[f"bnd15_{r}"].astype(np.float64) if f"bnd15_{r}" in z.files else np.zeros(len(z[f"prob15_{r}"])))
            for r in recs
        }
    return folds


def score(folds, names, method, params):
    gts, preds = {}, {}
    for f in names:
        for rec, (gt, prob, bnd) in folds[f].items():
            gts[rec], preds[rec] = gt, decode(prob, bnd, len(gt), method, params, folds["_decim"])
    return stream_metrics(gts, preds)


def objective(m):
    return m["f1_50"] + m["edit_score"] / 100 + m["frame_macro_f1"]


def fmt(m):
    return " ".join(f"{k[:12]}={m[k]:.4f}" if m[k] is not None else f"{k[:12]}=NA" for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[],
                    help="select on this run's f1-f4 and apply to its own calib fold")
    ap.add_argument("--pairs", nargs="+", default=[], metavar="SELECT_RUN:APPLY_RUN",
                    help="select on SELECT_RUN's f1-f4 (e.g. trained with --holdout-calib), apply to APPLY_RUN's calib")
    ap.add_argument("--out", default="outputs/tas/step2_decoders.json")
    args = ap.parse_args()
    report = {"runs": {}}
    for item in list(args.runs) + list(args.pairs):
        sel_run, run = item.split(":") if ":" in item else (item, item)
        sel_folds, folds = load(sel_run), load(run)
        sel = {f"{m}{p}": (m, p, score(sel_folds, SELECT_FOLDS, m, p)) for m, p in grid()}
        best = max(sel, key=lambda k: objective(sel[k][2]))
        method, params, best_m = sel[best]
        calib = {"raw": score(folds, ("calib",), "argmax", ()),
                 "selected": score(folds, ("calib",), method, params)}
        report["runs"][item] = {"selection_run": sel_run, "apply_run": run, "selected": best, "selection_metrics": best_m,
                               "selection_raw": sel["argmax()"][2], "calib": calib,
                               "selection_grid": {k: v[2] for k, v in sel.items()}}
        print(item, "selected:", best)
        for name, m in (("sel raw", sel["argmax()"][2]), ("sel best", best_m),
                        ("calib raw", calib["raw"]), ("calib dec", calib["selected"])):
            print(f"  {name:10s}", fmt(m))
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
