"""Step 2: post-hoc causal decoders over saved tas_causal.py probabilities.

Decoder settings are chosen on the pooled out-of-fold predictions of folds f1-f4
only, then applied unchanged to the calib fold (P13/P14), so the comparison with
the true-S3 calibration reference does not tune on its own test subjects.

Decoders: EMA smoothing, the repository's margin-or-persistence rule
(har.online_decoding) with an optional boundary bonus from the action-start head
(runs trained without the head use a zero boundary signal), and (grid v2) a
two-vote margin rule against the strongest competitor ("mop2") and Page's CUSUM
switching, each with a background log-probability offset.

A run argument may join several runs with "+" (e.g. three seeds); their
probabilities are averaged (seed ensemble) before decoding.

Selection rules: "objective" maximises F1@50 + edit/100 + macro-F1; "constrained"
maximises edit among settings whose target macro-F1 is within 0.005 and frame
macro-F1 within 0.01 of the reference decoder mop(4, 1.0, 0) on the same runs.

Usage: PYTHONPATH=src python scripts/tas_decode.py --runs outputs/tas/s1_cv5_allfit_s0 ...
       PYTHONPATH=src python scripts/tas_decode.py --grid v2 --rule constrained \
           --pairs HOLD_S0+HOLD_S1+HOLD_S2:CAL_S0+CAL_S1+CAL_S2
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
REFERENCE = ("mop", (4, 1.0, 0.0))


def ema(prob, alpha):
    out = np.empty_like(prob)
    acc = prob[0]
    for t in range(len(prob)):
        acc = alpha * prob[t] + (1 - alpha) * acc if t else prob[0]
        out[t] = acc
    return out


def cusum(logp, h, drift):
    """Switch to a class once its accumulated log-evidence over the current label exceeds h."""
    S = np.zeros(logp.shape[1])
    out = np.empty(len(logp), dtype=np.int64)
    cur = int(logp[0].argmax())
    for t in range(len(logp)):
        S = np.maximum(0.0, S + logp[t] - logp[t, cur] - drift)
        S[cur] = 0.0
        k = int(S.argmax())
        if S[k] > h:
            cur, S[:] = k, 0.0
        out[t] = cur
    return out


def margin_votes(logp, margin, sustain, votes):
    """Margin-or-persistence whose fast path needs `votes` consecutive proposals and a margin
    over the strongest competitor (incumbent or runner-up)."""
    raw = logp.argmax(1)
    out = raw.copy()
    cur = pend = raw[0]
    count = 0
    for t in range(1, len(raw)):
        prop = raw[t]
        if prop == cur:
            count = 0
        else:
            count = count + 1 if prop == pend else 1
            gap = logp[t, prop] - max(logp[t, cur], np.partition(logp[t], -2)[-2])
            if (gap >= margin and count >= votes) or count >= sustain:
                cur, count = prop, 0
        pend = prop
        out[t] = cur
    return out


def grid(version="v1"):
    if version == "v1":
        yield ("argmax", ())
        for alpha in (0.5, 0.3, 0.2):
            yield ("ema", (alpha,))
        for sustain, margin, bonus in itertools.product((2, 3, 4), (0.5, 1.0, 2.0), (0.0, 1.0, 2.0, 4.0)):
            yield ("mop", (sustain, margin, bonus))
        return
    for bias in (0.0, 0.25, 0.5, 1.0):
        yield ("mop", (4, 1.0, 0.0, bias))
        for sustain, margin, votes in itertools.product((4, 6, 8), (1.0, 1.5, 2.0), (1, 2, 3)):
            yield ("mop2", (margin, sustain, votes, bias))
        for h, drift in itertools.product((0.5, 1.0, 1.5, 2.0), (0.5, 0.75, 1.0)):
            yield ("cusum", (h, drift, bias))


def decode(prob15, bnd15, length30, method, params, decim):
    prob = prob15.astype(np.float64)
    if method == "argmax":
        lab = prob.argmax(1)
    elif method == "ema":
        lab = ema(prob, params[0]).argmax(1)
    elif method == "mop" and len(params) == 3:
        sustain, margin, bonus = params
        lab = decode_recording(prob, bnd15, "margin_or_persistence",
                               {"sustain": sustain, "log_margin": margin, "boundary_bonus": bonus})
    else:  # grid v2: last parameter is the background log-probability offset
        *rest, bias = params
        logp = np.log(np.maximum(prob, 1e-9))
        logp[:, BG] += bias
        if method == "mop":
            sustain, margin, bonus = rest
            q = np.exp(logp - logp.max(1, keepdims=True))
            lab = decode_recording(q / q.sum(1, keepdims=True), bnd15, "margin_or_persistence",
                                   {"sustain": sustain, "log_margin": margin, "boundary_bonus": bonus})
        elif method == "mop2":
            lab = margin_votes(logp, *rest)
        elif method == "cusum":
            lab = cusum(logp, *rest)
        else:
            raise ValueError(f"unknown decoder {method}")
    lab30 = lab[np.minimum(np.arange(length30) // decim, len(lab) - 1)]  # hold the latest model frame
    return np.where(lab30 == BG, -1, lab30)


def load_one(run):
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


def load(run):
    """One run, or several joined with '+' whose probabilities (and boundary scores) are averaged."""
    parts = [load_one(r) for r in run.split("+")]
    if len(parts) == 1:
        return parts[0]
    if len({p["_decim"] for p in parts}) != 1:
        raise SystemExit(f"cannot ensemble runs with different decim: {run}")
    out = {"_decim": parts[0]["_decim"]}
    for fold in parts[0]:
        if fold == "_decim":
            continue
        out[fold] = {
            r: (parts[0][fold][r][0],
                np.mean([p[fold][r][1].astype(np.float64) for p in parts], 0),
                np.mean([p[fold][r][2] for p in parts], 0))
            for r in parts[0][fold]
        }
    return out


def score(folds, names, method, params):
    gts, preds = {}, {}
    for f in names:
        for rec, (gt, prob, bnd) in folds[f].items():
            gts[rec], preds[rec] = gt, decode(prob, bnd, len(gt), method, params, folds["_decim"])
    return stream_metrics(gts, preds)


def objective(m):
    return m["f1_50"] + m["edit_score"] / 100 + m["frame_macro_f1"]


def select(sel, rule):
    if rule == "objective":
        return max(sel, key=lambda k: objective(sel[k][2]))
    ref = sel[f"{REFERENCE[0]}{REFERENCE[1]}"][2]
    ok = [k for k, (_, _, m) in sel.items()
          if m["target_macro_f1"] >= ref["target_macro_f1"] - 0.005 and m["frame_macro_f1"] >= ref["frame_macro_f1"] - 0.01]
    return max(ok, key=lambda k: sel[k][2]["edit_score"])


def fmt(m):
    return " ".join(f"{k[:12]}={m[k]:.4f}" if m[k] is not None else f"{k[:12]}=NA" for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[],
                    help="select on this run's f1-f4 and apply to its own calib fold")
    ap.add_argument("--pairs", nargs="+", default=[], metavar="SELECT_RUN:APPLY_RUN",
                    help="select on SELECT_RUN's f1-f4 (e.g. trained with --holdout-calib), apply to APPLY_RUN's calib")
    ap.add_argument("--grid", choices=["v1", "v2"], default="v1")
    ap.add_argument("--rule", choices=["objective", "constrained"], default="objective")
    ap.add_argument("--out", default="outputs/tas/step2_decoders.json")
    args = ap.parse_args()
    report = {"grid": args.grid, "rule": args.rule, "runs": {}}
    candidates = list(grid(args.grid))
    if args.rule == "constrained" and REFERENCE not in candidates:
        candidates.insert(0, REFERENCE)
    for item in list(args.runs) + list(args.pairs):
        sel_run, run = item.split(":") if ":" in item else (item, item)
        sel_folds, folds = load(sel_run), load(run)
        sel = {f"{m}{p}": (m, p, score(sel_folds, SELECT_FOLDS, m, p)) for m, p in candidates}
        best = select(sel, args.rule)
        method, params, best_m = sel[best]
        calib = {"raw": score(folds, ("calib",), "argmax", ()),
                 "reference": score(folds, ("calib",), *REFERENCE),
                 "selected": score(folds, ("calib",), method, params)}
        report["runs"][item] = {"selection_run": sel_run, "apply_run": run, "selected": best, "selection_metrics": best_m,
                               "selection_raw": score(sel_folds, SELECT_FOLDS, "argmax", ()), "calib": calib,
                               "selection_grid": {k: v[2] for k, v in sel.items()}}
        print(item, "selected:", best)
        for name, m in (("sel best", best_m), ("calib raw", calib["raw"]), ("calib ref", calib["reference"]),
                        ("calib dec", calib["selected"])):
            print(f"  {name:10s}", fmt(m))
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
