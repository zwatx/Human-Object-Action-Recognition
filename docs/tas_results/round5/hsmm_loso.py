"""Round 5 test A: causal explicit-duration HSMM filter vs CUSUM, nested leave-one-subject-out.

Inputs are saved out-of-fold 3-seed-ensemble probabilities for the 12 non-final subjects:
f1-f4 subjects from s2d_ctrl_hold_s* (trained without P13/P14), P13/P14 from s2_smooth03* (calib
fold), P15/P16 from selection_s* (trained on the fit subjects). No final-subject data is read.

For each held-out subject: durations (log-normal per class), bigram and class prior are fitted on
the other 11 subjects' ground truth; decoder settings of each family are chosen on those 11
subjects' predictions with the README's constrained rule (max edit with target macro-F1 within
0.005 and frame macro-F1 within 0.01 of mop(4, 1.0, 0)); the held-out subject is decoded once.

Run from the repo root: PYTHONPATH=src python outputs/tas/r5/hsmm_loso.py
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "scripts")
from tas_decode import decode, load  # noqa: E402
from tas_causal import BG, NUM_CLASSES, stream_metrics  # noqa: E402

C = NUM_CLASSES + 1
D = 150  # duration bins at 15 Hz (10 s); the last one absorbs longer segments
OUT = "outputs/tas/r5/hsmm_loso.json"
SOURCES = [("s2d_ctrl_hold", ("f1", "f2", "f3", "f4"), None),
           ("s2_smooth03", ("calib",), None),
           ("selection", ("selection",), ("P15", "P16"))]
FILTERS = list(itertools.product((0.0, 0.5), (0.4, 0.7, 1.0), (0.0, 1.0)))  # kappa, temperature, grammar weight
RULES = [("argmax",), ("tau", 0.6), ("tau", 0.8), ("cusum", 0.5, 0.5), ("cusum", 1.0, 0.5)]
CUSUM_GRID = [(h, d, b) for b in (0.0, 0.25, 0.5, 1.0) for h, d in itertools.product((0.5, 1.0, 1.5, 2.0), (0.5, 0.75, 1.0))]
REF = ("mop", (4, 1.0, 0.0))
FROZEN = ("cusum", (0.5, 0.5, 0.0))
DATA = {}


def runs(base):
    names = [base, base + "_s1", base + "_s2"] if base == "s2_smooth03" else [f"{base}_s{s}" for s in range(3)]
    return "+".join(f"outputs/tas/{n}" for n in names)


def load_all():
    data, decim = {}, None
    for base, folds, keep in SOURCES:
        F = load(runs(base))
        decim = F["_decim"]
        for f in folds:
            for rec, (gt, prob, _) in F[f].items():
                if keep is None or rec[:3] in keep:
                    data[rec] = (gt, prob)
    return data, decim


def segments(gt30):
    lab = np.where(gt30 < 0, BG, gt30)
    cut = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(lab)]
    return [(int(lab[s]), e - s) for s, e in zip(starts, ends)]


def fit_stats(recs, decim):
    durs = {c: [] for c in range(C)}
    trans = np.ones((C, C))  # Dirichlet(1) smoothing
    frames = np.ones(C)
    for r in recs:
        segs = segments(DATA[r][0])
        for c, n in segs:
            durs[c].append(max(1, -(-n // decim)))
            frames[c] += n
        for (a, _), (b, _) in zip(segs, segs[1:]):
            trans[a, b] += 1
    np.fill_diagonal(trans, 0.0)
    trans /= trans.sum(1, keepdims=True)
    d = np.arange(1, D + 1)
    haz = np.empty((C, D))
    for c in range(C):
        x = np.log(np.array(durs[c], float)) if len(durs[c]) > 1 else np.log([5.0, 20.0])
        mu, sd = x.mean(), max(x.std(), 0.3)
        edges = np.log(np.r_[d - 0.5, D + 0.5])
        from math import erf, sqrt
        cdf = np.array([0.5 * (1 + erf((e - mu) / (sd * sqrt(2)))) for e in edges])
        pmf = np.diff(cdf)
        surv = 1.0 - cdf[:-1]  # P(dur >= d)
        haz[c, :-1] = pmf[:-1] / np.maximum(surv[:-1], 1e-12)
        long = np.array([v for v in durs[c] if v >= D], float)
        haz[c, -1] = 1.0 / (long.mean() - D + 1) if len(long) else 1.0 / D
    return np.clip(haz, 1e-4, 1 - 1e-4), trans, frames / frames.sum()


def hsmm_marginals(prob, haz, trans, prior, kappa, temp, beta):
    logp = np.log(np.maximum(prob, 1e-9))
    em = np.exp(temp * (logp - kappa * np.log(prior)))
    em /= em.max(1, keepdims=True)
    A = trans ** beta if beta else np.where(np.eye(C, dtype=bool), 0.0, 1.0)
    A = A / A.sum(1, keepdims=True)
    alpha = np.zeros((C, D))
    alpha[:, 0] = prior * em[0]
    alpha /= alpha.sum()
    out = np.empty((len(prob), C))
    out[0] = alpha.sum(1)
    stay_h = 1.0 - haz
    for t in range(1, len(prob)):
        exit_ = (alpha * haz).sum(1)
        stay = alpha * stay_h
        new = np.empty_like(alpha)
        new[:, 1:] = stay[:, :-1]
        new[:, -1] += stay[:, -1]
        new[:, 0] = exit_ @ A
        new *= em[t][:, None]
        alpha = new / new.sum()
        out[t] = alpha.sum(1)
    return out


def commit(marg, rule):
    if rule[0] == "argmax":
        return marg.argmax(1)
    if rule[0] == "cusum":
        from tas_decode import cusum
        return cusum(np.log(np.maximum(marg, 1e-9)), rule[1], rule[2])
    tau, cur = rule[1], int(marg[0].argmax())
    out = np.empty(len(marg), dtype=np.int64)
    for t in range(len(marg)):
        k = int(marg[t].argmax())
        if k != cur and marg[t, k] > tau:
            cur = k
        out[t] = cur
    return out


def to30(lab, n30, decim):
    lab30 = lab[np.minimum(np.arange(n30) // decim, len(lab) - 1)]
    return np.where(lab30 == BG, -1, lab30)


def init():
    global DATA, DECIM
    DATA, DECIM = load_all()


def job(args):
    """Decode every recording with the stats fitted without `held`; returns {config: {rec: pred30}}."""
    held, f = args
    stats = fit_stats([r for r in DATA if r[:3] != held], DECIM)
    res = {}
    for rec, (gt, prob) in DATA.items():
        marg = hsmm_marginals(prob, *stats, *f)
        for rule in RULES:
            res.setdefault(str((f, rule)), {})[rec] = to30(commit(marg, rule), len(gt), DECIM).astype(np.int8)
    return held, res


def constrained(cands, ref):
    ok = [k for k, m in cands.items() if m["target_macro_f1"] >= ref["target_macro_f1"] - 0.005
          and m["frame_macro_f1"] >= ref["frame_macro_f1"] - 0.01]
    return max(ok, key=lambda k: cands[k]["edit_score"]) if ok else None


KEYS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
        "background_false_positive_rate", "onset_latency_median_s")


def brief(m):
    return {k: m[k] for k in KEYS}


def main():
    t0 = time.time()
    init()
    subj = sorted({r[:3] for r in DATA})
    print(len(DATA), "recordings,", len(subj), "subjects:", subj, flush=True)
    gts = {r: DATA[r][0] for r in DATA}
    fixed = {"raw": ("argmax", ()), "ref": REF, "frozen": FROZEN}
    fixed.update({f"cusum{p}": ("cusum", p) for p in CUSUM_GRID})
    base = {k: {r: decode(p, np.zeros(len(p)), len(g), m, prm, DECIM) for r, (g, p) in DATA.items()}
            for k, (m, prm) in fixed.items()}
    print("fixed decoders done", round(time.time() - t0), "s", flush=True)
    with Pool(int(os.environ.get("R5_PROCS", "6")), initializer=init) as pool:
        hs = {}
        for held, res in pool.imap_unordered(job, [(s, f) for s in subj for f in FILTERS]):
            for k, v in res.items():
                hs.setdefault(held, {}).setdefault(k, {}).update(v)
    print("hsmm filtering done", round(time.time() - t0), "s", flush=True)

    def met(pred, recs):
        return stream_metrics({r: gts[r] for r in recs}, {r: pred[r].astype(np.int64) for r in recs})

    chosen, held_pred = {}, {"raw": {}, "ref": {}, "frozen": {}, "cusum_nested": {}, "hsmm_nested": {}}
    for s in subj:
        inner = [r for r in DATA if r[:3] != s]
        test = [r for r in DATA if r[:3] == s]
        ref = met(base["ref"], inner)
        cus = {k: met(base[k], inner) for k in base if k.startswith("cusum(")}
        hsm = {k: met(v, inner) for k, v in hs[s].items()}
        kc, kh = constrained(cus, ref), constrained(hsm, ref)
        fallback = {}
        for fam, cands in (("cusum", cus), ("hsmm", hsm)):
            if (kc if fam == "cusum" else kh) is None:  # nothing meets the constraint: best combined score
                best = max(cands, key=lambda k: cands[k]["edit_score"] / 100 + cands[k]["target_macro_f1"]
                           + cands[k]["frame_macro_f1"])
                fallback[fam] = best
                kc, kh = (best, kh) if fam == "cusum" else (kc, best)
        if s == subj[0]:
            print("inner ref", brief(ref), flush=True)
            for k in sorted(hsm, key=lambda k: -hsm[k]["edit_score"])[:8]:
                print("  hsmm", k, {x: round(hsm[k][x], 3) for x in ("edit_score", "target_macro_f1", "frame_macro_f1",
                                                                 "background_false_positive_rate")}, flush=True)
            for k in sorted(cus, key=lambda k: -cus[k]["edit_score"])[:4]:
                print("  cusum", k, {x: round(cus[k][x], 3) for x in ("edit_score", "target_macro_f1", "frame_macro_f1",
                                                                  "background_false_positive_rate")}, flush=True)
        chosen[s] = {"cusum": kc, "hsmm": kh, "fallback": fallback, "inner_cusum": brief(cus[kc]), "inner_hsmm": brief(hsm[kh])}
        for r in test:
            held_pred["raw"][r] = base["raw"][r]
            held_pred["ref"][r] = base["ref"][r]
            held_pred["frozen"][r] = base["frozen"][r]
            held_pred["cusum_nested"][r] = base[kc][r]
            held_pred["hsmm_nested"][r] = hs[s][kh][r]
        print(s, "cusum", kc, "| hsmm", kh, flush=True)
    recs = sorted(DATA)
    pooled = {k: brief(met(v, recs)) for k, v in held_pred.items()}
    per_subject = {k: {s: brief(met(v, [r for r in recs if r[:3] == s])) for s in subj} for k, v in held_pred.items()}
    paired = {}
    for a, b in (("hsmm_nested", "cusum_nested"), ("hsmm_nested", "frozen")):
        paired[f"{a}-{b}"] = {}
        for k in ("edit_score", "f1_50", "target_macro_f1", "frame_macro_f1", "background_false_positive_rate"):
            d = [per_subject[a][s][k] - per_subject[b][s][k] for s in subj]
            paired[f"{a}-{b}"][k] = {"mean": float(np.mean(d)), "a_better": int(sum((x < 0) if "false" in k else (x > 0) for x in d)),
                                     "subjects": len(d)}
    # Frontier: every config scored on all 12 subjects, each subject decoded with stats fitted without it.
    frontier = {}
    for k in hs[subj[0]]:
        frontier["hsmm " + k] = brief(met({r: hs[r[:3]][k][r] for r in recs}, recs))
    for k in base:
        frontier[k] = brief(met(base[k], recs))
    out = {"subjects": subj, "recordings": recs, "chosen": chosen, "pooled": pooled, "per_subject": per_subject,
           "paired": paired, "frontier": frontier, "filters": FILTERS, "rules": RULES, "D": D}
    with open(OUT, "w") as h:
        json.dump(out, h, indent=1, default=float)
    for k, m in pooled.items():
        print(f"{k:14s}", " ".join(f"{x[:10]}={m[x]:.4f}" for x in KEYS))
    print(json.dumps(paired, indent=1))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
