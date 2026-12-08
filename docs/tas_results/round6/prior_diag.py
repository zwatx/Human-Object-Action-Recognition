"""Round 6 screen (dev only, no retraining): per-worker label-prior adaptation and timing lag.

a) lag: metrics if the decoded labels were advanced by k frames (non-causal oracle).
b) prior shift: oracle per-recording background offset / oracle true prior, and causal online estimates
   (closed loop EM, open loop mean posterior) of the stream's class prior, applied before CUSUM.
Reference prior for a recording = mean ensemble posterior over the other subjects' out-of-fold streams.

Usage (repo root): PYTHONPATH=src python outputs/tas/r6/prior_diag.py [r5_combo]
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import KEYS, streams, summary  # noqa: E402
from tas_decode import decode  # noqa: E402

BG = 13
variant = sys.argv[1] if len(sys.argv) > 1 else "r5_combo"
runs = [f"outputs/tas/{variant}_s{s}" for s in range(3)]
data, decim = streams("+".join(runs), "+".join(runs))
recs = sorted(data)
gt = {r: data[r][0] for r in recs}
prob = {r: data[r][1].astype(np.float64) for r in recs}
CUSUM = ("cusum", (0.5, 0.5, 0.0))


def dec(p, r, bias=0.0):
    return decode(p, np.zeros(len(p)), len(gt[r]), "cusum", (0.5, 0.5, bias), decim)


def row(name, pred, base=None):
    pooled, per = summary(gt, pred)
    line = f"{name:34s} " + " ".join(f"{pooled[k]:7.4f}" for k in KEYS)
    if base is not None:
        d = {k: [per[s][k] - base[s][k] for s in per] for k in KEYS}
        line += "  | d " + " ".join(f"{np.mean(d[k]):+.3f}({sum((x < 0) if 'false' in k else (x > 0) for x in d[k])})" for k in KEYS)
    print(line, flush=True)
    return pooled, per


print(f"{variant}: {len(recs)} recordings\n{'':34s} " + " ".join(f"{k[:7]:>7s}" for k in KEYS))
base_pred = {r: dec(prob[r], r) for r in recs}
_, base = row("baseline CUSUM(0.5,0.5,0)", base_pred)

print("\n(a) advance the decoded labels by k frames at 30 Hz (non-causal oracle)")
for k in (2, 4, 6, 8, 10):
    row(f"advance {k} frames ({k / 30:.2f} s)", {r: np.r_[base_pred[r][k:], np.full(k, base_pred[r][-1])] for r in recs}, base)

print("\n(b) prior shift")
subj = lambda r: r[:3]
ref = {}
for r in recs:
    others = np.concatenate([prob[q] for q in recs if subj(q) != subj(r)])
    ref[r] = others.mean(0)
true = {}
for r in recs:
    g = np.where(gt[r] < 0, BG, gt[r])
    true[r] = (np.bincount(g, minlength=14) + 1.0) / (len(g) + 14)
gprior = {r: np.mean([true[q] for q in recs if subj(q) != subj(r)], 0) for r in recs}

# global offsets, then the oracle per-recording offset (by frame accuracy)
offs = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
for b in (-0.5, -0.25, 0.25, 0.5):
    row(f"global bg offset {b:+.2f}", {r: dec(prob[r], r, b) for r in recs}, base)
best = {}
for r in recs:
    acc = {b: np.mean(dec(prob[r], r, b) == gt[r]) for b in offs}
    best[r] = max(acc, key=acc.get)
row("ORACLE per-recording bg offset", {r: dec(prob[r], r, best[r]) for r in recs}, base)
print("   chosen offsets:", {r: best[r] for r in recs})


def reweight(p, w):
    q = p * w
    return q / q.sum(1, keepdims=True)


for gam in (0.5, 1.0):
    row(f"ORACLE true prior ratio^{gam}", {r: dec(reweight(prob[r], (true[r] / gprior[r]) ** gam), r) for r in recs}, base)
    w2 = {}
    for r in recs:
        w = np.full(14, ((1 - true[r][BG]) / (1 - gprior[r][BG])) ** gam)
        w[BG] = (true[r][BG] / gprior[r][BG]) ** gam
        w2[r] = w
    row(f"ORACLE true bg-share ratio^{gam}", {r: dec(reweight(prob[r], w2[r]), r) for r in recs}, base)


def online(p, pi0, n0, mode, gam, bg_only, cap=None):
    """Causal: the weight at frame t uses frames < t only."""
    counts = n0 * pi0.copy()
    out = np.empty_like(p)
    for t in range(len(p)):
        pi = counts / counts.sum()
        if bg_only:
            w = np.full(14, (1 - pi[BG]) / (1 - pi0[BG]))
            w[BG] = pi[BG] / pi0[BG]
        else:
            w = pi / pi0
        q = p[t] * w ** gam
        q /= q.sum()
        out[t] = q
        counts += q if mode == "em" else p[t]
        if cap and counts.sum() > cap:
            counts *= cap / counts.sum()
    return out


report = {}
for bg_only in (True, False):
    for mode, gam in (("em", 1.0), ("open", 1.0), ("open", 2.0), ("open", 3.0)):
        for n0 in (450, 1800, 5400):
            name = f"{'bg' if bg_only else 'all'} {mode} g{gam:g} n0={n0}"
            pooled, _ = row(name, {r: dec(online(prob[r], ref[r], n0, mode, gam, bg_only), r) for r in recs}, base)
            report[name] = pooled
with open(f"outputs/tas/r6/prior_diag_{variant}.json", "w") as h:
    json.dump(report, h, indent=1)

# (c) what the missed classes are predicted as
yt = np.concatenate([np.where(gt[r] < 0, BG, gt[r]) for r in recs])
yp = np.concatenate([np.where(base_pred[r] < 0, BG, base_pred[r]) for r in recs])
for c in (0, 7, 9):
    m = yt == c
    print(f"class {c}: frames {m.sum()}, predicted as", {int(k): round(float(v), 2) for k, v in zip(*np.unique(yp[m], return_counts=True)) for v in [v / m.sum()] if v > 0.03})
