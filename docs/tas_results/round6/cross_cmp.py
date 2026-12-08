"""Round 6 control: is the enrolment gain specific to the worker? Runs xA / xB enrol only the first / second
subject of each fold (full session, true labels) but score the same recordings. For the 8 subjects of f1-f4:
own = the subject's own session was enrolled; other = only the fold partner's session was enrolled;
base = r5_rncausal (nobody enrolled). Seed ensemble + CUSUM, per-subject paired deltas.
Usage: PYTHONPATH=src R6_SEEDS=0 python outputs/tas/r6/cross_cmp.py"""
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import KEYS, scored, streams, summary  # noqa: E402

seeds = os.environ.get("R6_SEEDS", "0,1,2").split(",")
A = ("P01", "P04", "P09", "P11")
B = ("P03", "P08", "P10", "P12")


def ens(v):
    runs = "+".join(f"outputs/tas/{v}_s{s}" for s in seeds)
    return streams(runs, runs)


base, decim = ens("r5_rncausal")
xa, _ = ens("r6_enxA")
xb, _ = ens("r6_enxB")
recs = sorted(r for r in xa if r[:3] in A + B)
arms = {"base (nobody enrolled)": {r: base[r] for r in recs},
        "other worker enrolled": {r: (xb if r[:3] in A else xa)[r] for r in recs},
        "own session enrolled": {r: (xa if r[:3] in A else xb)[r] for r in recs}}
per = {}
print(f"seeds {seeds}, {len(recs)} recordings\n{'':26s} " + " ".join(f"{k[:9]:>9s}" for k in KEYS))
for name, d in arms.items():
    pooled, per[name] = summary(*scored(d, decim, "cusum"))
    print(f"{name:26s} " + " ".join(f"{pooled[k]:9.4f}" for k in KEYS))
for a, b in (("other worker enrolled", "base (nobody enrolled)"), ("own session enrolled", "other worker enrolled")):
    line = []
    for k in KEYS:
        d = [per[a][s][k] - per[b][s][k] for s in per[a]]
        line.append(f"{k[:9]} {np.mean(d):+.4f} ({sum((x < 0) if 'false' in k else (x > 0) for x in d)}/{len(d)})")
    print(f"paired {a} - {b}: " + "; ".join(line))
