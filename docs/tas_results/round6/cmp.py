"""Round 6: paired comparison of variants with a baseline run family on the dev subjects.

Usage (repo root): PYTHONPATH=src [R6_SEEDS=0,1,2] python outputs/tas/r6/cmp.py BASE VARIANT [VARIANT ...]
BASE / VARIANT are run-name prefixes under outputs/tas (seed suffix _s<seed> is appended). Each variant is
compared with BASE on the recordings the variant scored (enrolment variants score fewer): seed-ensemble raw and
CUSUM(0.5, 0.5, 0) metrics, and per-subject paired deltas.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import DECODERS, KEYS, scored, streams, summary  # noqa: E402

seeds = os.environ.get("R6_SEEDS", "0,1,2").split(",")


def ens(v):
    runs = "+".join(f"outputs/tas/{v}_s{s}" for s in seeds)
    return streams(runs, runs)


base_name = sys.argv[1]
base, decim = ens(base_name)
report = {}
print(f"seeds {seeds}\n{'arm':22s} {'view':6s} {'recs':>4s} " + " ".join(f"{k[:9]:>9s}" for k in KEYS))
for name in sys.argv[2:]:
    var, _ = ens(name)
    common = {r: base[r] for r in var}
    report[name] = {}
    for dec in DECODERS:
        rows = {}
        for tag, d in ((base_name, common), (name, var)):
            pooled, per = summary(*scored(d, decim, dec))
            rows[tag] = per
            report[name][f"{tag}_{dec}"] = {"pooled": pooled, "per_subject": per}
            print(f"{tag:22s} {dec:6s} {len(d):4d} " + " ".join(f"{pooled[k]:9.4f}" for k in KEYS))
        line = []
        for k in KEYS:
            d = [rows[name][s][k] - rows[base_name][s][k] for s in rows[name]]
            line.append(f"{k[:9]} {np.mean(d):+.4f} ({sum((x < 0) if 'false' in k else (x > 0) for x in d)}/{len(d)})")
        print(f"  paired per subject, {dec}: " + "; ".join(line))
with open(f"outputs/tas/r6/cmp_{'_'.join(sys.argv[2:])[:60]}_seeds{''.join(seeds)}.json", "w") as h:
    json.dump(report, h, indent=1)
