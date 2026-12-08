"""Round 6: paired comparison of variants with a baseline run family on the 10 dev subjects.

Usage (repo root): PYTHONPATH=src [R6_SEEDS=0,1,2] python outputs/tas/r6/cmp.py BASE VARIANT [VARIANT ...]
BASE / VARIANT are run-name prefixes under outputs/tas (seed suffix _s<seed> is appended). Prints per-seed raw
means, the seed-ensemble raw and CUSUM(0.5, 0.5, 0) metrics and per-subject paired deltas against BASE.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import DECODERS, KEYS, scored, streams, summary  # noqa: E402

seeds = os.environ.get("R6_SEEDS", "0,1,2").split(",")
report = {}
for v in sys.argv[1:]:
    runs = [f"outputs/tas/{v}_s{s}" for s in seeds]
    per_seed = [summary(*scored(*streams(r, r), "raw"))[0] for r in runs]
    ens, decim = streams("+".join(runs), "+".join(runs))
    report[v] = {"seed_raw_mean": {k: float(np.mean([m[k] for m in per_seed])) for k in KEYS}}
    for dec in DECODERS:
        pooled, per = summary(*scored(ens, decim, dec))
        report[v][f"ens_{dec}"] = {"pooled": pooled, "per_subject": per}
base = sys.argv[1]
print(f"seeds {seeds}\n{'arm':16s} {'view':10s} " + " ".join(f"{k[:10]:>10s}" for k in KEYS))
for name, r in report.items():
    print(f"{name:16s} {'seed mean':10s} " + " ".join(f"{r['seed_raw_mean'][k]:10.4f}" for k in KEYS))
    for dec in DECODERS:
        print(f"{name:16s} {'ens ' + dec:10s} " + " ".join(f"{r[f'ens_{dec}']['pooled'][k]:10.4f}" for k in KEYS))
for name in sys.argv[2:]:
    for dec in DECODERS:
        a, b = report[name][f"ens_{dec}"]["per_subject"], report[base][f"ens_{dec}"]["per_subject"]
        line = []
        for k in KEYS:
            d = [a[s][k] - b[s][k] for s in a]
            better = sum((x < 0) if "false" in k else (x > 0) for x in d)
            line.append(f"{k[:10]} {np.mean(d):+.4f} ({better}/{len(d)})")
        print(f"paired {name} - {base}, ens {dec}: " + "; ".join(line))
with open(f"outputs/tas/r6/cmp_{'_'.join(sys.argv[2:])[:60]}_seeds{''.join(seeds)}.json", "w") as h:
    json.dump(report, h, indent=1)
