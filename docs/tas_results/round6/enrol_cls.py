"""Round 6: per-class frame F1 change from worker enrolment (CUSUM), on the recordings each variant scored.
Usage: PYTHONPATH=src R6_SEEDS=0 python outputs/tas/r6/enrol_cls.py r5_rncausal r6_engtall r6_engt3 ..."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import scored, streams  # noqa: E402

classes = json.loads(Path("docs/model_recovery/true_s3/source_artifacts/prepared/source_data/classes.json").read_text())
name = {c["id"]: c["label"] for c in classes if c["meta_num"] >= 0}
name[13] = "BG"
seeds = os.environ.get("R6_SEEDS", "0,1,2").split(",")


def f1s(d, decim, recs):
    g, p = scored({r: d[r] for r in recs}, decim, "cusum")
    yt = np.concatenate([np.where(g[r] < 0, 13, g[r]) for r in recs])
    yp = np.concatenate([np.where(p[r] < 0, 13, p[r]) for r in recs])
    return f1_score(yt, yp, labels=np.arange(14), average=None, zero_division=0)


def ens(v):
    runs = "+".join(f"outputs/tas/{v}_s{s}" for s in seeds)
    return streams(runs, runs)


base, decim = ens(sys.argv[1])
cols = {}
for v in sys.argv[2:]:
    var, _ = ens(v)
    recs = sorted(r for r in var if r[:3] != "P13")  # P13 has one recording: never enrolled
    cols[v] = (f1s(base, decim, recs), f1s(var, decim, recs))
print(f"{'class':24s} {'base':>6s} " + " ".join(f"{v[3:]:>9s}" for v in cols))
first = next(iter(cols.values()))[0]
for c in range(14):
    print(f"{name[c]:24s} {first[c]:6.3f} " + " ".join(f"{b[c] - a[c]:+9.3f}" for a, b in cols.values()))
print(f"{'macro':24s} {first.mean():6.3f} " + " ".join(f"{(b - a).mean():+9.3f}" for a, b in cols.values()))
