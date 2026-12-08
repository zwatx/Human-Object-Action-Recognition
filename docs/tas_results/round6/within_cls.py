"""Round 6: per-class frame F1, seen vs unseen worker, on the 9 "within" recordings (running-norm recipe,
3-seed ensemble + CUSUM)."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import scored, streams  # noqa: E402
from tas_decode import load  # noqa: E402

classes = json.loads(Path("docs/model_recovery/true_s3/source_artifacts/prepared/source_data/classes.json").read_text())
name = {c["id"]: c["label"] for c in classes if c["meta_num"] >= 0}
name[13] = "BG"
rn = "+".join(f"outputs/tas/r5_rncausal_s{s}" for s in range(3))
unseen, decim = streams(rn, rn)
a = load("+".join(f"outputs/tas/r6_within_rn_s{s}" for s in range(3)))
seen = {r: v[:2] for r, v in a["within"].items()}
unseen = {r: unseen[r] for r in seen}
out = {}
for tag, d in (("unseen", unseen), ("seen", seen)):
    g, p = scored(d, decim, "cusum")
    yt = np.concatenate([np.where(g[r] < 0, 13, g[r]) for r in sorted(g)])
    yp = np.concatenate([np.where(p[r] < 0, 13, p[r]) for r in sorted(g)])
    out[tag] = f1_score(yt, yp, labels=np.arange(14), average=None, zero_division=0)
    n = np.bincount(yt, minlength=14)
print(f"{'class':24s} {'frames':>7s} {'unseen':>7s} {'seen':>7s} {'delta':>7s}")
for c in range(14):
    print(f"{name[c]:24s} {n[c]:7d} {out['unseen'][c]:7.3f} {out['seen'][c]:7.3f} {out['seen'][c] - out['unseen'][c]:+7.3f}")
