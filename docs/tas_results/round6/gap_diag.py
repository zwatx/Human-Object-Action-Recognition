"""Round 6 diagnostic (dev only): generalisation gap. The hand12 all12 models were trained on every dev
recording; compare their in-sample predictions with the out-of-fold r5_hand predictions on the same recordings
(same recipe). Raw argmax and CUSUM on the 3-seed mean."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
import tas_hand_check as m  # noqa: E402
from screen_cmp import KEYS, streams, summary  # noqa: E402
from tas_causal import palm_frames  # noqa: E402
from tas_decode import decode  # noqa: E402

runs = [f"outputs/tas/r5_hand_s{s}" for s in range(3)]
oof, decim = streams("+".join(runs), "+".join(runs))
recs = sorted(oof)
ck = [torch.load(m.model_path(s), weights_only=False) for s in m.SEEDS]
ins = {}
for r in recs:
    c = np.load(f"data/tas_cache/{r}.npz")
    hand = None
    if Path(f"data/tas_cache_bvh/{r}.npz").exists():
        b = np.load(f"data/tas_cache_bvh/{r}.npz")
        hand = palm_frames(b["pos"][: len(c["pos"])], b["names"])
    ins[r] = np.mean([m.predict(k, m.features(k, c["pos"], c["names"], hand)) for k in ck], 0)
gt = {r: oof[r][0] for r in recs}
print(f"{'':28s} " + " ".join(f"{k[:7]:>7s}" for k in KEYS))
for name, P in (("out-of-fold (r5_hand)", {r: oof[r][1] for r in recs}), ("in-sample (hand12 all12)", ins)):
    for dname, d in (("raw", ("argmax", ())), ("cusum", ("cusum", (0.5, 0.5, 0.0)))):
        pred = {r: decode(P[r], np.zeros(len(P[r])), len(gt[r]), *d, decim) for r in recs}
        pooled, _ = summary(gt, pred)
        print(f"{name + ' ' + dname:28s} " + " ".join(f"{pooled[k]:7.4f}" for k in KEYS))
