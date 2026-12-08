"""Round 6 diagnostic: seen-worker vs unseen-worker on the same held-out recordings (first recording of each
multi-recording dev subject). Seen: fold "within" (the subject's other recordings are in training). Unseen: the
usual subject-wise folds. 3-seed ensemble, raw and CUSUM; per-recording paired deltas."""
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import DECODERS, KEYS, scored, streams, summary  # noqa: E402
from tas_decode import load  # noqa: E402
from tas_causal import stream_metrics  # noqa: E402


def within(prefix):
    runs = "+".join(f"outputs/tas/{prefix}_s{s}" for s in range(3))
    a = load(runs)
    return {r: v[:2] for r, v in a["within"].items()}, a["_decim"]


ctrl_sel = "+".join(f"outputs/tas/s2d_ctrl_hold_s{s}" for s in range(3))
ctrl_cal = "+".join(["outputs/tas/s2_smooth03", "outputs/tas/s2_smooth03_s1", "outputs/tas/s2_smooth03_s2"])
rn = "+".join(f"outputs/tas/r5_rncausal_s{s}" for s in range(3))
pairs = {"control": (streams(ctrl_sel, ctrl_cal), within("r6_within_ctrl")),
         "running norm": (streams(rn, rn), within("r6_within_rn"))}
print(f"{'':34s} " + " ".join(f"{k[:8]:>8s}" for k in KEYS))
for name, ((unseen, decim), (seen, _)) in pairs.items():
    recs = sorted(seen)
    unseen = {r: unseen[r] for r in recs}
    for dec in DECODERS:
        res = {}
        for tag, d in (("unseen worker", unseen), ("seen worker", seen)):
            g, p = scored(d, decim, dec)
            res[tag] = (g, p)
            print(f"{name + ' ' + tag + ' ' + dec:34s} " + " ".join(f"{summary(g, p)[0][k]:8.4f}" for k in KEYS))
        line = []
        for k in KEYS:
            d = [stream_metrics({r: res["seen worker"][0][r]}, {r: res["seen worker"][1][r]})[k]
                 - stream_metrics({r: res["unseen worker"][0][r]}, {r: res["unseen worker"][1][r]})[k] for r in recs]
            line.append(f"{k[:8]} {np.mean(d):+.3f} ({sum((x < 0) if 'false' in k else (x > 0) for x in d)}/{len(d)})")
        print(f"   seen - unseen per recording, {dec}: " + "; ".join(line))
print("recordings:", recs)
