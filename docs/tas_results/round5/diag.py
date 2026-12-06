"""Round 5 free diagnostics on the 12-subject out-of-fold predictions (frozen 3-seed ensemble + CUSUM).

1. Elapsed time: does error fall over a recording (in-context adaptation already happening)?
2. Background false positives by the length of the ground-truth background gap they fall in, and whether
   the gap is flanked by the same action on both sides (annotation-convention gaps).
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from hsmm_loso import load_all  # noqa: E402
from tas_decode import decode  # noqa: E402
from tas_causal import stream_metrics  # noqa: E402

data, decim = load_all()
pred = {r: decode(p, np.zeros(len(p)), len(g), "cusum", (0.5, 0.5, 0.0), decim) for r, (g, p) in data.items()}
gts = {r: np.where(g < 0, -1, g) for r, (g, _) in data.items()}
out = {}

# 1. elapsed time (30 Hz frames), minute bins
bins = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]
out["elapsed"] = {}
for a, b in bins:
    g = {r: gts[r][a * 1800: b * 1800] for r in gts if len(gts[r]) > a * 1800}
    p = {r: pred[r][a * 1800: b * 1800] for r in g}
    m = stream_metrics(g, p)
    n = sum(len(v) for v in g.values())
    out["elapsed"][f"{a}-{b} min"] = {"frames": n, "acc": m["frame_accuracy"], "macro_f1": m["frame_macro_f1"],
                                      "target_f1": m["target_macro_f1"], "bg_fp": m["background_false_positive_rate"]}
    print(f"{a}-{b} min frames={n:6d} acc={m['frame_accuracy']:.3f} mF1={m['frame_macro_f1']:.3f} "
          f"target={m['target_macro_f1']:.3f} bgFP={m['background_false_positive_rate']:.3f}")
# per-recording first-half vs second-half accuracy
d = []
for r in gts:
    h = len(gts[r]) // 2
    d.append((pred[r][h:] == gts[r][h:]).mean() - (pred[r][:h] == gts[r][:h]).mean())
out["second_minus_first_half_acc"] = {"mean": float(np.mean(d)), "positive": int(sum(x > 0 for x in d)), "n": len(d)}
print("2nd-1st half acc: mean %+.3f, %d/%d recordings positive" % (np.mean(d), sum(x > 0 for x in d), len(d)))

# 2. BG false positives by gap length / flanking
cats = {}
for r in gts:
    g, p = gts[r], pred[r]
    lab = g.copy()
    cut = np.flatnonzero(np.diff(lab)) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(lab)]
    segs = list(zip(starts, ends, lab[starts]))
    for i, (s, e, c) in enumerate(segs):
        if c != -1:
            continue
        n = e - s
        L = "<1s" if n < 30 else "1-3s" if n < 90 else ">3s"
        left = segs[i - 1][2] if i > 0 else None
        right = segs[i + 1][2] if i + 1 < len(segs) else None
        same = left is not None and left == right
        k = f"{L} {'same-flank' if same else 'other'}"
        fp = int((p[s:e] >= 0).sum())
        c0 = cats.setdefault(k, [0, 0, 0])
        c0[0] += n; c0[1] += fp; c0[2] += 1
tot_bg = sum(v[0] for v in cats.values()); tot_fp = sum(v[1] for v in cats.values())
out["bg_gaps"] = {}
for k in sorted(cats):
    n, fp, cnt = cats[k]
    out["bg_gaps"][k] = {"gaps": cnt, "bg_frames_share": n / tot_bg, "fp_share": fp / tot_fp, "fp_rate": fp / n}
    print(f"{k:18s} gaps={cnt:4d} bg-frames {n / tot_bg:5.1%} of BG, FP share {fp / tot_fp:5.1%}, FP rate {fp / n:.3f}")
json.dump(out, open("outputs/tas/r5/diag.json", "w"), indent=1)
