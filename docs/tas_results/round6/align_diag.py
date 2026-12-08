"""Round 6 diagnostic (dev only): label quality from forced alignment of out-of-fold posteriors to the ordered
action transcript of a recording (order only, no times; background optional between actions, CTC-style),
versus free-running pseudo-labels. r5_rncausal 3-seed ensemble, 15 Hz."""
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import streams  # noqa: E402
from tas_causal import transcript_align  # noqa: E402

BG = 13
rn = "+".join(f"outputs/tas/r5_rncausal_s{s}" for s in range(3))
data, decim = streams(rn, rn)
rows = []
for r in sorted(data):
    gt30, prob = data[r]
    g = np.where(gt30 < 0, BG, gt30)[::decim][: len(prob)]
    seq = [int(c) for i, c in enumerate(g) if c != BG and (i == 0 or g[i - 1] != c)]
    for pw in (0.0, 1.0):
        lab = transcript_align(prob.astype(np.float64), seq, prior_power=pw)
        rows.append((r, pw, np.mean(prob.argmax(1) == g), np.mean(lab == g), len(seq)))
for pw in (0.0, 1.0):
    sel = [x for x in rows if x[1] == pw]
    print(f"prior power {pw}: free-running acc {np.mean([x[2] for x in sel]):.3f}, aligned acc {np.mean([x[3] for x in sel]):.3f} "
          f"(min {min(x[3] for x in sel):.3f}, max {max(x[3] for x in sel):.3f}), segments per recording {np.mean([x[4] for x in sel]):.0f}")
for x in rows:
    if x[1] == 0.0:
        print(f"  {x[0]} free {x[2]:.3f} aligned {x[3]:.3f} n_seg {x[4]}")
