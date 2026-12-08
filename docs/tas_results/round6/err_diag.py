"""Round 6 diagnostic (dev only): where the combined model's errors sit relative to GT boundaries, and
segment-level outcomes per class (ensemble + CUSUM, r5_combo). 30 Hz frames."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import scored, streams  # noqa: E402

classes = json.loads(Path("docs/model_recovery/true_s3/source_artifacts/prepared/source_data/classes.json").read_text())
name = {c["id"]: c["label"] for c in classes if c["meta_num"] >= 0}
name[13] = "BG"
runs = [f"outputs/tas/{sys.argv[1] if len(sys.argv) > 1 else 'r5_combo'}_s{s}" for s in range(3)]
data, decim = streams("+".join(runs), "+".join(runs))
g, p = scored(data, decim, "cusum")
g = {r: np.where(v < 0, 13, v) for r, v in g.items()}
p = {r: np.where(v < 0, 13, v) for r, v in p.items()}
FPS = 30


def segments(y):
    cut = np.flatnonzero(np.diff(y)) + 1
    return [(int(y[a]), int(a), int(b)) for a, b in zip(np.r_[0, cut], np.r_[cut, len(y)])]


# 1. error frames by distance to the nearest GT boundary
dist_err, n_err, n_all = [], 0, 0
near_all = Counter()
for r in g:
    y, q = g[r], p[r]
    cut = np.flatnonzero(np.diff(y)) + 1
    idx = np.arange(len(y))
    d = np.abs(idx[:, None] - cut[None, :]).min(1) if len(cut) else np.full(len(y), 10**6)
    e = y != q
    dist_err.append(d[e])
    n_err += e.sum()
    n_all += len(y)
    for w in (0.25, 0.5, 1.0, 2.0):
        near_all[w] += (d <= w * FPS).sum()
dist_err = np.concatenate(dist_err)
print(f"error rate {n_err / n_all:.3f}")
for w in (0.25, 0.5, 1.0, 2.0):
    print(f"  within {w:4.2f} s of a GT boundary: {np.mean(dist_err <= w * FPS):.3f} of error frames "
          f"({near_all[w] / n_all:.3f} of all frames; error rate there {np.sum(dist_err <= w * FPS) / near_all[w]:.3f}, "
          f"elsewhere {np.sum(dist_err > w * FPS) / (n_all - near_all[w]):.3f})")

# 2. GT segment outcomes per class: fraction of the segment's frames predicted right
out = defaultdict(Counter)
on_err, off_err = defaultdict(list), defaultdict(list)
dur = defaultdict(list)
for r in g:
    y, q = g[r], p[r]
    ps = segments(q)
    for c, a, b in segments(y):
        cov = np.mean(q[a:b] == c)
        k = "hit (>=50% frames)" if cov >= 0.5 else "partial (<50%)" if cov > 0 else "missed"
        out[c][k] += 1
        out[c]["n"] += 1
        dur[c].append((b - a) / FPS)
        if cov > 0 and c != 13:
            # predicted segment of the same class with the largest overlap
            best = max((s for s in ps if s[0] == c), key=lambda s: min(s[2], b) - max(s[1], a))
            on_err[c].append((best[1] - a) / FPS)
            off_err[c].append((best[2] - b) / FPS)
# predicted segments: spurious = no frame of the same GT class
sp = defaultdict(Counter)
for r in g:
    y, q = g[r], p[r]
    for c, a, b in segments(q):
        if c == 13:
            continue
        sp[c]["n"] += 1
        if not np.any(y[a:b] == c):
            what = Counter(y[a:b]).most_common(1)[0][0]
            sp[c]["spurious in BG" if what == 13 else "spurious on other action"] += 1
            sp[c]["spurious frames"] += b - a
print(f"\n{'class':24s} {'n':>4s} {'med s':>6s} {'hit':>5s} {'part':>5s} {'miss':>5s} | {'onset med/IQR':>16s} {'offset med/IQR':>16s} | {'pred':>4s} {'spBG':>5s} {'spOth':>5s}")
for c in sorted(out):
    o = out[c]
    def q3(v):
        return f"{np.median(v):+.2f}/{np.subtract(*np.percentile(v, [75, 25])):.2f}" if v else "-"
    s = sp[c]
    print(f"{name[c]:24s} {o['n']:4d} {np.median(dur[c]):6.2f} {o['hit (>=50% frames)'] / o['n']:5.2f} {o['partial (<50%)'] / o['n']:5.2f} "
          f"{o['missed'] / o['n']:5.2f} | {q3(on_err[c]):>16s} {q3(off_err[c]):>16s} | {s['n']:4d} "
          f"{s['spurious in BG'] / max(s['n'], 1):5.2f} {s['spurious on other action'] / max(s['n'], 1):5.2f}")

# 3. BG structure: gaps between actions, by neighbours
gap = defaultdict(list)
gap_err = defaultdict(lambda: [0, 0])
for r in g:
    y, q = g[r], p[r]
    segs = segments(y)
    for i, (c, a, b) in enumerate(segs):
        if c != 13 or i == 0 or i == len(segs) - 1:
            continue
        k = "asm|BG|asm" if segs[i - 1][0] == 10 and segs[i + 1][0] == 10 else "asm|BG|x or x|BG|asm" if 10 in (segs[i - 1][0], segs[i + 1][0]) else "x|BG|y"
        gap[k].append((b - a) / FPS)
        gap_err[k][0] += np.sum(q[a:b] != 13)
        gap_err[k][1] += b - a
print("\nBG gaps by neighbours:")
for k, v in gap.items():
    v = np.array(v)
    print(f"  {k:22s} n={len(v):4d} median {np.median(v):5.2f} s, frames {int(v.sum() * FPS):6d}, share <1 s {np.mean(v < 1):.2f}, "
          f"predicted as action {gap_err[k][0] / gap_err[k][1]:.3f}")
# per-subject BG share among assemble+BG frames (annotation style)
print("\nper-subject share of BG among (assemble + BG) frames, and asm segment median duration:")
for s in sorted({r[:3] for r in g}):
    y = np.concatenate([g[r] for r in g if r[:3] == s])
    d = [(b - a) / FPS for r in g if r[:3] == s for c, a, b in segments(g[r]) if c == 10]
    print(f"  {s} bg/(asm+bg) {np.sum(y == 13) / np.sum((y == 13) | (y == 10)):.3f}  bg share of all {np.mean(y == 13):.3f}  asm median {np.median(d):.1f} s  n_asm {len(d)}")
