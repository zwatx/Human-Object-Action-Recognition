"""Round 6 diagnostic (dev only): how much does a hidden tool-possession state explain?

1. Ground truth: is take X -> put down X consistent, and how do Assemble / background frames split by the
   possession state implied by the completed take / put-down segments?
2. Combined model (r5_combo, ensemble + CUSUM): error frames by confusion group.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import scored, streams  # noqa: E402

classes = json.loads(Path("docs/model_recovery/true_s3/source_artifacts/prepared/source_data/classes.json").read_text())
name = {c["id"]: c["label"] for c in classes if c["meta_num"] >= 0}
name[13] = "BG"
print({k: name[k] for k in sorted(name)})

runs = [f"outputs/tas/r5_combo_s{s}" for s in range(3)]
data, decim = streams("+".join(runs), "+".join(runs))
g, p = scored(data, decim, "cusum")
g = {r: np.where(v < 0, 13, v) for r, v in g.items()}
p = {r: np.where(v < 0, 13, v) for r, v in p.items()}


def segments(y):
    cut = np.flatnonzero(np.diff(y)) + 1
    s = np.r_[0, cut]
    e = np.r_[cut, len(y)]
    return [(int(y[a]), int(a), int(b)) for a, b in zip(s, e)]


take = {i: n[5:] for i, n in name.items() if n.lower().startswith("take ")}
put = {i: n[9:] for i, n in name.items() if n.lower().startswith("put down ")}
print("take", take, "put", put)
objs = sorted(set(take.values()) | set(put.values()))
trans = Counter()
state_frames = Counter()   # (class name, held tuple) -> frames
incons = Counter()
seqs = {}
for r in sorted(g):
    held = set()
    seq = []
    for c, a, b in segments(g[r]):
        key = tuple(sorted(held))
        if c in (13,) or name[c].startswith("Assemble"):
            state_frames[(name[c], key)] += b - a
        state_frames[("ALL", key)] += b - a
        if c != 13:
            seq.append(c)
        if c in take:
            incons[("take while already held " if take[c] in held else "take ok ") + take[c]] += 1
            held.add(take[c])
        if c in put:
            incons[("put down ok " if put[c] in held else "put down not held ") + put[c]] += 1
            held.discard(put[c])
    incons["recordings ending with something held"] += bool(held)
    seqs[r] = seq
    for x, y in zip(seq, seq[1:]):
        trans[(x, y)] += 1
print("consistency", dict(incons))
print("\nframes by possession state (GT):")
keys = sorted({k for _, k in state_frames})
for k in keys:
    a, b, t = state_frames[("Assemble system", k)], state_frames[("BG", k)], state_frames[("ALL", k)]
    print(f"  held={','.join(k) or '-':45s} total {t:7d}  assemble {a:7d}  bg {b:7d}  P(asm|asm or bg) {a / max(a + b, 1):.3f}")
A = sum(v for (n, _), v in state_frames.items() if n == "Assemble system")
B = sum(v for (n, _), v in state_frames.items() if n == "BG")
# best per-state rule accuracy on assemble-vs-bg frames vs the prior
best = sum(max(state_frames[("Assemble system", k)], state_frames[("BG", k)]) for k in keys)
print(f"assemble-vs-bg frames: prior acc {max(A, B) / (A + B):.3f}, possession-state rule acc {best / (A + B):.3f}")

print("\nnext-action entropy given previous action (GT, action segments):")
tot = Counter()
for (x, y), v in trans.items():
    tot[x] += v
H = 0
for x in sorted(tot):
    pr = np.array([v for (a, _), v in trans.items() if a == x]) / tot[x]
    h = -(pr * np.log2(pr)).sum()
    H += tot[x] * h
    top = sorted(((v, name[y]) for (a, y), v in trans.items() if a == x), reverse=True)[:3]
    print(f"  {name[x]:28s} n={tot[x]:4d} H={h:.2f} bits  top {top}")
print(f"  mean {H / sum(tot.values()):.2f} bits (uniform over 13: {np.log2(13):.2f})")

# 2. confusion groups for the combined model
yt = np.concatenate([g[r] for r in sorted(g)])
yp = np.concatenate([p[r] for r in sorted(g)])
err = yt != yp
print(f"\ncombined model: frames {len(yt)}, error rate {err.mean():.3f}")
grp = Counter()
for t, q in zip(yt[err], yp[err]):
    nt, nq = name[int(t)], name[int(q)]
    if {nt, nq} == {"Assemble system", "BG"}:
        k = "assemble <-> bg"
    elif "BG" in (nt, nq):
        k = "bg <-> other action"
    elif t in take and q in take:
        k = "take X <-> take Y"
    elif t in put and q in put:
        k = "put X <-> put Y"
    elif (t in take or t in put) and (q in take or q in put):
        k = "take <-> put"
    elif "Assemble system" in (nt, nq):
        k = "assemble <-> other action"
    else:
        k = "other action <-> other action"
    grp[k] += 1
for k, v in grp.most_common():
    print(f"  {k:32s} {v / err.sum():.3f} of error frames")
pair = Counter((name[int(t)], name[int(q)]) for t, q in zip(yt[err], yp[err]))
print("top confusions (gt -> pred):")
for (a, b), v in pair.most_common(14):
    print(f"  {a:26s} -> {b:26s} {v / err.sum():.3f}")
