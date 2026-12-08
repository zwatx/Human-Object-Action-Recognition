"""Dataset facts quoted in the paper: class groups, classes per primitive, step-order variability, session lengths."""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
sys.path.insert(0, "scripts")
import tas_causal as tc
import tas_fine as tf

recs = tc.dev_recordings()
PRIMITIVES = {c["id"]: c["label"] for c in json.loads(tc.CLASSES_JSON.read_text())}
labels, names = tf.load_labels("data/InHARD", "data/tas_cache", recs)
print(f"{len(recs)} recordings, {len({r[:3] for r in recs})} workers, {sum(len(labels[r]) for r in recs) / 30 / 3600:.2f} h, {len(names)} object-level classes")
verbs = Counter(tf.parse(n)[0] for n in names)
named_pick = sum(tf.parse(n)[0] == "pick" and tf.parse(n)[1] != "component" for n in names)
print("classes by verb:", dict(verbs), "| picks of a named part:", named_pick)
per_prim = defaultdict(set)
segs, durs, bg = 0, [], 0
for r in recs:
    y = labels[r]
    bg += int((y[:, 1] < 0).sum())
    for k, a, b in tf.runs_of(y[:, 1]):
        if k >= 0:
            segs += 1; durs.append((b - a + 1) / 30); per_prim[int(y[a, 0])].add(int(k))
total = sum(len(labels[r]) for r in recs)
print(f"{segs} segments ({segs / len(recs):.0f} per recording), median {np.median(durs):.1f} s, background {100 * bg / total:.0f}% of frames")
votes = defaultdict(Counter)  # frames of every object-level class under each primitive
for r in recs:
    y = labels[r]
    for c, f in zip(y[:, 0], y[:, 1]):
        if f >= 0 and c >= 0:
            votes[int(f)][int(c)] += 1
major = Counter(v.most_common(1)[0][0] for v in votes.values())
pname = lambda c: PRIMITIVES[c] if PRIMITIVES else str(c)
print("object-level classes per primitive (each class under its most frequent primitive):", {pname(c): n for c, n in sorted(major.items())})
print("object-level classes per primitive (every co-occurring pair):", {pname(c): len(v) for c, v in sorted(per_prim.items())})


def steps(r):
    y = labels[r]
    key = np.where(y[:, 1] < 0, -1, y[:, 2] * len(names) + y[:, 1])
    return [int(k) for k, _, _ in tf.runs_of(key) if k >= 0]


def ops(r):
    return [int(k) for k, _, _ in tf.runs_of(labels[r][:, 2])]


def edit(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(len(a), len(b))


same, diff = [], []
for a, b in combinations(recs, 2):
    (same if a[:3] == b[:3] else diff).append(edit(steps(a), steps(b)))
print(f"normalised edit distance between step sequences: different workers {np.mean(diff):.2f}, same worker {np.mean(same):.2f}")
print("recordings whose operation sequence is not OP010..OP070 once:", [(r, ops(r)) for r in recs if ops(r) != sorted(set(ops(r)))])
by = defaultdict(list)
for r in recs:
    by[r[:3]].append(r)
enrolled = [sorted(v)[-1] for v in by.values() if len(v) > 1]
L = sorted(len(labels[r]) / 30 / 60 for r in enrolled)
print(f"enrolment sessions: {len(L)}, minutes min {L[0]:.1f} median {np.median(L):.1f} max {L[-1]:.1f}; workers with one recording: {[s for s, v in by.items() if len(v) == 1]}")
