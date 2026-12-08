"""Table II, first row: accuracy on action frames when every frame is labelled with the most frequent
object-level class of its true primitive (class frequencies from the training recordings of the fold)."""
import sys
from collections import Counter, defaultdict

import numpy as np
sys.path.insert(0, "scripts")
import tas_causal as tc
import tas_fine as tf

recs = tc.dev_recordings()
labels, names = tf.load_labels("data/InHARD", "data/tas_cache", recs)
hit = total = 0
lengths = [len(labels[r]) / 30 for r in recs]
for fold in ("f1", "f2", "f3", "f4", "calib"):
    train, test = tf.fold_split(fold, recs, True)
    count = defaultdict(Counter)
    for r in train:
        y = labels[r]
        for c, f in zip(y[:, 0], y[:, 1]):
            if f >= 0:
                count[int(c)][int(f)] += 1
    best = {c: k.most_common(1)[0][0] for c, k in count.items()}
    for r in test:
        y = labels[r]; act = y[:, 1] >= 0
        pred = np.array([best.get(int(c), -1) for c in y[act, 0]])
        hit += int((pred == y[act, 1]).sum()); total += int(act.sum())
print(f"most frequent class of the true primitive: action-frame accuracy {hit / total:.4f} ({total} frames)")
print(f"recording length (s): min {min(lengths):.0f} mean {np.mean(lengths):.0f} max {max(lengths):.0f}")
