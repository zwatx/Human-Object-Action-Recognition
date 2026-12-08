"""Table of decode results (outputs/tas/r7/eval/<name>.json) with a per-worker paired comparison.

usage: summarise.py [--base NAME] NAME [NAME ...]
Pooled scores are over all scored recordings; the paired columns average each worker's recordings first and
give the mean difference to the base and the number of workers that improve."""
import json
import sys
from collections import defaultdict
from pathlib import Path

args = sys.argv[1:]
base = None
if args[0] == "--base":
    base, args = args[1], args[2:]
EV = Path("outputs/tas/r7/eval")
load = lambda n: json.loads((EV / f"{n}.json").read_text())

def by_subject(r, key):
    acc = defaultdict(list)
    for rec, m in r["fine"]["by_recording"].items():
        acc[rec[:3]].append(m[key])
    return {s: sum(v) / len(v) for s, v in acc.items()}

b = load(base) if base else None
print(f"{'name':28s} {'acc':>6s} {'mF1':>6s} {'F1@10':>6s} {'F1@50':>6s} {'edit':>5s} {'verb':>6s} {'obj':>6s} {'bgFP':>5s}" +
      ("   paired d(acc) d(mF1) d(F1@50) d(edit)  [workers better]" if b else ""))
for n in args:
    r = load(n)
    f, fa = r["fine"], r["factor"]
    row = (f"{n:28s} {f['frame_accuracy']:6.3f} {f['frame_macro_f1']:6.3f} {f['f1_10']:6.3f} {f['f1_50']:6.3f} "
           f"{f['edit_score']:5.1f} {fa['verb_accuracy']:6.3f} {fa['object_accuracy']:6.3f} {f['background_false_positive_rate']:5.3f}")
    if b:
        parts = []
        for key in ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score"):
            x, y = by_subject(r, key), by_subject(b, key)
            common = sorted(set(x) & set(y))
            d = [x[s] - y[s] for s in common]
            parts.append(f"{sum(d) / len(d):+.3f} ({sum(v > 0 for v in d)}/{len(d)})")
        row += "   " + "  ".join(parts)
    print(row)
