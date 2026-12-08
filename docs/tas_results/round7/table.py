"""Seed-averaged table of decode results (outputs/tas/r7/eval/<variant>_s<seed>_<decoder>.json).

usage: table.py [--base PATTERN] [--latex] PATTERN [PATTERN ...]     PATTERN contains {s}, e.g. mh_s{s}_argmax
Scores are the mean (and standard deviation) over the seeds that exist. Paired columns: each worker's
recordings are averaged, then seeds; they give the mean difference to the base and how many workers improve."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EV = Path("outputs/tas/r7/eval")
args = sys.argv[1:]
base, latex = None, False
while args and args[0].startswith("--"):
    if args[0] == "--base":
        base, args = args[1], args[2:]
    elif args[0] == "--latex":
        latex, args = True, args[1:]
KEYS = [("fine", "frame_accuracy", 100), ("fine", "frame_macro_f1", 100), ("fine", "f1_10", 100), ("fine", "f1_50", 100),
        ("fine", "edit_score", 1), ("factor", "verb_accuracy", 100), ("factor", "object_accuracy", 100)]


def load(pattern):
    return [json.loads(p.read_text()) for s in range(3) if (p := EV / (pattern.format(s=s) + ".json")).exists()]


def by_subject(runs, key):
    acc = defaultdict(list)
    for r in runs:
        per = defaultdict(list)
        for rec, m in r["fine"]["by_recording"].items():
            per[rec[:3]].append(m[key])
        for s, v in per.items():
            acc[s].append(np.mean(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


b = load(base) if base else None
print(f"{'name':30s} n  " + "  ".join(f"{k[1][:9]:>11s}" for k in KEYS) + ("   paired: acc  F1@50  edit" if b else ""))
for pattern in args:
    runs = load(pattern)
    if not runs:
        print(f"{pattern:30s} (missing)")
        continue
    vals = [[r[g][k] * f for r in runs] for g, k, f in KEYS]
    if latex:
        print(pattern + " & " + " & ".join(f"{np.mean(v):.1f}" + (f"\\,$\\pm$\\,{np.std(v):.1f}" if len(v) > 1 else "") for v in vals) + r" \\")
        continue
    row = f"{pattern:30s} {len(runs)}  " + "  ".join(f"{np.mean(v):5.1f} ±{np.std(v):4.1f}" for v in vals)
    if b:
        parts = []
        for key, f in (("frame_accuracy", 100), ("f1_50", 100), ("edit_score", 1)):
            x, y = by_subject(runs, key), by_subject(b, key)
            d = [(x[s] - y[s]) * f for s in sorted(set(x) & set(y))]
            parts.append(f"{np.mean(d):+5.1f} ({sum(v > 0 for v in d)}/{len(d)})")
        row += "   " + "  ".join(parts)
    print(row)
