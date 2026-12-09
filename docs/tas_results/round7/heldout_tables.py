"""Prints the one-shot results on the final workers (heldout_protocol.md) from outputs/tas/r7/eval_heldout,
next to the cross-validated values of the same rows from outputs/tas/r7/eval."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HELD, CV = Path("outputs/tas/r7/eval_heldout"), Path("outputs/tas/r7/eval")
KEYS = [("fine", "frame_accuracy", 100), ("fine", "frame_macro_f1", 100), ("fine", "f1_10", 100), ("fine", "f1_50", 100),
        ("fine", "edit_score", 1), ("factor", "verb_accuracy", 100), ("factor", "object_accuracy", 100)]
ENROLLED = ("P02", "P05", "P07")


def load(root, pattern):
    seeds = range(3) if "{s}" in pattern else range(1)
    return [json.loads(p.read_text()) for s in seeds if (p := root / (pattern.format(s=s) + ".json")).exists()]


def cells(runs, keys=KEYS):
    if len(runs) == 1:
        return [f"{runs[0][g][k] * f:.1f}" for g, k, f in keys]
    return [f"{np.mean([r[g][k] * f for r in runs]):.1f} ± {np.std([r[g][k] * f for r in runs]):.1f}" for g, k, f in keys]


def by_subject(runs, key):
    acc = defaultdict(list)
    for r in runs:
        per = defaultdict(list)
        for rec, m in r["fine"]["by_recording"].items():
            per[rec[:3]].append(m[key])
        for s, v in per.items():
            acc[s].append(np.mean(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


ROWS = [("Flat, crops (baseline)", 0, "flat_s{s}_argmax"), ("Multi-W", 0, "mhfull_s{s}_argmax"),
        ("Multi-WD", 0.53, "mhfulldelay8_s{s}_argmax"),
        ("Multi-WD + step-graph filter, 8-frame lag (final system)", 1.07, "mhfulldelay8_s{s}_graph8"),
        ("same, filter without step order or operation input", 1.07, "mhfulldelay8_s{s}_graph8free"),
        ("ensemble of the three final networks (one decode)", 1.07, "mhfulldelay8_e3_graph8")]
print("| Model | delay (s) | workers | frame acc | macro-F1 | F1@10 | F1@50 | edit | verb acc | object acc |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for label, delay, pattern in ROWS:
    for root, who in ((HELD, "final (4)"), (CV, "development, cross-validated (10)")):
        runs = load(root, pattern)
        print(f"| {label} | {delay} | {who} | " + (" | ".join(cells(runs)) if runs else "missing") + " |")

print("\n--- exact-class accuracy on action frames with the true primitive given (Multi-W, no delay)")
for root, who in ((HELD, "final"), (CV, "development")):
    r = load(root, "mhfull_s{s}_oracleprim")
    if r:
        print(f"{who}: {100 * np.mean([x['fine']['action_frame_accuracy'] for x in r]):.1f} "
              f"(frame accuracy {100 * np.mean([x['fine']['frame_accuracy'] for x in r]):.1f}; {len(r)} seeds)")

print("\n--- enrolment, final system, the six recordings the enrolment runs score")
EK = [KEYS[i] for i in (0, 1, 3, 4, 6)]
print("| What is used of the worker's session | frame acc | macro-F1 | F1@50 | edit | object acc |")
print("| --- | --- | --- | --- | --- | --- |")
for label, pattern in (("nothing", "mhfulldelay8_s{s}_enrolrecs_graph8"), ("motion + full annotation", "mhfullenroldelay8_s{s}_graph8")):
    runs = load(HELD, pattern)
    print(f"| {label} | " + (" | ".join(cells(runs, EK)) if runs else "missing") + " |")

print("\n--- paired per-worker differences on the final workers (mean over seeds, then over workers)")
for a, b, what in (("mhfulldelay8_s{s}_graph8", "flat_s{s}_argmax", "final system (1.07 s) - flat baseline (0 s)"),
                   ("mhfull_s{s}_argmax", "flat_s{s}_argmax", "Multi-W - flat baseline"),
                   ("mhfulldelay8_s{s}_argmax", "mhfull_s{s}_argmax", "Multi-WD - Multi-W"),
                   ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_argmax", "final system - Multi-WD"),
                   ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_graph8free", "final system - filter without order or operation"),
                   ("mhfullenroldelay8_s{s}_graph8", "mhfulldelay8_s{s}_enrolrecs_graph8", "annotated enrolment - none (final system)")):
    x, y = load(HELD, a), load(HELD, b)
    if not x or not y:
        print(what, "missing")
        continue
    for key, f in (("frame_accuracy", 100), ("frame_macro_f1", 100), ("f1_50", 100), ("edit_score", 1)):
        xa, ya = by_subject(x, key), by_subject(y, key)
        subj = sorted(set(xa) & set(ya))
        d = {s: (xa[s] - ya[s]) * f for s in subj}
        extra = ""
        if "enrolment" in what:
            e = [d[s] for s in subj if s in ENROLLED]
            o = [d[s] for s in subj if s not in ENROLLED]
            extra = f" | enrolled {np.mean(e):+5.1f}, better on {sum(v > 0 for v in e)}/{len(e)}; worker without a session {np.mean(o):+5.1f}"
        per = " ".join(f"{s} {v:+.1f}" for s, v in d.items())
        print(f"{what:50s} {key:16s} {np.mean(list(d.values())):+5.1f}  better on {sum(v > 0 for v in d.values())}/{len(d)} workers ({per}){extra}")
