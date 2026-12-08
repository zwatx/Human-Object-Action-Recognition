"""Prints the Round 7 tables of docs/tas_results/README.md as Markdown, from outputs/tas/r7/eval."""
import json
from pathlib import Path

import numpy as np

EV = Path("outputs/tas/r7/eval")
KEYS = [("fine", "frame_accuracy", 100), ("fine", "frame_macro_f1", 100), ("fine", "f1_10", 100), ("fine", "f1_50", 100),
        ("fine", "edit_score", 1), ("factor", "verb_accuracy", 100), ("factor", "object_accuracy", 100)]


def load(pattern):
    seeds = range(3) if "{s}" in pattern else range(1)
    return [json.loads(p.read_text()) for s in seeds if (p := EV / (pattern.format(s=s) + ".json")).exists()]


def row(label, delay, pattern, keys=KEYS):
    runs = load(pattern)
    if not runs:
        return f"| {label} | {delay} | pending |"
    if "{s}" not in pattern:  # an ensemble: one decode
        return f"| {label} | {delay} | " + " | ".join(f"{runs[0][g][k] * f:.1f}" for g, k, f in keys) + " |"
    cells = [f"{np.mean([r[g][k] * f for r in runs]):.1f} ± {np.std([r[g][k] * f for r in runs]):.1f}" for g, k, f in keys]
    return f"| {label} | {delay} | " + " | ".join(cells) + f" |{'' if len(runs) == 3 else f' ({len(runs)} seed)'}"


print("| Model | delay (s) | frame acc | macro-F1 | F1@10 | F1@50 | edit | verb acc | object acc |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for label, delay, pattern in [
    ("Flat, crops (baseline)", 0, "flat_s{s}_argmax"), ("Multi, crops", 0, "mh_s{s}_argmax"),
    ("Multi, 13 crops per step (same frames per step as -W)", 0, "mhb13_s{s}_argmax"),
    ("Flat-W", 0, "flatfull_s{s}_argmax"), ("Multi-W", 0, "mhfull_s{s}_argmax"),
    ("Multi-W + change detector", 0, "mhfull_s{s}_cusum"), ("Multi-W + step-graph filter", 0, "mhfull_s{s}_graph0"),
    ("Multi-W + step-graph filter, 8-frame lag", 0.53, "mhfull_s{s}_graph8"), ("Flat-W + step-graph filter, 8-frame lag", 0.53, "flatfull_s{s}_graph8"), ("Flat-WD", 0.53, "flatfulldelay8_s{s}_argmax"),
    ("Multi-WD", 0.53, "mhfulldelay8_s{s}_argmax"), ("Multi-WD + change detector", 0.53, "mhfulldelay8_s{s}_cusum"),
    ("**Multi-WD + step-graph filter, 8-frame lag (final system)**", 1.07, "mhfulldelay8_s{s}_graph8"),
    ("same, filter without the operation stream", 1.07, "mhfulldelay8_s{s}_graph8noop"),
    ("same, filter without the step order", 1.07, "mhfulldelay8_s{s}_graph8noorder"),
    ("same, filter without either", 1.07, "mhfulldelay8_s{s}_graph8free"),
    ("Flat-WD + step-graph filter, 8-frame lag", 1.07, "flatfulldelay8_s{s}_graph8"),
    ("ensemble of the three final networks (one decode)", 1.07, "mhfulldelay8_e3_graph8"),
    ("Multi-W, targets delayed 15 frames + filter, 15-frame lag", 2, "mhfulldelay15_s{s}_graph15")]:
    print(row(label, delay, pattern))

print("\n--- which (action-frame accuracy with the true primitive given, 3 seeds)")
for label, pattern in [("procedure only, step graph", "diagW_graph_labelsonly"), ("procedure only, execution memory", "diagW_memory_labelsonly"),
                       ("pose, 2.9 s of history (Multi-W, 3 layers)", "mhfullL3_s{s}_oracleprim"), ("pose, 12.5 s of history (Multi-W, 5 layers)", "mhfullL5_s{s}_oracleprim"),
                       ("pose, whole history (Multi-W)", "mhfull_s{s}_oracleprim"),
                       ("pose, whole history + step graph", "diagW_graph_pose_s{s}"), ("pose, whole history + execution memory", "diagW_memory_pose_s{s}")]:
    r = load(pattern) if "{s}" in pattern else ([json.loads(p.read_text())] if (p := EV / (pattern + ".json")).exists() else [])
    print(f"| {label} | " + (f"{np.mean([x['fine']['action_frame_accuracy'] for x in r]):.3f} |" if r else "pending |") + ("" if len(r) == 3 or "{s}" not in pattern else f" ({len(r)} seed)"))

print("\n--- history")
print("| history (s) | frame acc | verb acc | object acc | object acc, primitive given |")
print("| --- | --- | --- | --- | --- |")
for t, v in (("2.9 (3 layers)", "mhfullL3"), ("12.5 (5)", "mhfullL5"), ("51 (7)", "mhfullL7"), ("204 (9)", "mhfullL9"), ("819 (11)", "mhfull")):
    a, o = load(v + "_s{s}_argmax"), load(v + "_s{s}_oracleprim")
    if a:
        m = lambda r, g, k: f"{100 * np.mean([x[g][k] for x in r]):.1f}"
        print(f"| {t} | {m(a, 'fine', 'frame_accuracy')} | {m(a, 'factor', 'verb_accuracy')} | {m(a, 'factor', 'object_accuracy')} | "
              f"{m(o, 'factor', 'object_accuracy') if o else 'pending'} |" + ("" if len(a) == 3 and len(o) == 3 else f" ({len(a)}/{len(o)} seeds)"))
print("\n--- delay")
print("| targets delayed by (s) | frame acc | macro-F1 | F1@50 | edit |")
print("| --- | --- | --- | --- | --- |")
for t, v in (("0", "mhfull"), ("0.27", "mhfulldelay4"), ("0.53", "mhfulldelay8"), ("1", "mhfulldelay15"), ("2", "mhfulldelay30"), ("4", "mhfulldelay60")):
    a = load(v + "_s{s}_argmax")
    if a:
        print(f"| {t} | " + " | ".join(f"{np.mean([x['fine'][k] for x in a]) * f:.1f}" for k, f in (("frame_accuracy", 100), ("frame_macro_f1", 100), ("f1_50", 100), ("edit_score", 1)))
              + " |" + ("" if len(a) == 3 else f" ({len(a)} seed)"))
print("\n--- enrolment")
print("| What is used of the worker's session | delay (s) | frame acc | macro-F1 | F1@50 | edit | object acc |")
print("| --- | --- | --- | --- | --- | --- | --- |")
EK = [KEYS[i] for i in (0, 1, 3, 4, 6)]
for label, delay, pattern in [("nothing (Multi-W)", 0, "mhfull_s{s}_enrolrecs_argmax"), ("motion + step order", 0, "mhfulltrans_s{s}_argmax"),
                              ("motion + full annotation", 0, "mhfullenrol_s{s}_argmax"),
                              ("nothing (final system)", 1.07, "mhfulldelay8_s{s}_enrolrecs_graph8"),
                              ("motion + full annotation (final system)", 1.07, "mhfullenroldelay8_s{s}_graph8"),
                              ("nothing (ensemble, one decode)", 1.07, "mhfulldelay8_e3_enrolrecs_graph8"),
                              ("motion + full annotation (ensemble, one decode)", 1.07, "mhfullenroldelay8_e3_graph8")]:
    print(row(label, delay, pattern, EK))
print("\n--- misc")
for n in ("mhtally_s{s}_argmax", "mhabs_s{s}_argmax", "mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_graph8noop", "mhfulldelay8_s{s}_graph8noorder",
          "mhfulldelay8_s{s}_graph8free", "flatfull_s{s}_graph8", "mhfull_s{s}_graph0", "mhfull_s{s}_cusum"):
    r = load(n)
    if r:
        print(n, len(r), "seeds", " ".join(f"{k} {np.mean([x['fine'][k] for x in r]) * (1 if k == 'edit_score' else 100):.1f}" for k in ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score")))
