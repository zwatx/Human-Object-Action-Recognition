"""Writes the paper's result tables (LaTeX rows) from outputs/tas/r7/eval. usage: make_tex.py OUT_DIR"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EV, OUT = Path("outputs/tas/r7/eval"), Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
KEYS = [("fine", "frame_accuracy", 100), ("fine", "frame_macro_f1", 100), ("fine", "f1_10", 100), ("fine", "f1_50", 100),
        ("fine", "edit_score", 1), ("factor", "verb_accuracy", 100), ("factor", "object_accuracy", 100)]


def load(pattern):
    """The three seeds of a run, or the single file of a pattern without {s} (an ensemble)."""
    seeds = range(3) if "{s}" in pattern else range(1)
    return [json.loads(p.read_text()) for s in seeds if (p := EV / (pattern.format(s=s) + ".json")).exists()]


def cells(runs, bold=()):
    out = []
    for i, (g, k, f) in enumerate(KEYS):
        v = [r[g][k] * f for r in runs]
        c = f"{np.mean(v):.1f}"
        if i in bold:
            c = f"\\textbf{{{c}}}"
        out.append(c + (f"\\,{{\\scriptsize$\\pm${np.std(v):.1f}}}" if len(v) > 1 else ""))
    return out


def by_subject(runs, key):
    acc = defaultdict(list)
    for r in runs:
        per = defaultdict(list)
        for rec, m in r["fine"]["by_recording"].items():
            per[rec[:3]].append(m[key])
        for s, v in per.items():
            acc[s].append(np.mean(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def table(name, rows, note=None):
    lines, loaded = [], {}
    for label, delay, pattern in rows:
        if pattern is None:
            lines.append(label)
            continue
        runs = loaded[pattern] = load(pattern)
        if not runs:
            lines.append(f"{label} & {delay} & \\multicolumn{{7}}{{c}}{{(pending)}} \\\\")
            continue
        seeds = "" if len(runs) == 3 or "{s}" not in pattern else f"$^{{{len(runs)}}}$"
        lines.append(f"{label}{seeds} & {delay} & " + " & ".join(cells(runs)) + r" \\")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"--- {name}")
    print("\n".join(lines))
    return loaded


main = table("tab_main", [
    (r"\textsc{Flat} (baseline): causal MS-TCN~\cite{abufarha2019mstcn}, crops", "0", "flat_s{s}_argmax"),
    (r"\textsc{Multi}, crops", "0", "mh_s{s}_argmax"),
    (r"\textsc{Flat-W}: whole recordings", "0", "flatfull_s{s}_argmax"),
    (r"\textsc{Multi-W}: whole recordings", "0", "mhfull_s{s}_argmax"),
    (r"\quad + change detector~\cite{page1954cusum}", "0", "mhfull_s{s}_cusum"),
    (r"\quad + step-graph filter", "0", "mhfull_s{s}_graph0"),
    (r"\midrule", "", None),
    (r"\textsc{Multi-W} + filter, 8-frame lag", "0.53", "mhfull_s{s}_graph8"),
    (r"\textsc{Flat-WD}: targets delayed 8 frames", "0.53", "flatfulldelay8_s{s}_argmax"),
    (r"\textsc{Multi-WD}: targets delayed 8 frames", "0.53", "mhfulldelay8_s{s}_argmax"),
    (r"\quad + change detector", "0.53", "mhfulldelay8_s{s}_cusum"),
    (r"\midrule", "", None),
    (r"\textsc{Flat-WD} + filter, 8-frame lag", "1.07", "flatfulldelay8_s{s}_graph8"),
    (r"\textbf{\textsc{Multi-WD} + filter, 8-frame lag (ours)}", "1.07", "mhfulldelay8_s{s}_graph8"),
    (r"\quad filter without step order or operation input", "1.07", "mhfulldelay8_s{s}_graph8free"),
    (r"\quad ensemble of the three networks$^\ast$", "1.07", "mhfulldelay8_e3_graph8"),
    (r"\textsc{Multi-W}, 15-frame delay + filter, 15-frame lag", "2.0", "mhfulldelay15_s{s}_graph15"),
])
crop = table("tab_main_crop", [
    (r"Flat causal MS-TCN~\cite{abufarha2019mstcn}", "0", "flat_s{s}_argmax"),
    (r"\textsc{Multi}", "0", "mh_s{s}_argmax"),
    (r"\quad + change detector~\cite{page1954cusum}", "0", "mh_s{s}_cusum"),
    (r"\quad + step-graph filter", "0", "mh_s{s}_graph0"),
    (r"\textsc{Multi} + step graph, 0.5\,s lag", "0.5", "mh_s{s}_graph8"),
    (r"Flat, targets delayed 0.5\,s", "0.5", "flatdelay8_s{s}_argmax"),
    (r"\textsc{Multi-D}: targets delayed 0.5\,s", "0.5", "mhdelay8_s{s}_argmax"),
    (r"\quad + change detector", "0.5", "mhdelay8_s{s}_cusum"),
    (r"\textsc{Multi-D} + step graph, 0.5\,s lag", "1", "mhdelay8_s{s}_graph8"),
    (r"Targets delayed 1\,s + step graph, 1\,s lag", "2", "mhdelay15_s{s}_graph15"),
])
ENROL_KEYS = [0, 1, 3, 4, 6]


def enrol_table(name, rows):
    lines = []
    for label, pattern in rows:
        if pattern is None:
            lines.append(label)
            continue
        runs = load(pattern)
        if not runs:
            lines.append(f"{label} & \\multicolumn{{5}}{{c}}{{(pending)}} " + chr(92) * 2)
            continue
        c = [f"{np.mean([r[g][k] * f for r in runs]):.1f}" for g, k, f in KEYS]
        sd = max(np.std([r[g][k] * f for r in runs]) for g, k, f in KEYS)
        seeds = "" if len(runs) == 3 else "$^\\dagger$"
        lines.append(f"{label}{seeds} & " + " & ".join(c[i] for i in ENROL_KEYS) + " " + chr(92) * 2 + f"  % max sd {sd:.2f}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"--- {name}")
    print("\n".join(lines))


enrol_table("tab_enrol", [
    (r"\multicolumn{6}{@{}l}{\emph{No delay, frame-wise decisions (\textsc{Multi-W})}} " + chr(92) * 2, None),
    (r"Nothing (unseen worker)", "mhfull_s{s}_enrolrecs_argmax"),
    (r"Motion + step order", "mhfulltrans_s{s}_argmax"),
    (r"Motion + full annotation", "mhfullenrol_s{s}_argmax"),
    (r"\midrule", None),
    (r"\multicolumn{6}{@{}l}{\emph{One second late (\textsc{Multi-WD} + step-graph filter)}} " + chr(92) * 2, None),
    (r"Nothing (unseen worker)", "mhfulldelay8_s{s}_enrolrecs_graph8"),
    (r"Motion + full annotation", "mhfullenroldelay8_s{s}_graph8"),
])
enrol_table("tab_enrol_crop", [
    (r"Nothing (unseen worker)", "mh_s{s}_enrolrecs_argmax"),
    (r"Motion only", "mhself_s{s}_argmax"),
    (r"Motion + step order", "mhtrans_s{s}_argmax"),
    (r"Motion + full annotation", "mhenrol_s{s}_argmax"),
    (r"Nothing, one second late", "mhdelay8_s{s}_enrolrecs_graph8"),
    (r"Motion + full annotation, one second late", "mhenroldelay8_s{s}_graph8"),
])
# paired per-worker differences quoted in the text
_all = json.loads((EV / "mhfull_s0_argmax.json").read_text())["fine"]["by_recording"]
ENROLLED = {s for s in {r[:3] for r in _all} if sum(r[:3] == s for r in _all) > 1}  # workers with an enrolment session


def paired(a, b, what):
    x, y = load(a), load(b)
    if not x or not y:
        return
    for key, f in (("frame_accuracy", 100), ("frame_macro_f1", 100), ("f1_50", 100), ("edit_score", 1)):
        xa, ya = by_subject(x, key), by_subject(y, key)
        subj = sorted(set(xa) & set(ya))
        d = [(xa[s] - ya[s]) * f for s in subj]
        extra = ""
        if "enrol" in what:  # the worker without a session only gains a training recording of another worker
            e = [v for s, v in zip(subj, d) if s in ENROLLED]
            o = [v for s, v in zip(subj, d) if s not in ENROLLED]
            extra = f" | enrolled workers {np.mean(e):+5.1f}, better on {sum(v > 0 for v in e)}/{len(e)}; worker without a session {np.mean(o):+5.1f}"
        print(f"{what:44s} {key:16s} {np.mean(d):+5.1f}  better on {sum(v > 0 for v in d)}/{len(d)} workers{extra}")

print("--- paired")
PAIRS = [("mh_s{s}_argmax", "flat_s{s}_argmax", "multi - flat"),
         ("mh_s{s}_graph8", "mh_s{s}_argmax", "graph(0.5 s) - argmax"),
         ("mh_s{s}_graph15", "mh_s{s}_argmax", "graph(1 s) - argmax"),
         ("mhdelay8_s{s}_argmax", "mh_s{s}_argmax", "delayed targets(0.5 s) - argmax"),
         ("mhdelay15_s{s}_argmax", "mh_s{s}_argmax", "delayed targets(1 s) - argmax"),
         ("mhdelay8_s{s}_graph8", "flat_s{s}_argmax", "ours(1 s) - flat"),
         ("mhdelay8_s{s}_graph8", "mh_s{s}_graph15", "ours(1 s) - graph(1 s)"),
         ("mhdelay8_s{s}_graph8", "mhdelay8_s{s}_cusum", "ours(1 s) - delayed+cusum(0.5 s)"),
         ("mhdelay15_s{s}_graph15", "flat_s{s}_argmax", "2 s system - flat"),
         ("mhenrol_s{s}_argmax", "mh_s{s}_enrolrecs_argmax", "annotated enrol - none"),
         ("mhself_s{s}_argmax", "mh_s0_enrolrecs_argmax", "label-free enrol - none (seed 0)"),
         ("mhtrans_s{s}_argmax", "mh_s{s}_enrolrecs_argmax", "transcript enrol - none"),
         ("mhtrans_s{s}_argmax", "mhenrol_s{s}_argmax", "transcript enrol - annotated"),
         ("mhenroldelay8_s{s}_graph8", "mhdelay8_s{s}_enrolrecs_graph8", "annotated enrol - none, 1 s system"),
         ("mhenroldelay8_s{s}_graph8", "flat_s{s}_argmax", "annotated enrol 1 s system - flat (different recordings!)"),
         ("flatdelay8_s{s}_argmax", "mhdelay8_s{s}_argmax", "flat delayed - multi delayed"),
         ("mhdelay8_s{s}_argmax", "flat_s{s}_argmax", "multi delayed(0.5 s) - flat"),
         ("mhenroldelay15_s{s}_graph15", "mhdelay15_s0_enrolrecs_graph15", "annotated enrol - none, 2 s system (seed 0)"),
         ("mhabs_s{s}_argmax", "mh_s0_argmax", "hip position - none (seed 0)")]
PAIRS += [("mhb13_s{s}_argmax", "mh_s{s}_argmax", "control: 13 crops per step - 8 crops per step"),
          ("mhfull_s{s}_argmax", "mhb13_s{s}_argmax", "W: whole recordings - 13 crops per step (same frames)"),
          ("mhfull_s{s}_argmax", "mh_s{s}_argmax", "W: whole recordings - crops (multi)"),
          ("flatfull_s{s}_argmax", "flat_s{s}_argmax", "W: whole recordings - crops (flat)"),
          ("mhfull_s{s}_argmax", "flatfull_s{s}_argmax", "W: multi - flat"),
          ("mhfull_s{s}_graph8", "mhfull_s{s}_argmax", "W: graph(0.5 s) - argmax"),
          ("mhfulldelay8_s{s}_argmax", "mhfull_s{s}_argmax", "W: delayed targets(0.5 s) - argmax"),
          ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_cusum", "W: ours - delayed + cusum"),
          ("mhfulldelay8_s{s}_graph8", "flat_s{s}_argmax", "W: ours(1 s) - flat crops baseline"),
          ("mhfulldelay8_s{s}_graph8", "mhdelay8_s{s}_graph8", "W: ours(1 s) - crop-trained system(1 s)"),
          ("mhfulldelay8_s{s}_argmax", "flatfulldelay8_s{s}_argmax", "W: multi delayed - flat delayed"),
          ("mhfulldelay8_s{s}_graph8", "flatfulldelay8_s{s}_graph8", "W: ours - flat delayed + graph"),
          ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_graph8noop", "W: ours - ours without operation stream"),
          ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_graph8noorder", "W: ours - same filter without step order"),
          ("mhfulldelay8_s{s}_graph8", "mhfulldelay8_s{s}_graph8free", "W: ours - filter without step order or operation"),
          ("mhfulldelay8_s{s}_graph8free", "mhfulldelay8_s{s}_cusum", "W: order-free filter (0.5 s lag) - change detector"),
          ("mhfulldelay15_s{s}_graph15", "mhfulldelay8_s{s}_graph8", "W: 2 s system - ours (1 s)"),
          ("mhfullenrol_s{s}_argmax", "mhfull_s{s}_enrolrecs_argmax", "W: annotated enrol - none"),
          ("mhfulltrans_s{s}_argmax", "mhfull_s{s}_enrolrecs_argmax", "W: transcript enrol - none"),
          ("mhfullenroldelay8_s{s}_graph8", "mhfulldelay8_s{s}_enrolrecs_graph8", "W: annotated enrol - none, 1 s system")]
for a_, b_, what in PAIRS:
    paired(a_, b_, what)
# ladder
print("--- ladder (action-frame accuracy, verb, object)")
for n in ("mh_s{s}_argmax", "mh_s{s}_oracleprim", "mhdelay8_s{s}_graph8", "mhenroldelay8_s{s}_graph8", "mhfull_s{s}_argmax", "mhfull_s{s}_oracleprim",
          "mhfulldelay8_s{s}_graph8", "mhfullenroldelay8_s{s}_graph8"):
    r = load(n)
    if r:
        print(n, "acc", np.mean([x["fine"]["frame_accuracy"] for x in r]).round(4), "act-acc", np.mean([x["fine"]["action_frame_accuracy"] for x in r]).round(4),
              "verb", np.mean([x["factor"]["verb_accuracy"] for x in r]).round(4), "obj", np.mean([x["factor"]["object_accuracy"] for x in r]).round(4),
              "by verb", {v: round(float(np.mean([x["factor"]["class_accuracy_by_verb"][v] for x in r])), 3) for v in r[0]["factor"]["class_accuracy_by_verb"]})

print("--- extra heads (mh argmax, seeds)")
r = load("mh_s{s}_argmax")
print("op acc", np.mean([x["op"]["frame_accuracy"] for x in r]).round(4), "coarse acc", np.mean([x["coarse"]["frame_accuracy"] for x in r]).round(4),
      "coarse mF1", np.mean([x["coarse"]["frame_macro_f1"] for x in r]).round(4))
for nm in ("mhfull_s{s}_argmax", "mhfulldelay8_s{s}_graph8"):
    r = load(nm)
    if r:
        print(nm, "op acc", np.mean([x["op"]["frame_accuracy"] for x in r]).round(4), "coarse acc", np.mean([x["coarse"]["frame_accuracy"] for x in r]).round(4),
              "coarse mF1", np.mean([x["coarse"]["frame_macro_f1"] for x in r]).round(4), "coarse F1@50", np.mean([x["coarse"]["f1_50"] for x in r]).round(4))
r = load("mhdelay8_s{s}_graph8")
print("ours op acc", np.mean([x["op"]["frame_accuracy"] for x in r]).round(4), "coarse acc", np.mean([x["coarse"]["frame_accuracy"] for x in r]).round(4),
      "coarse mF1", np.mean([x["coarse"]["frame_macro_f1"] for x in r]).round(4), "coarse F1@50", np.mean([x["coarse"]["f1_50"] for x in r]).round(4), "bgFP", np.mean([x["fine"]["background_false_positive_rate"] for x in r]).round(3))
print("--- curves (seed 0): acc, F1@50, edit, verb, obj | obj given primitive")
for v in ("mhL3", "mhL5", "mhL7", "mhL9", "mh", "mhdelay4", "mhdelay8", "mhdelay15", "mhdelay30", "mhdelay60", "mhabs", "mhtally", "mhfullL3", "mhfullL5", "mhfullL7", "mhfullL9", "mhfull", "mhfulldelay4", "mhfulldelay8", "mhfulldelay15", "mhfulldelay30", "mhfulldelay60"):
    p = EV / f"{v}_s0_argmax.json"
    if p.exists():
        x = json.loads(p.read_text()); o = EV / f"{v}_s0_oracleprim.json"
        og = json.loads(o.read_text()) if o.exists() else None
        print(f"{v:10s} {100*x['fine']['frame_accuracy']:.1f} {100*x['fine']['f1_50']:.1f} {x['fine']['edit_score']:.1f} {100*x['factor']['verb_accuracy']:.1f} {100*x['factor']['object_accuracy']:.1f}"
              + (f" | {100*og['factor']['object_accuracy']:.1f} act-acc {100*og['fine']['action_frame_accuracy']:.1f}" if og else ""))
