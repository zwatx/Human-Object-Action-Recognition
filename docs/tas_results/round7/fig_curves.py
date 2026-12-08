"""Figure: what history and decision delay buy. Left: scores against the length of the network's history
(receptive field of the three stages together). Right: scores against the decision delay of a network trained with delayed targets.

usage: fig_curves.py OUT [PREFIX]   (reads outputs/tas/r7/eval/<PREFIX>*_s<seed>_*.json; mean over the seeds present)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV = Path("outputs/tas/r7/eval")
PRE = sys.argv[2] if len(sys.argv) > 2 else "mhfull"


def load(variant, kind):
    """Mean of the metrics the figure uses over the seeds that are present, or None."""
    runs = [json.loads(p.read_text()) for s in range(3) if (p := EV / f"{variant}_s{s}_{kind}.json").exists()]
    if not runs:
        return None
    mean = lambda g, k: sum(r[g][k] for r in runs) / len(runs)
    print(variant, kind, len(runs), "seeds")
    return {"verb": 100 * mean("factor", "verb_accuracy"), "obj": 100 * mean("factor", "object_accuracy"),
            "acc": 100 * mean("fine", "frame_accuracy"), "edit": mean("fine", "edit_score"), "f50": 100 * mean("fine", "f1_50")}


BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.9))


def draw(ax, ticks, series, xlabel):
    """Points at equal spacing (the x values are a doubling series); every line is labelled at its right end."""
    for label, colour, ys, dy in series:
        pts = [(i, y) for i, y in enumerate(ys) if y is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, linewidth=1.4, marker="o", markersize=3.4,
                markeredgecolor="white", markeredgewidth=0.6, clip_on=False)
        ax.annotate(label, pts[-1], xytext=(4, dy), textcoords="offset points", ha="left", va="center", fontsize=6.2, color=INK)
    ax.set_xticks(range(len(ticks))); ax.set_xticklabels(ticks)
    ax.set_xlim(-0.25, len(ticks) - 0.75)
    ax.set_xlabel(xlabel, labelpad=1.5)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# history: receptive field of 3 stages x L layers at 15 Hz
# three chained causal stages of L layers see 3 * 2 * (2^L - 1) + 1 frames
runs = [("3", PRE + "L3"), ("12", PRE + "L5"), ("51", PRE + "L7"), ("204", PRE + "L9"), ("819", PRE)]
runs = [(t, v) for t, v in runs if load(v, "argmax")]
arg = [load(v, "argmax") for _, v in runs]
ora = [load(v, "oracleprim") for _, v in runs]
draw(a, [t for t, _ in runs], [
    ("object,\nprimitive\ngiven", AQUA, [r and r["obj"] for r in ora], 0),
    ("verb", BLUE, [r["verb"] for r in arg], 0),
    ("object", ORANGE, [r["obj"] for r in arg], 0),
], "history seen by the network (s)")
a.set_ylabel("accuracy on action frames (%)", labelpad=1.5)
dl = [("0", PRE)] + [(t, f"{PRE}delay{d}") for t, d in ((".27", 4), (".53", 8), ("1", 15), ("2", 30), ("4", 60))]
dl = [(t, v) for t, v in dl if load(v, "argmax")]
res = [load(v, "argmax") for _, v in dl]
draw(b, [t for t, _ in dl], [
    ("frame\naccuracy", BLUE, [r["acc"] for r in res], 0),
    ("edit", AQUA, [r["edit"] for r in res], 0),
    ("F1@50", ORANGE, [r["f50"] for r in res], 0),
], "decision delay (s)")
b.set_ylabel("score", labelpad=1.5)
for ax in (a, b):
    ax.margins(y=0.1)
fig.subplots_adjust(left=0.11, right=0.865, top=0.97, bottom=0.19, wspace=0.78)
fig.savefig(sys.argv[1], dpi=250)
print("saved", sys.argv[1])
