"""Figure: annotated and predicted object-level timelines of one stretch, with the event log as text.

usage: fig_timeline.py REC T0 T1 OUT name=pred.npz [name=pred.npz ...]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, "scripts")
import tas_fine as tf

rec, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rows = [a.split("=") for a in sys.argv[5:]]
labels, names = tf.load_labels("data/InHARD", "data/tas_cache", [rec])
truth = labels[rec][:, 1]
tracks = [("annotated", truth)] + [(n, np.load(p)[f"fine_{rec}"]) for n, p in rows]
VERB = {"pick": "#257de0", "place": "#f47230", "screw": "#00b894", "take": "#f2a600", "put down": "#ee7fac",
        "turn": "#6a4ce2", "consult": "#008a17"}
SHORT = {"screwdriver": "driver", "measuring rod": "rod", "sheets": "sheet", "component": "part", "subsystem": "subsys."}
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.1, 0.62 + 0.36 * len(tracks)))
for i, (name, y) in enumerate(tracks):
    base = len(tracks) - 1 - i
    for k, a, b in tf.runs_of(y):
        s, e = max(a / 30, t0), min((b + 1) / 30, t1)
        if k < 0 or e <= s:
            continue
        verb, obj = tf.parse(names[k])[:2]
        code = obj.split()[-1]
        obj = code if any(ch.isdigit() for ch in code) or code.isupper() else SHORT.get(obj.lower(), obj.lower())
        wrong = i > 0 and (truth[a:b + 1] != k).mean() > 0.5
        ax.add_patch(plt.Rectangle((s, base + 0.12), e - s, 0.76, facecolor=VERB[verb], edgecolor="white", linewidth=0.6,
                                   alpha=0.35 if wrong else 1.0, hatch="////" if wrong else None))
        if e - s > len(obj) * (t1 - t0) / 150:
            ax.text((s + e) / 2, base + 0.5, obj, ha="center", va="center", fontsize=5.4, color="#191919", clip_on=True)
ax.set_xlim(t0, t1); ax.set_ylim(0, len(tracks))
ax.set_yticks([len(tracks) - 0.5 - i for i in range(len(tracks))]); ax.set_yticklabels([n for n, _ in tracks])
ax.set_xlabel("time (s)", labelpad=1)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c) for c in VERB.values()] + [plt.Rectangle((0, 0), 1, 1, facecolor="0.6", alpha=0.35, hatch="////")]
ax.legend(handles, list(VERB) + ["more than half wrong"], ncol=8, loc="lower center", bbox_to_anchor=(0.46, 1.0), frameon=False,
          handlelength=1.0, columnspacing=1.0, fontsize=6.2)
fig.subplots_adjust(left=0.14, right=0.985, top=0.87, bottom=0.2)
fig.savefig(out, dpi=200)
print("saved", out)
