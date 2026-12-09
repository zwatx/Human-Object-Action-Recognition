"""Figure: sparse causal visual glimpses (Active-Pulse) and camera-off robustness.

Left:  Frame accuracy and macro-F1 (3-seed mean, 1.07 s filtered) vs. 2 Hz camera-on rate (%)
       for uncertainty-triggered (PI controller), uniform polling, and within-recording shuffled RGB.
Right: Camera-on vs. camera-off accuracy and macro-F1 (3-seed mean, raw 5-fold avg) showing
       catastrophic collapse in naive always-on fusion vs. graceful exact fallback with modality dropout.

Usage: python3 fig_active.py OUT.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TAS = Path("outputs/tas")
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 7,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.labelcolor": INK,
})


def load_ev(prefix, shuf=False):
    suf = "eval_active_shuffle.json" if shuf else "eval_active.json"
    return [json.loads((TAS / f"{prefix}_s{s}" / suf).read_text())["rows"] for s in range(3)]


def series(ev_list, policy, budgets, key="frame_accuracy"):
    xs, ys = [], []
    for b in budgets:
        pol = "pi_entropy" if b in (0.0, 1.0) else policy
        vals = []
        acts = []
        for rows in ev_list:
            hit = [r for r in rows if r["policy"] == pol and abs(r["target_budget"] - b) < 1e-6]
            if hit:
                vals.append(hit[0]["filtered"][key] * 100.0)
                acts.append(hit[0]["actual_budget"] * 100.0)
        if vals:
            xs.append(float(np.mean(acts)))
            ys.append(float(np.mean(vals)))
    return xs, ys


pulse_ev = load_ev("r8_act_pulse", False)
pulse_sh = load_ev("r8_act_pulse", True)

# Camera-on vs camera-off (3-seed mean, 5-fold mean, raw)
def on_off(prefix):
    on_a, off_a, on_m, off_m = [], [], [], []
    for s in range(3):
        folds = json.loads((TAS / f"{prefix}_s{s}/results.json").read_text())["folds"]
        on_a.append(np.mean([v["cam_on"]["fine"]["frame_accuracy"] * 100 for v in folds.values()]))
        off_a.append(np.mean([v["cam_off"]["fine"]["frame_accuracy"] * 100 for v in folds.values()]))
        on_m.append(np.mean([v["cam_on"]["fine"]["frame_macro_f1"] * 100 for v in folds.values()]))
        off_m.append(np.mean([v["cam_off"]["fine"]["frame_macro_f1"] * 100 for v in folds.values()]))
    return float(np.mean(on_a)), float(np.mean(off_a)), float(np.mean(on_m)), float(np.mean(off_m))


al_on_a, al_off_a, al_on_m, al_off_m = on_off("r8_act_always")
pu_on_a, pu_off_a, pu_on_m, pu_off_m = on_off("r8_act_pulse")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.48, 1.95), gridspec_kw={"width_ratios": [1.35, 1.0]})

# Panel A: Active-Pulse budget curve (frame accuracy)
bs_all = [0.0, 0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 1.0]
bs_sh = [0.0, 0.10, 0.20, 0.50, 1.0]

x_pi, y_pi = series(pulse_ev, "pi_act_entropy", bs_all, "frame_accuracy")
x_un, y_un = series(pulse_ev, "uniform", bs_all, "frame_accuracy")
x_sh, y_sh = series(pulse_sh, "pi_entropy", bs_sh, "frame_accuracy")

ax1.plot(x_pi, y_pi, color=BLUE, linewidth=1.5, marker="o", markersize=3.2,
         markeredgecolor="white", markeredgewidth=0.5, label="uncertainty (PI)", zorder=4)
ax1.plot(x_un, y_un, color=AQUA, linewidth=1.15, linestyle="--", marker="s", markersize=2.6,
         markeredgecolor="white", markeredgewidth=0.4, label="uniform", zorder=3)
ax1.plot(x_sh, y_sh, color=ORANGE, linewidth=1.25, linestyle=":", marker="^", markersize=2.8,
         markeredgecolor="white", markeredgewidth=0.4, label="shuffled RGB", zorder=3)
ax1.axhline(61.0, color=MUTED, linewidth=0.7, linestyle="-.", zorder=1)
ax1.text(98, 60.82, "skeleton only", ha="right", va="top", fontsize=5.6, color=MUTED)

ax1.set_xlabel("2 Hz camera-on rate (%)", labelpad=1.5)
ax1.set_ylabel("frame accuracy (%)", labelpad=1.5)
ax1.set_xlim(-4, 106)
ax1.set_ylim(59.1, 63.0)
ax1.set_xticks([0, 20, 50, 100])
ax1.grid(axis="y", color="#e6e6e6", linewidth=0.5)
ax1.set_axisbelow(True)
ax1.legend(frameon=False, fontsize=5.7, loc="lower left", handlelength=1.8, borderpad=0.2, labelspacing=0.25)

# Panel B: Camera-off robustness (Always-On vs Modality-Dropout Pulse)
x_pos = np.array([0, 1])
ax2.plot(x_pos, [pu_on_a, pu_off_a], color=BLUE, linewidth=1.6, marker="o", markersize=3.6,
         markeredgecolor="white", markeredgewidth=0.5)
ax2.plot(x_pos, [al_on_a, al_off_a], color=ORANGE, linewidth=1.6, linestyle="--", marker="s", markersize=3.3,
         markeredgecolor="white", markeredgewidth=0.5)
ax2.plot(x_pos, [pu_on_m, pu_off_m], color=AQUA, linewidth=1.1, marker="o", markersize=2.6,
         markeredgecolor="white", markeredgewidth=0.4)
ax2.plot(x_pos, [al_on_m, al_off_m], color=ORANGE, linewidth=1.0, linestyle=":", marker="s", markersize=2.4,
         markeredgecolor="white", markeredgewidth=0.4, alpha=0.8)

ax2.annotate(f"dropout\nacc {pu_off_a:.1f}", (1, pu_off_a), xytext=(3, 4), textcoords="offset points",
             fontsize=5.6, color=BLUE, va="bottom")
ax2.annotate(f"mF1 {pu_off_m:.1f}", (1, pu_off_m), xytext=(3, -2), textcoords="offset points",
             fontsize=5.5, color=AQUA, va="top")
ax2.annotate(f"always-on\nacc {al_off_a:.1f}", (1, al_off_a), xytext=(3, 0), textcoords="offset points",
             fontsize=5.6, color=ORANGE, va="center")
ax2.annotate(f"mF1 {al_off_m:.1f}", (1, al_off_m), xytext=(3, 0), textcoords="offset points",
             fontsize=5.5, color=ORANGE, va="center")

ax2.set_xticks([0, 1])
ax2.set_xticklabels(["cam ON", "cam OFF"])
ax2.set_xlim(-0.18, 1.88)
ax2.set_ylim(30, 68)
ax2.set_ylabel("5-fold raw score (%)", labelpad=1.5)
ax2.grid(axis="y", color="#e6e6e6", linewidth=0.5)
ax2.set_axisbelow(True)

for ax in (ax1, ax2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

fig.subplots_adjust(left=0.115, right=0.98, top=0.96, bottom=0.19, wspace=0.40)
out_p = Path(sys.argv[1])
out_p.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_p, dpi=250)
print("saved", out_p)
