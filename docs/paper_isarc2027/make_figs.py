"""Data figures 5 and 6 of the ISARC 2027 paper.

Every value is copied from a verified source:
  late-fusion controls  -> main.tex Table 3 (target macro-F1, backbone seed 0)
  glimpse results       -> docs/tas_results/round8/README.md sections 3 and 4 (3 seeds, 10-worker CV)
Style follows the co-author's figures: teal skeleton, burnt-orange appearance, grey controls.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "fig"
SKEL, APP, CTRL, INK, MUTED = "#185878", "#a85028", "#8a949a", "#1f2f3a", "#5b6770"
COL_W = 3.3  # inches, ISARC single column

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color="#e3e7ea", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Fig B: correspondence controls for both online designs, as change from skeleton only.
def controls():
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.2), gridspec_kw={"hspace": 1.0})
    panels = [
        ("(a) Late within-verb fusion, 0.5 s updates: change in target macro-F1",
         [("Aligned hand crops", 0.0067, APP, "s"), ("Within-recording shuffle", 0.0112, CTRL, "o"),
          ("Wrong-object substitution", 0.0090, CTRL, "o"), ("Camera missing", 0.0, SKEL, "o")],
         (-0.004, 0.016), "Controls beat aligned: gain rejected"),
        ("(b) Glimpses in causal temporal model, 15 Hz: change in accuracy (points)",
         [("Aligned glimpses, 2 Hz", 1.6, APP, "s"), ("Shuffled at test time", -1.5, CTRL, "o"),
          ("Trained on shuffled RGB", -0.2, CTRL, "o"), ("Camera off", 0.2, SKEL, "o")],
         (-2.2, 2.4), "Aligned beats controls: gain kept"),
    ]
    for ax, (title, rows, xlim, verdict) in zip(axes, panels):
        clean(ax)
        ax.axvline(0, color=SKEL, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for i, (label, d, c, mk) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.plot([0, d], [y, y], color=c, lw=1.0, zorder=2)
            ax.plot(d, y, mk, color=c, ms=4.6, zorder=3)
            pad = (xlim[1] - xlim[0]) * 0.035
            txt = ("0 (exact)" if d == 0 else (f"{d:+.4f}" if "(a)" in title else f"{d:+.1f}")).replace("-", "\u2212")
            ax.text(d + (pad if d >= 0 else -pad), y, txt,
                    va="center", ha="left" if d >= 0 else "right", fontsize=6.5, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(rows) - 0.05)
        ax.text(0.04 * (xlim[1] - xlim[0]), len(rows) - 0.42, "skeleton only", fontsize=6.2, color=SKEL, va="center")
        ax.set_title(title, fontsize=7, color=INK, loc="left", x=-0.62, fontweight="bold")
        ax.text(1.0, -0.42, verdict, transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                color=MUTED, style="italic")
    axes[0].set_xticks([0, 0.005, 0.010, 0.015], ["0", "0.005", "0.010", "0.015"])
    save(fig, "correspondence_controls")


# Fig 6, single column: camera on vs. cut out (Round 8 five-fold raw means, 3 seeds).
def outage():
    fig, b = plt.subplots(figsize=(COL_W, 1.35))
    clean(b, "y")
    groups = ["Always-on fusion", "Pulse injection\n(modality dropout)"]
    on, off = [62.99, 63.77], [49.45, 62.57]
    w = 0.34
    b.bar([i - w / 2 - 0.02 for i in (0, 1)], on, w, color=APP, label="camera on")
    b.bar([i + w / 2 + 0.02 for i in (0, 1)], off, w, color="white", edgecolor=APP, hatch="////", lw=0.8,
          label="camera cut out")
    for i in (0, 1):
        b.text(i + w / 2 + 0.02, off[i] + 1.5, f"{off[i] - on[i]:+.1f}".replace("-", "−"), ha="center",
               fontsize=6.8, color=INK, fontweight="bold")
    b.set_xticks([0, 1], groups)
    b.tick_params(axis="x", length=0)
    b.set_ylim(0, 80)  # bars start at zero so the drops are not exaggerated
    b.set_ylabel("Frame accuracy (%)", fontsize=7)
    b.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, bbox_to_anchor=(-0.02, 1.12),
             handlelength=1.2, columnspacing=0.8)
    save(fig, "camera_outage")


if __name__ == "__main__":
    controls()
    outage()
