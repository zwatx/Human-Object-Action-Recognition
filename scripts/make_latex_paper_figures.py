#!/usr/bin/env python3
"""Generate publication figures for the venue-neutral LaTeX manuscript."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "paper" / "latex" / "fig"
FUSION_REPORT = ROOT / "docs" / "paper" / "appearance_skeleton_screen_report.json"

INK = "#17212B"
MUTED = "#66717D"
BLUE = "#176B87"
TEAL = "#2A9D8F"
AMBER = "#C47A16"
RED = "#B64242"
LIGHT = "#E8EDF1"


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    path = OUT / name
    fig.savefig(path, format="pdf", facecolor="white")
    plt.close(fig)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"failed to generate {path}")


def hrc_objective() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 1.88))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0.0, 3.75)
    ax.axis("off")

    stages = [
        (0.30, 1.12, 2.85, 1.38, "Sensor inputs", "RGB + skeleton\npresent and past"),
        (3.95, 0.91, 4.05, 1.80, "Structured recognition", "agent  |  action  |  object\naction progress"),
        (8.80, 1.12, 2.70, 1.38, "Task prediction", "intention + next step\nuncertainty retained"),
        (12.25, 1.12, 2.85, 1.38, "Robot response", "assist  |  wait  |  avoid\nhuman oversight"),
    ]
    edges = [BLUE, TEAL, AMBER, INK]
    fills = ["#F2F7F9", "#F1F8F6", "#FCF7ED", "#F7F8F9"]
    for (x, y, width, height, title, subtitle), edge, fill in zip(stages, edges, fills):
        add_box(ax, (x, y), (width, height), title, subtitle, edge=edge, fill=fill)

    for start, end in [
        ((3.15, 1.81), (3.91, 1.81)),
        ((8.00, 1.81), (8.76, 1.81)),
        ((11.50, 1.81), (12.21, 1.81)),
    ]:
        connect(ax, start, end, color=MUTED)

    ax.add_patch(
        FancyBboxPatch(
            (2.30, 0.08),
            7.40,
            0.50,
            boxstyle="round,pad=0.01,rounding_size=0.05",
            facecolor="white",
            edgecolor=RED,
            linewidth=0.9,
            linestyle="--",
        )
    )
    ax.text(
        6.00,
        0.33,
        "Focus of this study: online action--object recognition",
        ha="center",
        va="center",
        color=RED,
        fontsize=5.4,
        weight="bold",
    )
    connect(ax, (6.00, 0.58), (6.00, 0.87), color=RED)
    ax.text(
        0.30,
        3.32,
        "Recognition is the semantic bridge between sensing and a safe collaborative response",
        ha="left",
        color=INK,
        fontsize=8.3,
        weight="bold",
    )
    save(fig, "hrc_objective.pdf")


def protocol_comparison() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 2.45), sharex=False)
    fig.subplots_adjust(hspace=0.75)

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 1.1)
    ax.hlines(0, 0.5, 9.5, color=INK, linewidth=1)
    ax.add_patch(Rectangle((1.0, -0.16), 7.8, 0.32, facecolor="#DDEBF0", edgecolor=BLUE, linewidth=0.8))
    ax.text(4.9, 0.37, "Complete action segment is known before classification", ha="center", color=BLUE, weight="bold")
    ax.text(1.0, -0.42, "start", ha="center", color=MUTED)
    ax.text(8.8, -0.42, "end", ha="center", color=MUTED)
    ax.scatter([9.25], [0], s=32, color=BLUE, zorder=3)
    ax.text(9.25, 0.38, "one clip label", ha="center", color=INK)
    ax.set_title("Historical trimmed-clip evidence", loc="left", weight="bold", color=INK, pad=2)
    ax.axis("off")

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.55, 1.15)
    ax.hlines(0, 0.5, 9.5, color=INK, linewidth=1)
    updates = [1.2, 2.5, 3.8, 5.1, 6.4, 7.7, 9.0]
    ax.scatter(updates, [0] * len(updates), s=24, color=TEAL, zorder=3)
    for x in updates[1:]:
        ax.add_patch(FancyArrowPatch((x - 1.0, 0.58), (x - 0.05, 0.1), arrowstyle="-|>", mutation_scale=7, color=MUTED, linewidth=0.7))
    ax.text(5.1, 0.82, "each update uses only present and trailing evidence", ha="center", color=TEAL, weight="bold")
    ax.text(1.2, -0.43, "recording start", ha="center", color=MUTED)
    ax.text(9.0, -0.43, "later update", ha="center", color=MUTED)
    ax.set_title("Online evaluation evidence", loc="left", weight="bold", color=INK, pad=2)
    ax.axis("off")

    fig.text(0.99, 0.01, "Different sampling units and partitions; scores are not numerically comparable.", ha="right", color=RED, fontsize=7.5)
    save(fig, "protocol_comparison.pdf")


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    size: tuple[float, float],
    title: str,
    subtitle: str,
    *,
    edge: str,
    fill: str = "white",
) -> None:
    x, y = xy
    width, height = size
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.015,rounding_size=0.06",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.0,
        )
    )
    ax.text(
        x + width / 2,
        y + height * 0.67,
        title,
        ha="center",
        va="center",
        weight="bold",
        color=INK,
        fontsize=7.1,
    )
    ax.text(
        x + width / 2,
        y + height * 0.27,
        subtitle,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=6.0,
        linespacing=1.14,
    )


def connect(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = MUTED, style: str = "-") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=color, linewidth=1.0, linestyle=style))


def route(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str,
    style: str = "-",
) -> None:
    path = MplPath(points, [MplPath.MOVETO, *([MplPath.LINETO] * (len(points) - 1))])
    ax.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle="-|>",
            mutation_scale=8,
            color=color,
            linewidth=1.0,
            linestyle=style,
            capstyle="butt",
            joinstyle="miter",
        )
    )


def model_schematic() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 2.34))
    ax.set_xlim(0, 13.9)
    ax.set_ylim(0.35, 4.95)
    ax.axis("off")

    add_box(
        ax,
        (0.55, 2.55),
        (2.40, 1.10),
        "Skeleton stream",
        "fixed 14-class\nprobabilities",
        edge=BLUE,
        fill="#F2F7F9",
    )
    add_box(
        ax,
        (0.55, 0.72),
        (2.40, 1.10),
        "Trailing RGB",
        "two hand-localized\nframes",
        edge=TEAL,
        fill="#F1F8F6",
    )
    add_box(
        ax,
        (3.70, 0.72),
        (2.70, 1.10),
        "DINOv2 descriptor",
        "two CLS tokens\nfixed projection",
        edge=TEAL,
        fill="#F1F8F6",
    )
    add_box(
        ax,
        (7.25, 1.47),
        (2.75, 1.82),
        "Constrained fusion",
        "verb mass fixed\nobject odds only\nfreshness, boundary,\nuncertainty",
        edge=AMBER,
        fill="#FCF7ED",
    )
    add_box(
        ax,
        (10.95, 1.47),
        (2.40, 1.82),
        "Online decoder",
        "one action label\nper stream update",
        edge=INK,
        fill="#F7F8F9",
    )

    route(ax, [(2.95, 3.10), (6.75, 3.10), (6.75, 2.78), (7.21, 2.78)], color=BLUE)
    connect(ax, (2.95, 1.27), (3.66, 1.27), color=TEAL)
    route(ax, [(6.40, 1.27), (6.75, 1.27), (6.75, 1.98), (7.21, 1.98)], color=TEAL)
    connect(ax, (10.00, 2.38), (10.91, 2.38), color=INK)
    route(
        ax,
        [(2.95, 3.48), (3.36, 3.48), (3.36, 4.20), (12.15, 4.20), (12.15, 3.33)],
        color=BLUE,
        style="--",
    )

    ax.text(
        7.75,
        4.67,
        "Appearance unavailable",
        ha="center",
        color=BLUE,
        weight="bold",
        fontsize=7.0,
    )
    ax.text(
        7.75,
        4.45,
        "copy the complete skeleton output",
        ha="center",
        color=MUTED,
        fontsize=6.2,
    )

    save(fig, "model_schematic.pdf")


def control_results() -> None:
    report = json.loads(FUSION_REPORT.read_text())
    seeds = report["seeds"]
    keys = [
        "skeleton_only",
        "appearance_only",
        "fused",
        "within_recording_appearance_shuffle",
        "wrong_object",
        "forced_missing",
    ]
    labels = ["Skeleton", "Appearance only", "Aligned", "Shuffled", "Wrong object", "Forced missing"]
    values = [fmean(seed["reports"][key]["target_macro_f1"] for seed in seeds) for key in keys]

    fig, (ax_abs, ax_delta) = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.7),
        gridspec_kw={"width_ratios": [0.92, 1.18], "wspace": 0.52},
    )

    absolute_indices = [0, 1]
    absolute_labels = [labels[index] for index in absolute_indices]
    absolute_values = [values[index] for index in absolute_indices]
    y_abs = list(range(len(absolute_indices)))
    ax_abs.hlines(y_abs, 0, absolute_values, color=LIGHT, linewidth=4, zorder=1)
    ax_abs.scatter(absolute_values, y_abs, s=45, c=[BLUE, MUTED], edgecolors="white", linewidths=0.7, zorder=3)
    for yi, value in zip(y_abs, absolute_values):
        ax_abs.text(value + 0.018, yi, f"{value:.4f}", va="center", color=INK, fontsize=7.3)
    ax_abs.set_yticks(y_abs, absolute_labels)
    ax_abs.invert_yaxis()
    ax_abs.set_xlim(0, 0.66)
    ax_abs.set_xlabel("Absolute target macro-F1")
    ax_abs.set_title("A  Fixed references", loc="left", weight="bold", color=INK)
    ax_abs.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax_abs.spines[["top", "right", "left"]].set_visible(False)
    ax_abs.tick_params(axis="y", length=0)

    delta_indices = [2, 3, 4, 5]
    delta_labels = [labels[index] for index in delta_indices]
    deltas = [values[index] - values[0] for index in delta_indices]
    delta_colors = [TEAL, RED, AMBER, BLUE]
    y_delta = list(range(len(delta_indices)))
    ax_delta.axvline(0, color=BLUE, linewidth=0.9, linestyle="--")
    ax_delta.hlines(y_delta, 0, deltas, color=LIGHT, linewidth=4, zorder=1)
    ax_delta.scatter(deltas, y_delta, s=45, c=delta_colors, edgecolors="white", linewidths=0.7, zorder=3)
    for yi, value in zip(y_delta, deltas):
        ax_delta.text(value + 0.0018, yi, f"{value:+.4f}", va="center", color=INK, fontsize=7.3)
    ax_delta.set_yticks(y_delta, delta_labels)
    ax_delta.invert_yaxis()
    ax_delta.set_xlim(-0.003, 0.016)
    ax_delta.set_xlabel("Change from skeleton")
    ax_delta.set_title("B  Mechanism test", loc="left", weight="bold", color=INK)
    ax_delta.grid(axis="x", color=LIGHT, linewidth=0.6)
    ax_delta.spines[["top", "right", "left"]].set_visible(False)
    ax_delta.tick_params(axis="y", length=0)
    fig.suptitle(
        "Correspondence-breaking controls exceed aligned fusion",
        x=0.01,
        y=1.01,
        ha="left",
        weight="bold",
        color=INK,
        fontsize=9,
    )
    save(fig, "control_results.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    hrc_objective()
    protocol_comparison()
    model_schematic()
    control_results()
    (OUT / ".generated.stamp").write_text("Generated by scripts/make_latex_paper_figures.py\n")


if __name__ == "__main__":
    main()
