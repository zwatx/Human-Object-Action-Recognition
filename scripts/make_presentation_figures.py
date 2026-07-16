"""Generate casual, flowchart-style figures for the short HAR presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation" / "figures"
SCOREBOARD = ROOT / "outputs" / "scoreboard_current" / "scoreboard.json"

PAPER = "#FBF8EF"
INK = "#25272B"
MUTED = "#696B70"
BLUE = "#3D67A6"
BLUE_PALE = "#DCE7F5"
ORANGE = "#D96A45"
ORANGE_PALE = "#F6DED3"
GREEN = "#3E876F"
GREEN_PALE = "#DCECE5"
YELLOW = "#E2AF43"
YELLOW_PALE = "#F7EBCB"
PURPLE = "#806CA8"
PURPLE_PALE = "#E8E0F1"


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Avenir Next", "DejaVu Sans"],
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "svg.fonttype": "none",
            "text.color": INK,
        }
    )


def canvas(title: str, subtitle: str | None = None) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(40 / 3, 7.5))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.055, 0.93, title, fontsize=25, fontweight="bold", va="top")
    ax.plot([0.055, 0.21], [0.875, 0.875], color=YELLOW, lw=7, alpha=0.8, solid_capstyle="round")
    if subtitle:
        ax.text(0.055, 0.835, subtitle, fontsize=13, color=MUTED, va="top")
    return fig, ax


def sketched(artist, scale: float = 1.0, length: float = 120.0, randomness: float = 1.6):
    artist.set_sketch_params(scale=scale, length=length, randomness=randomness)
    return artist


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    rad: float = 0.0,
    lw: float = 2.3,
    style: str = "-|>",
    dashed: bool = False,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=17,
        connectionstyle=f"arc3,rad={rad}",
        linewidth=lw,
        color=color,
        linestyle="--" if dashed else "-",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(sketched(patch))
    return patch


def node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fill: str = PAPER,
    edge: str = INK,
    dashed: bool = False,
    title_size: float = 13,
    subtitle_size: float = 9.5,
) -> None:
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor=fill,
        edgecolor=edge,
        linewidth=2.2,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(sketched(patch))
    ax.text(x, y + (0.018 if subtitle else 0), title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", linespacing=1.05)
    if subtitle:
        ax.text(x, y - 0.045, subtitle, ha="center", va="center", fontsize=subtitle_size,
                color=MUTED, linespacing=1.15)


def bubble(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fill: str,
    edge: str,
    size: float = 13,
) -> None:
    patch = Ellipse((x, y), w, h, facecolor=fill, edgecolor=edge, lw=2.2)
    ax.add_patch(sketched(patch))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold", linespacing=1.1)


def draw_skeleton(
    ax: plt.Axes,
    cx: float,
    cy: float,
    scale: float,
    *,
    color: str = BLUE,
    alpha: float = 1.0,
    reach: float = 0.0,
    motion_arrow: bool = False,
    show_joints: bool = True,
) -> None:
    head = (cx, cy + 0.15 * scale)
    neck = (cx, cy + 0.095 * scale)
    hip = (cx, cy - 0.015 * scale)
    ls = (cx - 0.055 * scale, cy + 0.075 * scale)
    rs = (cx + 0.055 * scale, cy + 0.075 * scale)
    le = (cx - 0.105 * scale, cy + 0.015 * scale)
    re = (cx + (0.105 + 0.035 * reach) * scale, cy + (0.035 + 0.015 * reach) * scale)
    lh = (cx - 0.14 * scale, cy - 0.035 * scale)
    rh = (cx + (0.14 + 0.10 * reach) * scale, cy + (0.02 + 0.035 * reach) * scale)
    lk = (cx - 0.05 * scale, cy - 0.13 * scale)
    rk = (cx + 0.06 * scale, cy - 0.13 * scale)
    lf = (cx - 0.08 * scale, cy - 0.23 * scale)
    rf = (cx + 0.09 * scale, cy - 0.23 * scale)
    segments = [
        (neck, hip), (ls, rs), (ls, le), (le, lh), (rs, re), (re, rh),
        (hip, lk), (lk, lf), (hip, rk), (rk, rf),
    ]
    for a, b in segments:
        line = ax.plot([a[0], b[0]], [a[1], b[1]], color=color, alpha=alpha,
                       lw=2.5 * scale, solid_capstyle="round")[0]
        sketched(line, 0.6, 80, 1.2)
    ax.add_patch(Circle(head, 0.033 * scale, facecolor=PAPER, edgecolor=color,
                        lw=2.2 * scale, alpha=alpha))
    if show_joints:
        for px, py in [neck, hip, ls, rs, le, re, lh, rh, lk, rk]:
            ax.add_patch(Circle((px, py), 0.009 * scale, facecolor=color, edgecolor="none", alpha=alpha))
    if motion_arrow:
        arrow(ax, (rh[0] - 0.03, rh[1] - 0.035), (rh[0] + 0.045, rh[1] + 0.035), color=ORANGE, lw=2)


def draw_skeleton_sequence(ax: plt.Axes, x: float, y: float, scale: float) -> None:
    draw_skeleton(ax, x - 0.055, y, scale, color=BLUE, alpha=0.23, reach=-0.4)
    draw_skeleton(ax, x, y, scale, color=BLUE, alpha=0.52, reach=0.0)
    draw_skeleton(ax, x + 0.055, y, scale, color=BLUE, alpha=1.0, reach=0.65)
    arrow(ax, (x - 0.08, y - 0.17 * scale), (x + 0.115, y - 0.17 * scale), color=BLUE, lw=1.7)


def draw_part(ax: plt.Axes, x: float, y: float, kind: str, color: str = ORANGE) -> None:
    if kind == "shelf":
        plank = Rectangle((x - 0.055, y - 0.012), 0.11, 0.024, facecolor=ORANGE_PALE,
                          edgecolor=color, lw=2)
        ax.add_patch(sketched(plank))
        ax.plot([x - 0.04, x - 0.04], [y - 0.012, y - 0.065], color=color, lw=2.3)
        ax.plot([x + 0.04, x + 0.04], [y - 0.012, y - 0.065], color=color, lw=2.3)
    else:
        leg = Polygon([(x - 0.018, y + 0.06), (x + 0.018, y + 0.06),
                       (x + 0.011, y - 0.055), (x - 0.011, y - 0.055)],
                      closed=True, facecolor=ORANGE_PALE, edgecolor=color, lw=2)
        ax.add_patch(sketched(leg))


def draw_graph_icon(ax: plt.Axes, x: float, y: float, scale: float, color: str = BLUE) -> None:
    pts = [(x, y + 0.06 * scale), (x - 0.045 * scale, y + 0.015 * scale),
           (x + 0.045 * scale, y + 0.015 * scale), (x - 0.03 * scale, y - 0.05 * scale),
           (x + 0.03 * scale, y - 0.05 * scale)]
    for a, b in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=color, lw=2)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.011 * scale, facecolor=PAPER, edgecolor=color, lw=2))


def draw_crop_strip(ax: plt.Axes, x: float, y: float, scale: float = 1.0) -> None:
    for i in range(4):
        px = x + i * 0.052 * scale
        patch = Rectangle((px, y), 0.044 * scale, 0.075 * scale, facecolor="#EFE7D4",
                          edgecolor=ORANGE, lw=1.8)
        ax.add_patch(sketched(patch, 0.5, 70, 1.0))
        ax.add_patch(Circle((px + 0.021 * scale, y + 0.049 * scale), 0.011 * scale,
                            facecolor=ORANGE_PALE, edgecolor=ORANGE, lw=1.2))
        ax.plot([px + 0.008 * scale, px + 0.036 * scale],
                [y + 0.019 * scale, y + 0.019 * scale], color=YELLOW, lw=4 * scale)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    plt.close(fig)


def load_metrics() -> dict:
    with SCOREBOARD.open() as fh:
        return json.load(fh)["datasets"]


def figure_01_problem() -> None:
    fig, ax = canvas(
        "The same motion can mean different actions",
        "Human action recognition has to understand the movement and the object.",
    )
    draw_skeleton_sequence(ax, 0.23, 0.52, 1.0)
    ax.text(0.23, 0.245, "same reaching motion", ha="center", fontsize=13, fontweight="bold", color=BLUE)

    arrow(ax, (0.34, 0.55), (0.49, 0.67), color=INK, rad=-0.10)
    arrow(ax, (0.34, 0.49), (0.49, 0.36), color=INK, rad=0.10)

    draw_part(ax, 0.55, 0.68, "leg")
    draw_part(ax, 0.53, 0.37, "shelf")
    node(ax, 0.72, 0.68, 0.25, 0.13, "PICK UP  —  LEG", fill=ORANGE_PALE, edge=ORANGE, title_size=15)
    node(ax, 0.72, 0.37, 0.25, 0.13, "PICK UP  —  SHELF", fill=ORANGE_PALE, edge=ORANGE, title_size=15)
    arrow(ax, (0.585, 0.68), (0.595, 0.68), color=ORANGE)
    arrow(ax, (0.585, 0.37), (0.595, 0.37), color=ORANGE)

    ax.text(0.5, 0.15, "MOTION", ha="right", fontsize=18, fontweight="bold", color=BLUE)
    ax.text(0.51, 0.15, "+", ha="center", fontsize=18, fontweight="bold")
    ax.text(0.525, 0.15, "OBJECT", ha="left", fontsize=18, fontweight="bold", color=ORANGE)
    ax.text(0.67, 0.15, "= useful action label", ha="left", fontsize=18, fontweight="bold", color=GREEN)
    save(fig, "01_same_motion_different_action")


def figure_02_stgcn() -> None:
    fig, ax = canvas(
        "The starting point: skeletons and ST-GCN",
        "ST-GCN learns how connected body joints move together over time.",
    )
    draw_skeleton_sequence(ax, 0.24, 0.52, 1.1)
    ax.text(0.24, 0.25, "skeleton sequence", ha="center", fontsize=13, fontweight="bold", color=BLUE)
    arrow(ax, (0.33, 0.52), (0.42, 0.52), color=BLUE)

    node(ax, 0.53, 0.52, 0.20, 0.27, "ST-GCN", "body graph + time", fill=BLUE_PALE, edge=BLUE, title_size=20)
    draw_graph_icon(ax, 0.53, 0.61, 0.48, BLUE)
    arrow(ax, (0.64, 0.52), (0.72, 0.52), color=BLUE)
    bubble(ax, 0.81, 0.52, 0.18, 0.18, "MOTION\nFEATURE", fill=BLUE_PALE, edge=BLUE, size=14)
    ax.text(0.81, 0.38, "PICK UP ?", ha="center", va="center", fontsize=17, fontweight="bold")

    ax.text(0.43, 0.22, "S = spatial", fontsize=13, fontweight="bold", color=BLUE)
    ax.text(0.525, 0.22, "connected joints", fontsize=11, color=MUTED)
    ax.text(0.65, 0.22, "T = temporal", fontsize=13, fontweight="bold", color=PURPLE)
    ax.text(0.755, 0.22, "movement over time", fontsize=11, color=MUTED)
    save(fig, "02_stgcn_backbone")
