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


def figure_03_s3() -> None:
    fig, ax = canvas(
        "S3 gives one ST-GCN three views of motion",
        "Joint, bone, and velocity channels are stacked before the model—not run as three models.",
    )
    draw_skeleton(ax, 0.15, 0.51, 0.9, color=BLUE, reach=0.3)
    ax.text(0.15, 0.25, "one skeleton clip", ha="center", fontsize=12, fontweight="bold")

    centers = [(0.34, 0.69), (0.34, 0.49), (0.34, 0.29)]
    labels = [("JOINTS", "where each joint is"), ("BONES", "directions between joints"),
              ("VELOCITY", "how joints move")]
    colors = [(BLUE, BLUE_PALE), (PURPLE, PURPLE_PALE), (ORANGE, ORANGE_PALE)]
    for (cx, cy), (title, sub), (edge, fill) in zip(centers, labels, colors):
        arrow(ax, (0.22, 0.51), (cx - 0.095, cy), color=edge, rad=(cy - 0.49) * -0.6)
        node(ax, cx, cy, 0.19, 0.135, title, sub, fill=fill, edge=edge, title_size=14, subtitle_size=9)
    for px, py in [(0.31, 0.70), (0.34, 0.70), (0.37, 0.70)]:
        ax.add_patch(Circle((px, py + 0.025), 0.007, facecolor=BLUE, edgecolor="none"))
    ax.plot([0.31, 0.34, 0.37], [0.515, 0.555, 0.515], color=PURPLE, lw=2)
    arrow(ax, (0.30, 0.27), (0.38, 0.32), color=ORANGE, lw=1.8)

    for _, cy in centers:
        arrow(ax, (0.44, cy), (0.56, 0.49), color=INK, rad=(cy - 0.49) * 0.45)
    node(ax, 0.64, 0.49, 0.16, 0.17, "STACK\nCHANNELS", fill=YELLOW_PALE, edge=YELLOW, title_size=14)
    arrow(ax, (0.73, 0.49), (0.79, 0.49), color=INK)
    node(ax, 0.83, 0.49, 0.13, 0.17, "ONE\nST-GCN", fill=BLUE_PALE, edge=BLUE, title_size=14)
    arrow(ax, (0.90, 0.49), (0.93, 0.49), color=GREEN)
    ax.text(0.97, 0.49, "richer\nmotion", ha="right", va="center", fontsize=12,
            fontweight="bold", color=GREEN)

    ax.text(0.64, 0.16, "IKEA: 74.6%  to  79.0%", ha="center", fontsize=15, fontweight="bold", color=GREEN)
    ax.text(0.64, 0.115, "S3 helped the noisier IKEA pose stream; it did not improve InHARD mocap.",
            ha="center", fontsize=11.5, color=MUTED)
    save(fig, "03_s3_three_motion_views")


def figure_04_dinov2() -> None:
    fig, ax = canvas(
        "DINOv2 looks near the hands to answer “which part?”",
        "The visual model stays frozen; only a small projection is trained with the action model.",
    )
    ax.text(0.09, 0.65, "video", fontsize=12, fontweight="bold", color=ORANGE)
    draw_crop_strip(ax, 0.09, 0.48, 1.25)
    ax.text(0.19, 0.43, "8 crops across the action", ha="center", fontsize=11, color=MUTED)
    ax.text(0.36, 0.53, "×8", ha="center", va="center", fontsize=12, fontweight="bold", color=ORANGE)
    arrow(ax, (0.31, 0.53), (0.40, 0.53), color=ORANGE)

    node(ax, 0.50, 0.53, 0.19, 0.23, "DINOv2", "pretrained visual model", fill=ORANGE_PALE,
         edge=ORANGE, dashed=True, title_size=20)
    ax.text(0.50, 0.62, "FROZEN", ha="center", fontsize=10, fontweight="bold", color=ORANGE)
    arrow(ax, (0.60, 0.53), (0.68, 0.53), color=ORANGE)
    bubble(ax, 0.75, 0.53, 0.12, 0.14, "AVERAGE\nTHE 8", fill=YELLOW_PALE, edge=YELLOW, size=11)
    arrow(ax, (0.81, 0.53), (0.87, 0.53), color=GREEN)
    bubble(ax, 0.92, 0.53, 0.14, 0.18, "OBJECT\nFEATURE", fill=GREEN_PALE, edge=GREEN, size=13)
    ax.text(0.92, 0.37, "SHELF", ha="center", fontsize=17, fontweight="bold", color=GREEN)

    ax.text(0.50, 0.19, "no object detector", ha="center", fontsize=13, fontweight="bold")
    ax.text(0.50, 0.145, "no box or mask labels   •   no DINOv2 fine-tuning", ha="center",
            fontsize=11.5, color=MUTED)
    save(fig, "04_dinov2_hand_crops")


def figure_05_complete_model() -> None:
    fig, ax = canvas(
        "The paper model combines motion and appearance",
        "The branches merge features, then the classifier uses that same fused feature.",
    )
    node(ax, 0.075, 0.51, 0.11, 0.17, "ONE ACTION\nCLIP", fill=YELLOW_PALE, edge=YELLOW, title_size=12)

    arrow(ax, (0.13, 0.55), (0.19, 0.69), color=BLUE, rad=-0.1)
    ax.text(0.20, 0.75, "SKELETON", fontsize=10, fontweight="bold", color=BLUE)
    node(ax, 0.25, 0.67, 0.13, 0.12, "JOINT\nSEQUENCE", fill=BLUE_PALE,
         edge=BLUE, title_size=11.5)
    arrow(ax, (0.32, 0.67), (0.36, 0.67), color=BLUE)
    node(ax, 0.41, 0.67, 0.09, 0.12, "ST-GCN", fill=BLUE_PALE, edge=BLUE, title_size=12)
    arrow(ax, (0.46, 0.67), (0.52, 0.67), color=BLUE)
    bubble(ax, 0.58, 0.67, 0.12, 0.15, "MOTION\nFEATURE", fill=BLUE_PALE, edge=BLUE, size=10.5)

    arrow(ax, (0.13, 0.47), (0.19, 0.33), color=ORANGE, rad=0.1)
    ax.text(0.20, 0.24, "VIDEO", fontsize=10, fontweight="bold", color=ORANGE)
    node(ax, 0.25, 0.35, 0.13, 0.12, "HAND CROPS", fill=ORANGE_PALE, edge=ORANGE, title_size=11)
    arrow(ax, (0.32, 0.35), (0.36, 0.35), color=ORANGE)
    node(ax, 0.41, 0.35, 0.09, 0.12, "DINOv2", "frozen", fill=ORANGE_PALE, edge=ORANGE,
         dashed=True, title_size=12, subtitle_size=8)
    arrow(ax, (0.46, 0.35), (0.52, 0.35), color=ORANGE)
    bubble(ax, 0.58, 0.35, 0.12, 0.15, "OBJECT\nFEATURE", fill=ORANGE_PALE, edge=ORANGE, size=10.5)

    arrow(ax, (0.64, 0.64), (0.66, 0.53), color=BLUE, rad=0.08)
    arrow(ax, (0.64, 0.38), (0.66, 0.49), color=ORANGE, rad=-0.08)
    merge = Polygon([(0.71, 0.60), (0.77, 0.51), (0.71, 0.42), (0.65, 0.51)],
                    closed=True, facecolor=GREEN_PALE, edgecolor=GREEN, lw=2.4)
    ax.add_patch(sketched(merge))
    ax.text(0.71, 0.51, "MERGE\nFEATURES", ha="center", va="center", fontsize=10, fontweight="bold")
    arrow(ax, (0.77, 0.51), (0.775, 0.51), color=GREEN)
    node(ax, 0.835, 0.51, 0.12, 0.20, "VERB-PROTECTED\nCLASSIFIER",
         "same fused feature", fill=GREEN_PALE, edge=GREEN, title_size=9.5, subtitle_size=7.8)
    arrow(ax, (0.895, 0.51), (0.90, 0.51), color=GREEN)
    node(ax, 0.945, 0.51, 0.08, 0.17, "PICK UP\nSHELF", fill=GREEN_PALE,
         edge=GREEN, title_size=10.5)

    ax.text(0.835, 0.31, "motion family  +  object within it", ha="center", fontsize=10,
            fontweight="bold", color=GREEN)
    save(fig, "05_complete_feature_fusion")


def figure_06_project_evolution(metrics: dict) -> None:
    fig, ax = canvas(
        "How the project grew",
        "Each step answered one problem found in the previous model.",
    )
    points = [
        (0.08, 0.48, "ST-GCN", "skeleton-only\nstarting point", BLUE, BLUE_PALE),
        (0.25, 0.61, "WRONG OBJECT", "right motion,\nwrong part", ORANGE, ORANGE_PALE),
        (0.42, 0.48, "DINOv2", "paper appearance\nencoder", ORANGE, ORANGE_PALE),
        (0.59, 0.61, "FUSION HEAD", "motion family +\nobject within it", GREEN, GREEN_PALE),
        (0.76, 0.48, "S3", "joint + bone +\nvelocity for IKEA", PURPLE, PURPLE_PALE),
        (0.92, 0.61, "DINOv3", "later IKEA\nappearance encoder", ORANGE, ORANGE_PALE),
    ]
    for i, (x, y, title, sub, edge, fill) in enumerate(points):
        bubble(ax, x, y, 0.145, 0.145, title, fill=fill, edge=edge, size=11.5)
        ax.text(x, y - 0.115, sub, ha="center", va="top", fontsize=9.5, color=MUTED, linespacing=1.2)
        if i < len(points) - 1:
            nx, ny = points[i + 1][0], points[i + 1][1]
            arrow(ax, (x + 0.075, y + 0.01), (nx - 0.075, ny - 0.01), color=INK,
                  rad=-0.06 if i % 2 == 0 else 0.06)

    ikea = metrics["ikea_crossenv"]["headline"]
    base_conf = ikea["baseline"]["pooled_object_confusion_rate"]["mean"] * 100
    fusion_conf = ikea["fusion"]["pooled_object_confusion_rate"]["mean"] * 100
    base_acc = ikea["baseline"]["top1"]["mean"] * 100
    fusion_acc = ikea["fusion"]["top1"]["mean"] * 100
    recipe_acc = ikea["recipe_c7"]["top1"]["mean"] * 100
    s3_acc = ikea["streams_s3"]["top1"]["mean"] * 100
    dinov3_acc = ikea["dinov3_s3"]["top1"]["mean"] * 100

    ax.text(0.48, 0.24, f"wrong-part errors  {base_conf:.0f}% to {fusion_conf:.0f}%",
            ha="center", fontsize=13, fontweight="bold", color=ORANGE)
    ax.text(0.48, 0.195, f"IKEA accuracy  {base_acc:.0f}% to {fusion_acc:.0f}%",
            ha="center", fontsize=11, color=MUTED)
    ax.text(0.76, 0.24, f"S3:  {recipe_acc:.1f}% to {s3_acc:.1f}%",
            ha="center", fontsize=12, fontweight="bold", color=PURPLE)
    ax.text(0.92, 0.24, f"latest IKEA:  {dinov3_acc:.1f}%",
            ha="center", fontsize=12, fontweight="bold", color=ORANGE)
    ax.text(0.50, 0.10, "Core paper model: ST-GCN motion feature + frozen DINOv2 appearance feature",
            ha="center", fontsize=14, fontweight="bold", color=GREEN)
    save(fig, "06_project_evolution")


def main() -> None:
    configure()
    metrics = load_metrics()
    figure_01_problem()
    figure_02_stgcn()
    figure_03_s3()
    figure_04_dinov2()
    figure_05_complete_model()
    figure_06_project_evolution(metrics)
    print(f"Wrote 6 flowchart figures as SVG + PNG to {OUT}")


if __name__ == "__main__":
    main()
