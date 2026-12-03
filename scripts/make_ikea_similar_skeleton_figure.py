"""Create a paper figure comparing similar IKEA ASM skeleton sequences."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "ikea_asm" / "processed_vitpose_smooth"
OUTPUT_DIR = ROOT / "docs" / "paper" / "fig"
OUTPUT_STEM = "ikea_similar_skeleton_different_objects"

CLIP_A_INDEX = 3240
CLIP_B_INDEX = 3249
ACTION_A = "pick up leg"
ACTION_B = "pick up shelf"
SAMPLE_STEPS = (0, 21, 42, 63)
PROGRESS_LABELS = ("Start", "One-third", "Two-thirds", "End")

BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#202428"
MUTED = "#686E73"
GUIDE = "#D8DCDF"

# Body joints only. Facial keypoints are omitted from the visualization for
# clarity; the saved model inputs remain unchanged.
BODY_JOINTS = tuple(range(5, 17))
DISPLAY_JOINTS = tuple(range(17))
BODY_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
        }
    )


def load_clips() -> tuple[np.ndarray, np.ndarray]:
    metadata = json.loads((PROCESSED / "train_meta.json").read_text())
    meta_a = metadata[CLIP_A_INDEX]
    meta_b = metadata[CLIP_B_INDEX]
    if meta_a["action"] != ACTION_A or meta_b["action"] != ACTION_B:
        raise RuntimeError("The selected IKEA ASM action labels changed")
    if meta_a["file"] != meta_b["file"]:
        raise RuntimeError("The selected skeleton sequences are not from one recording")

    with np.load(PROCESSED / "train.npz") as arrays:
        clip_a = arrays["X"][CLIP_A_INDEX].copy()
        clip_b = arrays["X"][CLIP_B_INDEX].copy()
    if clip_a.shape != (3, 64, 17) or clip_b.shape != (3, 64, 17):
        raise RuntimeError("Expected two 3 x 64 x 17 skeleton sequences")
    return clip_a, clip_b


def draw_skeleton(
    axis: plt.Axes,
    pose: np.ndarray,
    *,
    color: str,
    linestyle: str,
    zorder: int,
) -> None:
    shoulder_center = pose[[5, 6], :2].mean(axis=0)
    hip_center = pose[[11, 12], :2].mean(axis=0)
    head_center = pose[:5, :2].mean(axis=0)
    shoulder_width = np.linalg.norm(pose[5, :2] - pose[6, :2])
    head_radius = max(shoulder_width * 0.27, 0.012)

    for start, end in BODY_EDGES:
        axis.plot(
            (pose[start, 0], pose[end, 0]),
            (-pose[start, 1], -pose[end, 1]),
            color=color,
            linewidth=2.7,
            linestyle=linestyle,
            solid_capstyle="round",
            dash_capstyle="round",
            alpha=0.9,
            zorder=zorder,
        )
    for start, end in ((head_center, shoulder_center), (shoulder_center, hip_center)):
        axis.plot(
            (start[0], end[0]),
            (-start[1], -end[1]),
            color=color,
            linewidth=2.7,
            linestyle=linestyle,
            solid_capstyle="round",
            dash_capstyle="round",
            alpha=0.9,
            zorder=zorder,
        )
    axis.add_patch(
        Circle(
            (head_center[0], -head_center[1]),
            head_radius,
            facecolor="none",
            edgecolor=color,
            linewidth=1.8,
            linestyle=linestyle,
            alpha=0.95,
            zorder=zorder + 1,
        )
    )
    axis.scatter(
        pose[list(BODY_JOINTS), 0],
        -pose[list(BODY_JOINTS), 1],
        s=23,
        facecolor="white",
        edgecolor=color,
        linewidth=1.3,
        zorder=zorder + 1,
    )


def shared_limits(clip_a: np.ndarray, clip_b: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    points = []
    for clip in (clip_a, clip_b):
        for step in SAMPLE_STEPS:
            pose = clip[:2, step, list(DISPLAY_JOINTS)].T
            points.append(np.column_stack((pose[:, 0], -pose[:, 1])))
    all_points = np.concatenate(points, axis=0)
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    x_pad = max((x_max - x_min) * 0.14, 0.025)
    y_pad = max((y_max - y_min) * 0.10, 0.025)
    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)


def build_figure(clip_a: np.ndarray, clip_b: np.ndarray) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(7.16, 2.95))
    figure.subplots_adjust(left=0.025, right=0.985, top=0.72, bottom=0.27, wspace=0.08)
    x_limits, y_limits = shared_limits(clip_a, clip_b)

    for axis, step in zip(axes, SAMPLE_STEPS):
        draw_skeleton(axis, clip_a[:2, step].T, color=BLUE, linestyle="-", zorder=2)
        draw_skeleton(axis, clip_b[:2, step].T, color=ORANGE, linestyle=(0, (4, 2.2)), zorder=4)
        axis.set_xlim(*x_limits)
        axis.set_ylim(*y_limits)
        axis.set_aspect("equal", adjustable="box")
        axis.axis("off")

    legend_handles = (
        Line2D([0], [0], color=BLUE, linewidth=2.7, marker="o", markersize=4.5,
               markerfacecolor="white", label="Pick up leg"),
        Line2D([0], [0], color=ORANGE, linewidth=2.7, linestyle=(0, (4, 2.2)),
               marker="o", markersize=4.5, markerfacecolor="white", label="Pick up shelf"),
    )
    figure.legend(
        handles=legend_handles,
        title="Overlaid skeleton sequences",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        title_fontsize=7.2,
        handlelength=2.7,
        columnspacing=2.2,
    )

    centers = [axis.get_position().x0 + axis.get_position().width / 2 for axis in axes]
    timeline_y = 0.145
    figure.add_artist(
        FancyArrowPatch(
            (centers[0] - 0.07, timeline_y),
            (centers[-1] + 0.07, timeline_y),
            transform=figure.transFigure,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.8,
            color=MUTED,
        )
    )
    for center, label in zip(centers, PROGRESS_LABELS):
        figure.add_artist(
            Line2D(
                (center, center),
                (timeline_y + 0.014, 0.255),
                transform=figure.transFigure,
                color=GUIDE,
                linewidth=0.75,
                linestyle=(0, (1.5, 2.2)),
            )
        )
        figure.add_artist(
            Line2D(
                (center,),
                (timeline_y,),
                transform=figure.transFigure,
                marker="o",
                markersize=4.5,
                markerfacecolor="white",
                markeredgecolor=MUTED,
                markeredgewidth=0.9,
            )
        )
        figure.text(center, 0.095, label, ha="center", va="center",
                    fontsize=7.5, fontweight="bold")
    figure.text(0.5, 0.04, "Time within the labeled action clip", ha="center", va="center",
                fontsize=7.3, color=MUTED)
    return figure


def main() -> None:
    configure_plotting()
    clip_a, clip_b = load_clips()
    figure = build_figure(clip_a, clip_b)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", dpi=400)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", dpi=400)
    plt.close(figure)


if __name__ == "__main__":
    main()
