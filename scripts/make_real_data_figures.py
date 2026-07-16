"""Generate presentation figures from one aligned IKEA ASM dataset recording."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from har.ikea_rgb import extract_frames


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation" / "figures"
SCAN = "Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48"
VIDEO = ROOT / "data" / "ikea_asm" / "rgb_dev3" / SCAN / "scan_video.avi"
POSE = ROOT / "data" / "ikea_asm" / "pose_dev3_vitpose" / f"{SCAN.replace('/', '__')}.npy"
PROCESSED = ROOT / "data" / "ikea_asm" / "processed_vitpose_smooth"
CROPS = ROOT / "data" / "ikea_asm" / "rgb_crops" / SCAN.replace("/", "__")

PAPER = "#FBF8EF"
INK = "#25272B"
MUTED = "#696B70"
BLUE = "#2F67B1"
ORANGE = "#E2663E"
GREEN = "#2E806A"
YELLOW = "#E2AF43"

COCO_NAMES = [
    "nose", "L eye", "R eye", "L ear", "R ear", "L shoulder", "R shoulder",
    "L elbow", "R elbow", "L wrist", "R wrist", "L hip", "R hip", "L knee",
    "R knee", "L ankle", "R ankle",
]
COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
    (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

LEG_ROW = 7551
LEG_FRAME = 198
SHELF_ROW = 7577
SHELF_FRAME = 2857
TEMPORAL_FRAMES = [2803, 2814, 2825, 2836, 2847, 2857]
ALL_FRAMES = sorted({LEG_FRAME, SHELF_FRAME, *TEMPORAL_FRAMES})


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Avenir Next", "DejaVu Sans"],
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "text.color": INK,
        }
    )


def canvas(title: str, subtitle: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(40 / 3, 7.5))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.055, 0.93, title, fontsize=25, fontweight="bold", va="top")
    ax.plot([0.055, 0.21], [0.875, 0.875], color=YELLOW, lw=7, alpha=0.8,
            solid_capstyle="round")
    ax.text(0.055, 0.835, subtitle, fontsize=13, color=MUTED, va="top")
    return fig, ax


def read_video_frames() -> dict[int, Image.Image]:
    with tempfile.TemporaryDirectory() as tmp:
        paths = extract_frames(VIDEO, ALL_FRAMES, Path(tmp))
        missing = sorted(set(ALL_FRAMES) - set(paths))
        if missing:
            raise RuntimeError(f"video did not decode requested frames: {missing}")
        return {frame_id: Image.open(path).convert("RGB").copy() for frame_id, path in paths.items()}


def pose_layer(size: tuple[int, int], joints: np.ndarray, color: str = BLUE,
               min_score: float = 4.0, alpha: int = 235) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    present = joints[:, 2] >= min_score
    rgb = mpl.colors.to_rgb(color)
    line_color = tuple(round(value * 255) for value in rgb) + (alpha,)
    for a, b in COCO_EDGES:
        if present[a] and present[b]:
            points = [tuple(joints[a, :2]), tuple(joints[b, :2])]
            draw.line(points, fill=(255, 255, 255, min(alpha, 210)), width=11)
            draw.line(points, fill=line_color, width=6)
    for index, joint in enumerate(joints):
        if not present[index]:
            continue
        x, y = joint[:2]
        radius = 10 if index in (9, 10) else 7
        fill = (226, 102, 62, alpha) if index in (9, 10) else line_color
        draw.ellipse((x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
                     fill=(255, 255, 255, min(alpha, 220)))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    return layer


def overlay_pose(image: Image.Image, joints: np.ndarray, color: str = BLUE) -> Image.Image:
    return Image.alpha_composite(image.convert("RGBA"), pose_layer(image.size, joints, color)).convert("RGB")


def add_photo_axes(fig: plt.Figure, rect: tuple[float, float, float, float], image: Image.Image,
                   border: str = INK) -> plt.Axes:
    ax = fig.add_axes(rect)
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(border)
        spine.set_linewidth(2.2)
    return ax


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    plt.close(fig)
