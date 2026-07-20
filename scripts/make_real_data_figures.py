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

PAPER = "#FFFFFF"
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
COVER_FRAME = 2847
ALL_FRAMES = sorted({LEG_FRAME, SHELF_FRAME, COVER_FRAME, *TEMPORAL_FRAMES})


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


def save(fig: plt.Figure, stem: str, *, transparent: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=180, transparent=transparent)
    plt.close(fig)


def slide_canvas() -> tuple[plt.Figure, plt.Axes]:
    """Create a wide, transparent asset sized for the deck's figure slot."""
    fig, ax = plt.subplots(figsize=(14.25, 5))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def focused_pose_frame(image: Image.Image, joints: np.ndarray) -> Image.Image:
    """Crop the actor and work surface so a single pose remains readable."""
    annotated = overlay_pose(image, joints)
    return annotated.crop((650, 90, 1650, 1000))


def figure_07_same_verb(frames: dict[int, Image.Image], pose: np.ndarray) -> None:
    fig, ax = canvas(
        "Real dataset examples: same verb, different parts",
        "Both labels come from the same IKEA recording; the orange points mark the wrists.",
    )
    leg = overlay_pose(frames[LEG_FRAME], pose[LEG_FRAME])
    shelf = overlay_pose(frames[SHELF_FRAME], pose[SHELF_FRAME])
    add_photo_axes(fig, (0.055, 0.23, 0.425, 0.54), leg, BLUE)
    add_photo_axes(fig, (0.52, 0.23, 0.425, 0.54), shelf, ORANGE)
    ax.text(0.2675, 0.18, "PICK UP — LEG", ha="center", fontsize=19,
            fontweight="bold", color=BLUE)
    ax.text(0.7325, 0.18, "PICK UP — SHELF", ha="center", fontsize=19,
            fontweight="bold", color=ORANGE)
    ax.text(0.5, 0.10, "The body motion is similar; the handled part changes the action label.",
            ha="center", fontsize=15, fontweight="bold", color=GREEN)
    save(fig, "07_real_same_verb_different_parts")


def figure_08_temporal(frames: dict[int, Image.Image], pose: np.ndarray) -> None:
    fig, ax = canvas(
        "Temporal context means comparing separated moments",
        "Three real poses from one “pick up shelf” segment make the motion readable at a glance.",
    )
    milestones = [
        (TEMPORAL_FRAMES[0], "START"),
        (TEMPORAL_FRAMES[3], "CONTACT"),
        (TEMPORAL_FRAMES[-1], "LIFT"),
    ]
    for x, (frame_id, label) in zip((0.075, 0.375, 0.675), milestones):
        image = focused_pose_frame(frames[frame_id], pose[frame_id])
        add_photo_axes(fig, (x, 0.22, 0.25, 0.54), image, BLUE)
        ax.text(x + 0.125, 0.79, label, ha="center", fontsize=13,
                fontweight="bold", color=BLUE)
    for start, end in ((0.325, 0.375), (0.625, 0.675)):
        ax.annotate("", xy=(end - 0.008, 0.49), xytext=(start + 0.008, 0.49),
                    arrowprops={"arrowstyle": "->", "lw": 2.8, "color": ORANGE})
    ax.text(0.5, 0.13, "The clip is resampled into 64 pose steps before ST-GCN.",
            ha="center", fontsize=14, fontweight="bold", color=GREEN)
    save(fig, "08_real_temporal_motion")


def figure_08_temporal_slide(frames: dict[int, Image.Image], pose: np.ndarray) -> None:
    fig, ax = slide_canvas()
    milestones = [
        (TEMPORAL_FRAMES[0], "START"),
        (TEMPORAL_FRAMES[3], "CONTACT"),
        (TEMPORAL_FRAMES[-1], "LIFT"),
    ]
    for x, (frame_id, label) in zip((0.04, 0.365, 0.69), milestones):
        image = focused_pose_frame(frames[frame_id], pose[frame_id])
        add_photo_axes(fig, (x, 0.12, 0.27, 0.76), image, BLUE)
        ax.text(x + 0.135, 0.96, label, ha="center", va="top", fontsize=18,
                fontweight="bold", color=BLUE)
    for start, end in ((0.31, 0.365), (0.635, 0.69)):
        ax.annotate("", xy=(end - 0.01, 0.50), xytext=(start + 0.01, 0.50),
                    arrowprops={"arrowstyle": "->", "lw": 3.0, "color": ORANGE})
    ax.text(0.5, 0.025, "one action becomes 64 pose steps", ha="center", va="bottom",
            fontsize=17, fontweight="bold", color=GREEN)
    save(fig, "08_real_temporal_motion_slide", transparent=True)


def load_pose_clip(row: int) -> np.ndarray:
    meta = json.loads((PROCESSED / "val_meta.json").read_text())
    index = next(i for i, item in enumerate(meta) if item["row"] == row)
    with np.load(PROCESSED / "val.npz") as arrays:
        return arrays["X"][index].copy()


def figure_09_tensor(frames: dict[int, Image.Image], pose: np.ndarray, clip: np.ndarray) -> None:
    fig, ax = canvas(
        "One action becomes a base pose tensor",
        "A stored 3 × 64 × 17 tensor tracks position and confidence before S3 adds derived streams.",
    )
    example = overlay_pose(frames[TEMPORAL_FRAMES[3]], pose[TEMPORAL_FRAMES[3]])
    add_photo_axes(fig, (0.055, 0.25, 0.31, 0.50), example, BLUE)
    ax.text(0.21, 0.20, "source frame + detected joints", ha="center", fontsize=13,
            fontweight="bold", color=BLUE)
    ax.text(0.21, 0.145, "PICK UP — SHELF", ha="center", fontsize=16,
            fontweight="bold", color=INK)

    heatmaps = [
        (clip[0].T, "x position   (negative = left, positive = right)", "RdBu_r", -0.5, 0.5),
        (clip[1].T, "y position   (negative = top, positive = bottom)", "RdBu_r", -0.5, 0.5),
        (clip[2].T, "pose confidence", "viridis", 0.0, 1.0),
    ]
    for index, (data, title, cmap, low, high) in enumerate(heatmaps):
        hax = fig.add_axes((0.45, 0.64 - index * 0.205, 0.49, 0.145))
        image = hax.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap,
                           vmin=low, vmax=high)
        hax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=4)
        hax.set_yticks(range(17))
        hax.set_yticklabels(COCO_NAMES, fontsize=6.5)
        hax.tick_params(axis="y", length=0, pad=3)
        if index == 2:
            hax.set_xlabel("64 sampled moments across the action", fontsize=9)
            hax.set_xticks([0, 16, 32, 48, 63], ["start", "", "middle", "", "end"])
        else:
            hax.set_xticks([])
        colorbar = fig.colorbar(image, ax=hax, fraction=0.021, pad=0.012)
        colorbar.ax.tick_params(labelsize=7)
    ax.text(0.70, 0.10, "S3 derives bone and velocity channels from these real joint values.",
            ha="center", fontsize=13, fontweight="bold", color=GREEN)
    save(fig, "09_real_stgcn_training_tensor")


def load_crop_row(row: int) -> list[Image.Image]:
    images = []
    for frame_index in range(8):
        path = CROPS / f"row{row:05d}_f{frame_index}.jpg"
        if not path.exists():
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB").copy())
    return images


def figure_10_crops(leg_crops: list[Image.Image], shelf_crops: list[Image.Image]) -> None:
    fig, ax = canvas(
        "Three milestones make the hand crops readable",
        "The model encodes eight samples; this presentation view shows reach, contact, and lift.",
    )
    selected = [0, 4, 7]
    rows = [(0.49, "PICK UP — LEG", leg_crops, BLUE),
            (0.205, "PICK UP — SHELF", shelf_crops, ORANGE)]
    for x, label in zip((0.32, 0.53, 0.74), ("REACH", "CONTACT", "LIFT")):
        ax.text(x + 0.065, 0.77, label, ha="center", fontsize=11,
                fontweight="bold", color=MUTED)
    for y, label, images, color in rows:
        ax.text(0.055, y + 0.09, label, ha="left", va="center", fontsize=13,
                fontweight="bold", color=color)
        for x, index in zip((0.32, 0.53, 0.74), selected):
            add_photo_axes(fig, (x, y, 0.13, 0.24), images[index], color)
    ax.text(0.53, 0.105, "The model still encodes all eight crops; three are shown here for clarity.",
            ha="center", fontsize=14, fontweight="bold", color=GREEN)
    save(fig, "10_real_dinov2_hand_crops")


def figure_10_crops_slide(leg_crops: list[Image.Image], shelf_crops: list[Image.Image]) -> None:
    fig, ax = slide_canvas()
    selected = [0, 4, 7]
    columns = (0.30, 0.51, 0.72)
    for x, label in zip(columns, ("REACH", "CONTACT", "LIFT")):
        ax.text(x + 0.065, 0.98, label, ha="center", va="top", fontsize=17,
                fontweight="bold", color=MUTED)
    rows = [(0.54, "PICK UP — LEG", leg_crops, BLUE),
            (0.10, "PICK UP — SHELF", shelf_crops, ORANGE)]
    for y, label, images, color in rows:
        ax.text(0.03, y + 0.16, label, ha="left", va="center", fontsize=17,
                fontweight="bold", color=color)
        for x, index in zip(columns, selected):
            add_photo_axes(fig, (x, y, 0.13, 0.34), images[index], color)
    save(fig, "10_real_dinov2_hand_crops_slide", transparent=True)


def main() -> None:
    configure()
    for path in (VIDEO, POSE, PROCESSED / "val.npz", CROPS):
        if not path.exists():
            raise SystemExit(f"missing required input: {path}")
    pose = np.load(POSE, mmap_mode="r")
    frames = read_video_frames()
    figure_07_same_verb(frames, pose)
    figure_08_temporal(frames, pose)
    figure_08_temporal_slide(frames, pose)
    figure_09_tensor(frames, pose, load_pose_clip(SHELF_ROW))
    leg_crops = load_crop_row(LEG_ROW)
    shelf_crops = load_crop_row(SHELF_ROW)
    figure_10_crops(leg_crops, shelf_crops)
    figure_10_crops_slide(leg_crops, shelf_crops)
    frames[COVER_FRAME].crop((600, 150, 1800, 825)).save(OUT / "11_real_title_frame.png")
    print(f"Wrote real-data presentation figures to {OUT}")


if __name__ == "__main__":
    main()
