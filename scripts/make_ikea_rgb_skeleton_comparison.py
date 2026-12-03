"""Create a paper figure comparing matched IKEA RGB frames and skeletons."""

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
SCAN = "Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48"
VIDEO = ROOT / "data" / "ikea_asm" / "rgb_dev3" / SCAN / "scan_video.avi"
POSE = ROOT / "data" / "ikea_asm" / "pose_dev3_vitpose" / f"{SCAN.replace('/', '__')}.npy"
METADATA = ROOT / "data" / "ikea_asm" / "processed_vitpose_smooth" / "val_meta.json"
OUTPUT_DIR = ROOT / "docs" / "paper" / "fig"
OUTPUT_STEM = "ikea_rgb_skeleton_similar_actions"

LEG_ROW = 7571
SHELF_ROW = 7577
LEG_FRAME = 2076
SHELF_FRAME = 2857
CROP = (650, 90, 1650, 1000)

BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#202428"
MUTED = "#686E73"
PANEL = "#F6F7F8"

COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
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


def verify_metadata() -> None:
    metadata = json.loads(METADATA.read_text())
    by_row = {item["row"]: item for item in metadata}
    expected = (
        (LEG_ROW, "pick up leg", LEG_FRAME),
        (SHELF_ROW, "pick up shelf", SHELF_FRAME),
    )
    for row, action, frame in expected:
        item = by_row[row]
        if item["file"] != SCAN or item["action"] != action:
            raise RuntimeError(f"IKEA metadata changed for row {row}")
        if not item["start_frame"] <= frame <= item["end_frame"]:
            raise RuntimeError(f"Frame {frame} falls outside row {row}")


def load_frames() -> dict[int, Image.Image]:
    requested = [LEG_FRAME, SHELF_FRAME]
    with tempfile.TemporaryDirectory() as temp_dir:
        paths = extract_frames(VIDEO, requested, Path(temp_dir))
        missing = sorted(set(requested) - set(paths))
        if missing:
            raise RuntimeError(f"Video did not decode requested frames: {missing}")
        return {
            frame_id: Image.open(paths[frame_id]).convert("RGB").crop(CROP).copy()
            for frame_id in requested
        }


def pose_layer(size: tuple[int, int], joints: np.ndarray, color: str) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    joints = joints.copy()
    joints[:, 0] -= CROP[0]
    joints[:, 1] -= CROP[1]
    present = joints[:, 2] >= 4.0
    rgb = tuple(round(channel * 255) for channel in mpl.colors.to_rgb(color))
    line_color = rgb + (245,)

    for start, end in COCO_EDGES:
        if not (present[start] and present[end]):
            continue
        points = [tuple(joints[start, :2]), tuple(joints[end, :2])]
        draw.line(points, fill=(255, 255, 255, 225), width=13)
        draw.line(points, fill=line_color, width=7)

    for index, joint in enumerate(joints):
        if not present[index]:
            continue
        x, y = joint[:2]
        radius = 9 if index in (9, 10) else 7
        draw.ellipse(
            (x - radius - 3, y - radius - 3, x + radius + 3, y + radius + 3),
            fill=(255, 255, 255, 230),
        )
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=line_color)
    return layer


def overlay_pose(image: Image.Image, joints: np.ndarray, color: str) -> Image.Image:
    return Image.alpha_composite(image.convert("RGBA"), pose_layer(image.size, joints, color)).convert("RGB")


def centered_pose(joints: np.ndarray) -> np.ndarray:
    xy = joints[:, :2].astype(float)
    hip_center = xy[[11, 12]].mean(axis=0)
    shoulder_center = xy[[5, 6]].mean(axis=0)
    torso_scale = np.linalg.norm(shoulder_center - hip_center)
    if torso_scale <= 0:
        raise RuntimeError("Invalid torso scale in pose")
    normalized = (xy - hip_center) / torso_scale
    normalized[:, 1] *= -1
    return normalized


def draw_pose(axis: plt.Axes, pose: np.ndarray, color: str, linestyle: object, zorder: int) -> None:
    for start, end in COCO_EDGES:
        axis.plot(
            pose[[start, end], 0],
            pose[[start, end], 1],
            color=color,
            linewidth=2.2,
            linestyle=linestyle,
            solid_capstyle="round",
            dash_capstyle="round",
            alpha=0.92,
            zorder=zorder,
        )
    axis.scatter(
        pose[:, 0],
        pose[:, 1],
        s=18,
        facecolor="white",
        edgecolor=color,
        linewidth=1.15,
        zorder=zorder + 1,
    )


def build_figure(frames: dict[int, Image.Image], poses: np.ndarray) -> plt.Figure:
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 2.95), gridspec_kw={"width_ratios": (1, 1, 0.86)})
    figure.subplots_adjust(left=0.018, right=0.985, top=0.84, bottom=0.16, wspace=0.055)

    photos = (
        (LEG_FRAME, BLUE, "Pick up leg"),
        (SHELF_FRAME, ORANGE, "Pick up shelf"),
    )
    for axis, (frame_id, color, label) in zip(axes[:2], photos):
        axis.imshow(overlay_pose(frames[frame_id], poses[frame_id], color))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(label, color=color, fontsize=9.0, fontweight="bold", pad=6)
        for spine in axis.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.25)

    comparison = axes[2]
    comparison.set_facecolor(PANEL)
    leg_pose = centered_pose(poses[LEG_FRAME])
    shelf_pose = centered_pose(poses[SHELF_FRAME])
    draw_pose(comparison, leg_pose, BLUE, "-", 2)
    draw_pose(comparison, shelf_pose, ORANGE, (0, (4, 2.2)), 4)
    combined = np.concatenate((leg_pose, shelf_pose), axis=0)
    x_min, y_min = combined.min(axis=0)
    x_max, y_max = combined.max(axis=0)
    comparison.set_xlim(x_min - 0.22, x_max + 0.22)
    comparison.set_ylim(y_min - 0.16, y_max + 0.16)
    comparison.set_aspect("equal", adjustable="box")
    comparison.set_xticks([])
    comparison.set_yticks([])
    comparison.set_title("Pose-centered overlap", fontsize=8.6, fontweight="bold", pad=6)
    for spine in comparison.spines.values():
        spine.set_color("#B9BEC2")
        spine.set_linewidth(0.9)

    figure.text(
        0.335,
        0.925,
        "RGB frames with detected skeletons",
        ha="center",
        va="center",
        fontsize=7.3,
        color=MUTED,
    )
    figure.text(
        0.5,
        0.055,
        "Different objects, closely matched body configuration",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=INK,
    )
    return figure


def main() -> None:
    configure_plotting()
    verify_metadata()
    frames = load_frames()
    poses = np.load(POSE)
    figure = build_figure(frames, poses)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", dpi=400)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", dpi=400)
    plt.close(figure)


if __name__ == "__main__":
    main()
