"""Create a paper figure of near-identical IKEA ASM frames with different labels."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

from har.ikea_rgb import extract_frames


ROOT = Path(__file__).resolve().parents[1]
VIDEO = (
    ROOT
    / "data"
    / "ikea_asm"
    / "rgb_dev3"
    / "Lack_TV_Bench"
    / "0025_black_table_04_02_2019_08_20_13_48"
    / "scan_video.avi"
)
OUTPUT_DIR = ROOT / "docs" / "paper" / "fig"
OUTPUT_STEM = "ikea_near_identical_different_labels"

# Each pair straddles an annotated action boundary. The first frame is the
# inclusive end of one segment and the second is the start of the next.
BOUNDARIES = [
    (203, "Pick up leg", 204, "Align leg screw with table thread"),
    (250, "Align leg screw with table thread", 251, "Spin leg"),
    (2857, "Pick up shelf", 2858, "Attach shelf to table"),
]

# The same fixed crop is used on both sides of every comparison. This keeps the
# camera geometry intact and prevents recentering from manufacturing similarity.
CROP = (520, 80, 1700, 760)


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_frames() -> dict[int, Image.Image]:
    frame_ids = [frame for boundary in BOUNDARIES for frame in (boundary[0], boundary[2])]
    with tempfile.TemporaryDirectory() as temp_dir:
        paths = extract_frames(VIDEO, frame_ids, Path(temp_dir))
        missing = sorted(set(frame_ids) - set(paths))
        if missing:
            raise RuntimeError(f"Video did not decode requested frames: {missing}")
        return {
            frame_id: Image.open(paths[frame_id]).convert("RGB").crop(CROP).copy()
            for frame_id in frame_ids
        }


def add_panel(
    axis: plt.Axes,
    image: Image.Image,
    panel_letter: str,
    boundary_role: str,
    action_label: str,
) -> None:
    axis.imshow(image)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#34383d")
        spine.set_linewidth(0.8)

    axis.text(
        0.018,
        0.965,
        f"({panel_letter})  {boundary_role}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#20252a", "edgecolor": "none", "alpha": 0.88},
    )
    axis.text(
        0.5,
        -0.055,
        "IKEA ASM segment label",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=6.4,
        color="#656b70",
        fontvariant="small-caps",
    )
    axis.text(
        0.5,
        -0.105,
        f'“{action_label}”',
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#20252a",
    )


def build_figure(frames: dict[int, Image.Image]) -> plt.Figure:
    figure, axes = plt.subplots(3, 2, figsize=(7.16, 6.25))
    figure.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.055, hspace=0.41, wspace=0.035)

    letters = iter("abcdef")
    for row, (left_frame, left_label, right_frame, right_label) in enumerate(BOUNDARIES):
        add_panel(axes[row, 0], frames[left_frame], next(letters), "segment ends", left_label)
        add_panel(axes[row, 1], frames[right_frame], next(letters), "next segment begins", right_label)

    return figure


def main() -> None:
    configure_plotting()
    frames = load_frames()
    figure = build_figure(frames)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", dpi=300)
    figure.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
