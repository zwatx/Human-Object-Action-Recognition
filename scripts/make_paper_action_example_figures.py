"""Create publication figures showing similar motion with different object labels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "phase38_visibility_audit" / "context_frames"
OUTPUT = ROOT / "docs" / "paper" / "fig"

INK = "#20242A"
MUTED = "#626971"
SCREWDRIVER = "#D95F36"
COMPONENT = "#267A73"

EXAMPLES = {
    "take_screwdriver": {
        "path": SOURCE / "R-86A3B0E16A65-f3.jpg",
        "sample_id": "P08_R02-u00529-c2",
        "label": "Take screwdriver",
    },
    "take_component": {
        "path": SOURCE / "R-BFF35B88F1E9-f3.jpg",
        "sample_id": "P08_R02-u00669-c8",
        "label": "Take component",
    },
    "put_down_screwdriver": {
        "path": SOURCE / "R-55A5BC4D476F-f3.jpg",
        "sample_id": "P14_R01-u00486-c3",
        "label": "Put down screwdriver",
    },
    "put_down_component": {
        "path": SOURCE / "R-52DD5F60AC06-f3.jpg",
        "sample_id": "P14_R01-u00444-c9",
        "label": "Put down component",
    },
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "text.color": INK,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_image(key: str) -> Image.Image:
    path = EXAMPLES[key]["path"]
    if not path.exists():
        raise FileNotFoundError(path)
    return Image.open(path).convert("RGB")


def load_sequence(review_id: str) -> list[Image.Image]:
    paths = [SOURCE / f"{review_id}-f{index}.jpg" for index in range(4)]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(missing[0])
    return [Image.open(path).convert("RGB") for path in paths]


def style_panel(ax: plt.Axes, label: str, color: str, letter: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(2.2)
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": color, "edgecolor": color},
    )
    ax.set_title(label, fontsize=10.5, fontweight="bold", color=color, pad=5)


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_four_panel() -> None:
    keys = [
        "take_screwdriver",
        "take_component",
        "put_down_screwdriver",
        "put_down_component",
    ]
    colors = [SCREWDRIVER, COMPONENT, SCREWDRIVER, COMPONENT]
    letters = ["(a)", "(b)", "(c)", "(d)"]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.06, wspace=0.08, hspace=0.20)

    for ax, key, color, letter in zip(axes.flat, keys, colors, letters, strict=True):
        ax.imshow(load_image(key))
        style_panel(ax, EXAMPLES[key]["label"], color, letter)

    fig.text(
        0.5,
        0.015,
        "Within each row, body and hand motion remain similar while object identity changes the action label.",
        fontsize=9.5,
        color=MUTED,
        ha="center",
    )
    save_figure(fig, "similar_motion_different_action_labels")


def make_take_pair() -> None:
    keys = ["take_screwdriver", "take_component"]
    colors = [SCREWDRIVER, COMPONENT]
    letters = ["(a)", "(b)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.05, wspace=0.08)

    for ax, key, color, letter in zip(axes, keys, colors, letters, strict=True):
        ax.imshow(load_image(key))
        style_panel(ax, EXAMPLES[key]["label"], color, letter)

    save_figure(fig, "take_same_motion_different_object")


def make_put_down_pair() -> None:
    keys = ["put_down_screwdriver", "put_down_component"]
    colors = [SCREWDRIVER, COMPONENT]
    letters = ["(a)", "(b)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.05, wspace=0.08)

    for ax, key, color, letter in zip(axes, keys, colors, letters, strict=True):
        ax.imshow(load_image(key))
        style_panel(ax, EXAMPLES[key]["label"], color, letter)

    save_figure(fig, "put_down_same_motion_different_object")


def make_temporal_take_comparison() -> None:
    rows = [
        ("Take screwdriver", "R-86A3B0E16A65", SCREWDRIVER),
        ("Take component", "R-BFF35B88F1E9", COMPONENT),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.55))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.89, bottom=0.08, wspace=0.035, hspace=0.10)

    for row_index, (label, review_id, color) in enumerate(rows):
        for column_index, (ax, image) in enumerate(
            zip(axes[row_index], load_sequence(review_id), strict=True)
        ):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(1.6)
            if row_index == 0:
                ax.set_title(
                    ("$t-3$", "$t-2$", "$t-1$", "$t$")[column_index],
                    fontsize=9,
                    color=MUTED,
                    pad=3,
                )

        fig.text(
            0.02,
            0.66 if row_index == 0 else 0.25,
            label.replace(" ", "\n", 1),
            color=color,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="center",
        )

    fig.text(
        0.575,
        0.015,
        "Four present-and-past observations per action; no future frame is used.",
        fontsize=8.8,
        color=MUTED,
        ha="center",
    )
    save_figure(fig, "take_temporal_same_motion_different_object")


def write_provenance() -> None:
    payload = {
        "artifact_version": 1,
        "dataset": "InHARD",
        "visible_internal_identifiers": False,
        "selection": (
            "Each same-verb pair uses real causal hand-region frames from one "
            "participant and recording; the four-class overview combines the two pairs."
        ),
        "figures": [
            "similar_motion_different_action_labels",
            "take_same_motion_different_object",
            "put_down_same_motion_different_object",
            "take_temporal_same_motion_different_object",
        ],
        "examples": {
            key: {
                "sample_id": value["sample_id"],
                "source_path": str(value["path"].relative_to(ROOT)),
                "label": value["label"],
            }
            for key, value in EXAMPLES.items()
        },
    }
    (OUTPUT / "similar_motion_different_action_labels.provenance.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )


def main() -> None:
    configure()
    make_four_panel()
    make_take_pair()
    make_put_down_pair()
    make_temporal_take_comparison()
    write_provenance()
    print(f"Wrote publication figures to {OUTPUT}")


if __name__ == "__main__":
    main()
