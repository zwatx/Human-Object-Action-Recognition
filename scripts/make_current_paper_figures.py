#!/usr/bin/env python3
"""Generate current-state HAR manuscript figures from verified project facts."""

from __future__ import annotations

import html
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "paper"

INK = "#17253A"
MUTED = "#53657A"
BLUE = "#2F6FAD"
BLUE_FILL = "#EAF3FA"
ORANGE = "#D8792B"
ORANGE_FILL = "#FFF1E4"
GREEN = "#2D7A62"
GREEN_FILL = "#E7F4EF"
RED = "#B54A4A"
RED_FILL = "#FBECEC"
GRAY_FILL = "#F4F6F8"
BORDER = "#CBD5E1"


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 24,
    weight: int = 400,
    fill: str = INK,
    anchor: str = "middle",
) -> str:
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{esc(value)}</text>'
    )


def lines(
    x: float,
    y: float,
    values: list[str],
    *,
    size: int = 20,
    weight: int = 400,
    fill: str = MUTED,
    anchor: str = "middle",
    spacing: int = 28,
) -> str:
    return "\n".join(
        text(
            x,
            y + index * spacing,
            value,
            size=size,
            weight=weight,
            fill=fill,
            anchor=anchor,
        )
        for index, value in enumerate(values)
    )


def box(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str,
    stroke: str,
    radius: int = 18,
    stroke_width: int = 3,
) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = MUTED) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-width="4" marker-end="url(#arrow)"/>'
    )


def svg_document(body: str, *, width: int, height: int, title: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{esc(title)}</title>
  <desc id="desc">{esc(title)}</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/>
    </marker>
  </defs>
  <rect width="{width}" height="{height}" fill="#FFFFFF"/>
{body}
</svg>
"""


def architecture() -> str:
    parts = [
        text(60, 60, "CAUSAL TWO-STREAM SCREEN", size=34, weight=700, anchor="start"),
        text(
            60,
            98,
            "Implemented and tested on development/calibration data; detector branch excluded",
            size=20,
            fill=MUTED,
            anchor="start",
        ),
        box(55, 160, 225, 130, fill=GRAY_FILL, stroke=BORDER),
        text(168, 205, "INPUT VIDEO", size=24, weight=700),
        lines(168, 240, ["shared causal timeline", "past + present only"], size=18),
        arrow(280, 225, 350, 225),
        box(350, 130, 305, 170, fill=BLUE_FILL, stroke=BLUE),
        text(502, 178, "DENSE-JOINT MOTION", size=24, weight=700, fill=BLUE),
        lines(
            502,
            218,
            ["joint trajectories over time", "class + boundary evidence", "fixed skeleton source"],
            size=18,
        ),
        box(350, 350, 305, 180, fill=ORANGE_FILL, stroke=ORANGE),
        text(502, 397, "LOCALIZED APPEARANCE", size=24, weight=700, fill=ORANGE),
        lines(
            502,
            438,
            ["two causal hand-area CLS tokens", "64-D registered representation", "availability + freshness"],
            size=18,
        ),
        arrow(280, 225, 350, 430),
        arrow(655, 215, 760, 300),
        arrow(655, 440, 760, 330),
        box(760, 205, 340, 235, fill=GREEN_FILL, stroke=GREEN),
        text(930, 250, "TIME ALIGNMENT + GATE", size=24, weight=700, fill=GREEN),
        lines(
            930,
            292,
            [
                "same skeleton update t",
                "appearance correction only if available",
                "ordered evidence must beat controls",
                "skeleton stays primary",
            ],
            size=18,
        ),
        arrow(1100, 322, 1180, 322),
        box(1180, 245, 250, 155, fill=BLUE_FILL, stroke=BLUE),
        text(1305, 292, "ACTION STREAM", size=24, weight=700, fill=BLUE),
        lines(1305, 330, ["four target actions", "background + boundaries"], size=18),
        box(760, 500, 670, 120, fill=GREEN_FILL, stroke=GREEN),
        text(1095, 545, "EXACT MISSING-APPEARANCE FALLBACK", size=22, weight=700, fill=GREEN),
        text(1095, 582, "a(t) = 0  ⇒  fused output = skeleton output, element for element", size=20),
        box(55, 585, 600, 78, fill=RED_FILL, stroke=RED),
        text(355, 620, "OBJECT DETECTOR: RESEARCH BRANCH STOPPED", size=20, weight=700, fill=RED),
        text(355, 648, "visibility prerequisite failed; no detector result is claimed", size=17, fill=MUTED),
    ]
    return svg_document("\n".join(parts), width=1480, height=710, title="Causal two-stream HAR architecture")


def protocol_boundary() -> str:
    parts = [
        text(55, 62, "CURRENT DATA BOUNDARY AND EVALUATION CONTRACT", size=34, weight=700, anchor="start"),
        text(
            55,
            100,
            "Model updates are confined to fit data; calibration cannot change the recipe",
            size=20,
            fill=MUTED,
            anchor="start",
        ),
        box(55, 160, 365, 240, fill=BLUE_FILL, stroke=BLUE),
        text(238, 205, "FIT", size=26, weight=700, fill=BLUE),
        lines(
            238,
            248,
            [
                "8 development subjects",
                "optimizer + normalization",
                "class weighting",
                "fit-internal checkpointing",
                "no calibration feedback",
            ],
            size=19,
            spacing=31,
        ),
        arrow(420, 280, 535, 280),
        box(535, 160, 365, 240, fill=ORANGE_FILL, stroke=ORANGE),
        text(718, 205, "FREEZE", size=26, weight=700, fill=ORANGE),
        lines(
            718,
            248,
            [
                "immutable seed recipe",
                "checkpoint + input hashes",
                "three fusion seeds",
                "six registered conditions",
                "no threshold changes",
            ],
            size=19,
            spacing=31,
        ),
        arrow(900, 280, 1015, 280),
        box(1015, 160, 365, 240, fill=GREEN_FILL, stroke=GREEN),
        text(1198, 205, "P13 / P14 CALIBRATION", size=24, weight=700, fill=GREEN),
        lines(
            1198,
            248,
            [
                "one evaluation per frozen seed",
                "target + global metrics",
                "shuffle + wrong-object controls",
                "exact missing fallback",
                "pass or clean stop",
            ],
            size=19,
            spacing=31,
        ),
        box(55, 485, 1325, 150, fill=RED_FILL, stroke=RED),
        text(718, 535, "PROTECTED FINAL REMAINS SEALED", size=25, weight=700, fill=RED),
        lines(
            718,
            575,
            [
                "No protected-final arrays, media, tuning, evaluation, or result appears in this paper.",
                "A later frozen-winner claim requires separate authorization and immutable receipts.",
            ],
            size=19,
            spacing=32,
        ),
    ]
    return svg_document("\n".join(parts), width=1440, height=690, title="HAR data split and evaluation protocol")


def negative_result() -> str:
    bar_left = 330
    bar_width = 815
    gate_x = bar_left + bar_width
    recorded_x = bar_left + bar_width * (0.006680005483094997 / 0.05)
    parts = [
        text(55, 62, "CURRENT LOCALIZED-APPEARANCE SCREEN: CLEAN STOP", size=34, weight=700, anchor="start"),
        text(
            55,
            100,
            "The immutable report verifies +0.006680 for every fusion seed; the registered conjunction still fails",
            size=19,
            fill=MUTED,
            anchor="start",
        ),
        text(55, 205, "Target macro-F1", size=22, weight=700, anchor="start"),
        box(bar_left, 175, bar_width, 56, fill=GRAY_FILL, stroke=BORDER, radius=8, stroke_width=2),
        f'<rect x="{bar_left}" y="175" width="{max(recorded_x - bar_left, 8):.1f}" height="56" rx="8" fill="{ORANGE}"/>',
        f'<line x1="{gate_x}" y1="155" x2="{gate_x}" y2="255" stroke="{RED}" stroke-width="5"/>',
        text(recorded_x, 278, "verified +0.006680", size=18, weight=700, fill=ORANGE),
        text(gate_x, 278, "required +0.05", size=18, weight=700, fill=RED),
        box(55, 340, 400, 190, fill=RED_FILL, stroke=RED),
        text(255, 385, "PERFORMANCE GATE", size=22, weight=700, fill=RED),
        lines(
            255,
            425,
            [
                "ordered fusion did not pass",
                "shuffle control was stronger",
                "wrong-object control was stronger",
            ],
            size=19,
            spacing=34,
        ),
        box(520, 340, 400, 190, fill=GREEN_FILL, stroke=GREEN),
        text(720, 385, "FALLBACK CONTRACT", size=22, weight=700, fill=GREEN),
        lines(
            720,
            425,
            [
                "forced appearance missing",
                "probabilities exactly equal",
                "decoded stream exactly equal",
            ],
            size=19,
            spacing=34,
        ),
        box(985, 340, 400, 190, fill=BLUE_FILL, stroke=BLUE),
        text(1185, 385, "SCIENTIFIC DECISION", size=22, weight=700, fill=BLUE),
        lines(
            1185,
            425,
            [
                "no fusion gain claimed",
                "dense-joint baseline retained",
                "true-S3 baseline also failed",
            ],
            size=19,
            spacing=34,
        ),
        text(
            720,
            610,
            "A small positive delta is insufficient when controls reproduce it and the registered conjunction fails.",
            size=21,
            weight=700,
        ),
    ]
    return svg_document("\n".join(parts), width=1440, height=660, title="HAR negative appearance-screen result")


def write_figure(name: str, contents: str) -> None:
    svg_path = OUT / f"{name}.svg"
    png_path = OUT / f"{name}.png"
    svg_path.write_text(contents)
    subprocess.run(
        ["rsvg-convert", "-w", "1800", "-o", str(png_path), str(svg_path)],
        check=True,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_figure("fig_current_architecture", architecture())
    write_figure("fig_protocol_boundary", protocol_boundary())
    write_figure("fig_negative_result", negative_result())
    print("PASS: generated 3 SVG sources and 3 paper-resolution PNG renders")


if __name__ == "__main__":
    main()
