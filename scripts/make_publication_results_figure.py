#!/usr/bin/env python3
"""Build the publication summary figure from receipt-bound HAR evidence."""

from __future__ import annotations

import html
import json
import statistics
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"
BENCHMARK = ROOT / "docs" / "target_action_benchmark" / "benchmark.json"
SCREEN = PAPER / "appearance_skeleton_screen_report.json"
VISIBILITY = (
    ROOT
    / "docs"
    / "phase38_visibility_audit"
    / "visibility_context_repair_gate.json"
)

INK = "#17212B"
MUTED = "#5E6B75"
GRID = "#D8DEE4"
PANEL = "#F7F9FA"
TEAL = "#1F7A6D"
TEAL_LIGHT = "#BFDCD6"
BLUE = "#3A6EA5"
SLATE = "#657786"
ORANGE = "#C77822"
RED = "#B44747"
LIGHT_RED = "#F1CCCC"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def text(
    x: float,
    y: float,
    value: object,
    *,
    size: int = 22,
    weight: int = 400,
    fill: str = INK,
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{esc(value)}</text>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = GRID,
    width: float = 2,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
    )


def rect(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str,
    stroke: str = "none",
    radius: float = 0,
    stroke_width: float = 1,
) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" rx="{radius:.1f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def representation_panel(benchmark: dict) -> list[str]:
    panel_x, panel_y, panel_w, panel_h = 35, 90, 500, 735
    plot_x, plot_y, plot_w = 175, 225, 320
    scale_max = 0.65
    rows = [
        ("Localized CLS", "localized_cls", TEAL),
        ("Ordered tokens", "ordered", BLUE),
        ("Spatial perm.", "spatial_permutation", SLATE),
        ("Temporal shuffle", "temporal_shuffle", ORANGE),
        ("Wrong object", "wrong_object", RED),
    ]
    parts = [
        rect(panel_x, panel_y, panel_w, panel_h, fill=PANEL, stroke=GRID, radius=16),
        text(panel_x + 24, panel_y + 42, "A", size=30, weight=700),
        text(panel_x + 67, panel_y + 42, "Representation screen", size=27, weight=700),
        text(
            panel_x + 24,
            panel_y + 78,
            "Target macro-F1 on 297 calibration updates",
            size=18,
            fill=MUTED,
        ),
    ]
    for tick in (0.0, 0.2, 0.4, 0.6):
        tick_x = plot_x + (tick / scale_max) * plot_w
        parts.append(line(tick_x, plot_y - 20, tick_x, plot_y + 485))
        parts.append(text(tick_x, plot_y - 30, f"{tick:.1f}", size=17, fill=MUTED, anchor="middle"))

    intervals = benchmark["uncertainty"]["condition_intervals"]
    metrics = benchmark["metrics"]
    for index, (label, key, color) in enumerate(rows):
        y = plot_y + index * 92
        value = metrics[key]["macro_f1"]
        low = intervals[key]["macro_f1"]["low"]
        high = intervals[key]["macro_f1"]["high"]
        bar_width = (value / scale_max) * plot_w
        low_x = plot_x + (low / scale_max) * plot_w
        high_x = plot_x + (high / scale_max) * plot_w
        parts.extend(
            [
                text(plot_x - 12, y + 26, label, size=18, anchor="end"),
                rect(plot_x, y, bar_width, 38, fill=color, radius=5),
                line(low_x, y + 19, high_x, y + 19, stroke=INK, width=3),
                line(low_x, y + 11, low_x, y + 27, stroke=INK, width=3),
                line(high_x, y + 11, high_x, y + 27, stroke=INK, width=3),
                text(
                    min(high_x + 12, panel_x + panel_w - 12),
                    y + 27,
                    f"{value:.3f}",
                    size=18,
                    weight=700,
                ),
            ]
        )
    delta = benchmark["paired_comparisons_vs_ordered"]["localized_cls"]["macro_f1_delta"]
    interval = benchmark["uncertainty"]["ordered_minus_condition_macro_f1_intervals"][
        "localized_cls"
    ]
    parts.extend(
        [
            line(panel_x + 24, panel_y + panel_h - 102, panel_x + panel_w - 24, panel_y + panel_h - 102),
            text(
                panel_x + 24,
                panel_y + panel_h - 66,
                f"Ordered - CLS: {delta:.3f}",
                size=19,
                weight=700,
            ),
            text(
                panel_x + 24,
                panel_y + panel_h - 34,
                f"95% cluster bootstrap [{interval['low']:.3f}, {interval['high']:.3f}]",
                size=17,
                fill=MUTED,
            ),
        ]
    )
    return parts


def fusion_panel(screen: dict) -> list[str]:
    panel_x, panel_y, panel_w, panel_h = 555, 90, 620, 735
    plot_x, plot_y, plot_w, plot_h = 615, 220, 500, 450
    scale_max = 0.65
    reports = screen["seeds"]
    keys = [
        ("Skeleton", "skeleton_only", SLATE),
        ("Fused", "fused", BLUE),
        ("Shuffle", "within_recording_appearance_shuffle", ORANGE),
        ("Wrong\nobject", "wrong_object", RED),
        ("Appearance\nonly", "appearance_only", TEAL_LIGHT),
    ]
    values = {
        key: statistics.mean(seed["reports"][key]["target_macro_f1"] for seed in reports)
        for _, key, _ in keys
    }
    parts = [
        rect(panel_x, panel_y, panel_w, panel_h, fill=PANEL, stroke=GRID, radius=16),
        text(panel_x + 24, panel_y + 42, "B", size=30, weight=700),
        text(panel_x + 67, panel_y + 42, "Causal fusion screen", size=27, weight=700),
        text(
            panel_x + 24,
            panel_y + 78,
            "Target macro-F1; mean over three fusion seeds",
            size=18,
            fill=MUTED,
        ),
    ]
    for tick in (0.0, 0.2, 0.4, 0.6):
        tick_y = plot_y + plot_h - (tick / scale_max) * plot_h
        parts.append(line(plot_x, tick_y, plot_x + plot_w, tick_y))
        parts.append(text(plot_x - 12, tick_y + 6, f"{tick:.1f}", size=17, fill=MUTED, anchor="end"))

    bar_width = 72
    gap = (plot_w - bar_width * len(keys)) / (len(keys) - 1)
    for index, (label, key, color) in enumerate(keys):
        x = plot_x + index * (bar_width + gap)
        value = values[key]
        height = (value / scale_max) * plot_h
        y = plot_y + plot_h - height
        parts.extend(
            [
                rect(x, y, bar_width, height, fill=color, radius=4),
                text(x + bar_width / 2, y - 10, f"{value:.3f}", size=17, weight=700, anchor="middle"),
            ]
        )
        for line_index, label_line in enumerate(label.split("\n")):
            parts.append(
                text(
                    x + bar_width / 2,
                    plot_y + plot_h + 31 + line_index * 21,
                    label_line,
                    size=16,
                    anchor="middle",
                )
            )

    threshold = values["skeleton_only"] + 0.05
    threshold_y = plot_y + plot_h - (threshold / scale_max) * plot_h
    parts.extend(
        [
            line(
                plot_x,
                threshold_y,
                plot_x + plot_w,
                threshold_y,
                stroke=RED,
                width=3,
                dash="10 7",
            ),
            text(
                plot_x + plot_w - 2,
                threshold_y - 9,
                "registered +0.05 threshold",
                size=16,
                weight=700,
                fill=RED,
                anchor="end",
            ),
            text(
                panel_x + 24,
                panel_y + panel_h - 64,
                "Fused - skeleton: +0.0067; P13: -0.0072; P14: +0.0078",
                size=18,
                weight=700,
            ),
            text(
                panel_x + 24,
                panel_y + panel_h - 32,
                "Both semantic and temporal controls exceeded ordered fusion.",
                size=17,
                fill=MUTED,
            ),
        ]
    )
    return parts


def visibility_panel(visibility: dict) -> list[str]:
    panel_x, panel_y, panel_w, panel_h = 1195, 90, 370, 735
    counts = visibility["visibility_gate"]["final_decision_counts"]
    total = sum(counts.values())
    bar_x, bar_y, bar_w, bar_h = panel_x + 38, panel_y + 220, panel_w - 76, 72
    parts = [
        rect(panel_x, panel_y, panel_w, panel_h, fill=PANEL, stroke=GRID, radius=16),
        text(panel_x + 24, panel_y + 42, "C", size=30, weight=700),
        text(panel_x + 67, panel_y + 42, "Visibility gate", size=27, weight=700),
        text(
            panel_x + 24,
            panel_y + 78,
            "100 context-repaired crops",
            size=18,
            fill=MUTED,
        ),
        text(panel_x + panel_w / 2, panel_y + 158, "Required: 100 yes", size=22, weight=700, anchor="middle"),
    ]
    cursor = bar_x
    for key, color in (("yes", TEAL), ("no", RED), ("uncertain", ORANGE)):
        width = bar_w * counts[key] / total
        parts.append(rect(cursor, bar_y, width, bar_h, fill=color))
        if width > 46:
            parts.append(
                text(
                    cursor + width / 2,
                    bar_y + 46,
                    counts[key],
                    size=22,
                    weight=700,
                    fill="#FFFFFF",
                    anchor="middle",
                )
            )
        cursor += width
    legend_y = bar_y + 128
    for index, (label, key, color) in enumerate(
        (("visible", "yes", TEAL), ("not visible", "no", RED), ("uncertain", "uncertain", ORANGE))
    ):
        y = legend_y + index * 54
        parts.extend(
            [
                rect(panel_x + 48, y - 20, 24, 24, fill=color, radius=3),
                text(panel_x + 86, y, f"{counts[key]} {label}", size=20),
            ]
        )
    parts.extend(
        [
            line(panel_x + 32, panel_y + 520, panel_x + panel_w - 32, panel_y + 520),
            text(panel_x + panel_w / 2, panel_y + 575, "Gate failed", size=27, weight=700, fill=RED, anchor="middle"),
            text(panel_x + panel_w / 2, panel_y + 614, "Detector branch stopped", size=20, anchor="middle"),
            text(panel_x + panel_w / 2, panel_y + 649, "No detector result claimed", size=18, fill=MUTED, anchor="middle"),
        ]
    )
    return parts


def build_svg() -> str:
    benchmark = json.loads(BENCHMARK.read_text())
    screen = json.loads(SCREEN.read_text())
    visibility = json.loads(VISIBILITY.read_text())
    body = representation_panel(benchmark) + fusion_panel(screen) + visibility_panel(visibility)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="875" viewBox="0 0 1600 875" role="img" aria-labelledby="title desc">
  <title id="title">Summary of the representation, causal fusion, and visibility results</title>
  <desc id="desc">Three panels show the negative localized representation comparison, the failed causal fusion gate, and the stopped visibility gate.</desc>
  <rect width="1600" height="875" fill="#FFFFFF"/>
  {''.join(body)}
</svg>
"""


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    svg_path = PAPER / "fig_publication_results.svg"
    png_path = PAPER / "fig_publication_results.png"
    svg_path.write_text(build_svg())
    subprocess.run(
        ["rsvg-convert", "-w", "2200", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    print(f"PASS: wrote {svg_path} and {png_path}")


if __name__ == "__main__":
    main()
