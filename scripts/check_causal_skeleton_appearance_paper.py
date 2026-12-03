#!/usr/bin/env python3
"""Validate the publication manuscript against its machine-readable evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"
MANUSCRIPT = PAPER / "causal_skeleton_appearance_paper.md"
DOCX = PAPER / "causal_skeleton_appearance_paper.docx"
PDF = PAPER / "causal_skeleton_appearance_paper.pdf"
SCREEN = PAPER / "appearance_skeleton_screen_report.json"
BENCHMARK = ROOT / "docs" / "target_action_benchmark" / "benchmark.json"
TARGET_CONTRACT = ROOT / "docs" / "phase38_target_contract.json"
VISIBILITY = (
    ROOT
    / "docs"
    / "phase38_visibility_audit"
    / "visibility_context_repair_gate.json"
)
HISTORICAL = PAPER / "tables.md"
RECEIPT = PAPER / "causal_skeleton_appearance_build_receipt.json"

REQUIRED_SECTIONS = [
    "## Abstract",
    "## 1. Introduction",
    "## 2. Related Work",
    "## 3. Data and Evidence Protocol",
    "## 4. Method",
    "## 5. Results",
    "## 6. Discussion",
    "## 7. Limitations",
    "## 8. Reproducibility and Data Availability",
    "## 9. Conclusion",
    "## References",
]

FIGURES = [
    "fig_protocol_boundary",
    "fig_current_architecture",
    "fig_publication_results",
]

CONDITION_EXPECTATIONS = {
    "skeleton_only": {
        "target_macro_f1": (0.5418259928305763, 0.0),
        "global_macro_f1": (0.4621075307814969, 0.0),
        "f1_at_50": (0.6212534059945504, 0.0),
        "edit": (65.62021396237292, 0.0),
        "background_false_positive_rate": (0.4150537634408602, 0.0),
    },
    "appearance_only": {
        "target_macro_f1": (0.1150223522999802, 0.00013021604478203786),
        "global_macro_f1": (0.13092537967678616, 0.00004451653149466852),
        "f1_at_50": (0.13631522896698617, 0.0),
        "edit": (32.79129290780389, 0.0),
        "background_false_positive_rate": (0.9849462365591398, 0.0),
    },
    "fused": {
        "target_macro_f1": (0.5485059983136713, 0.0),
        "global_macro_f1": (0.47366281608778144, 0.0),
        "f1_at_50": (0.6236263736263736, 0.0),
        "edit": (66.02933498822857, 0.0),
        "background_false_positive_rate": (0.410752688172043, 0.0),
    },
    "within_recording_appearance_shuffle": {
        "target_macro_f1": (0.5530703927259024, 0.002655468982935878),
        "global_macro_f1": (0.47460657076340645, 0.000694099815281592),
        "f1_at_50": (0.6213521765886455, 0.0010613169371124428),
        "edit": (66.36491444897081, 0.0928415395669554),
        "background_false_positive_rate": (0.414336917562724, 0.0010137731629914599),
    },
    "wrong_object": {
        "target_macro_f1": (0.5507980656588973, 0.0),
        "global_macro_f1": (0.47415070846891477, 0.0),
        "f1_at_50": (0.6202185792349727, 0.0),
        "edit": (65.73892752474642, 0.0),
        "background_false_positive_rate": (0.410752688172043, 0.0),
    },
    "forced_missing": {
        "target_macro_f1": (0.5418259928305763, 0.0),
        "global_macro_f1": (0.4621075307814969, 0.0),
        "f1_at_50": (0.6212534059945504, 0.0),
        "edit": (65.62021396237292, 0.0),
        "background_false_positive_rate": (0.4150537634408602, 0.0),
    },
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def close(actual: float, expected: float, *, tolerance: float = 5e-10) -> bool:
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance)


def validate_condition_metrics(screen: dict, errors: list[str]) -> None:
    seed_reports = screen.get("seeds", [])
    if [row.get("seed") for row in seed_reports] != [0, 1, 2]:
        errors.append("primary screen does not contain exactly seeds 0, 1, and 2")
        return
    for condition, metrics in CONDITION_EXPECTATIONS.items():
        for metric, (expected_mean, expected_sd) in metrics.items():
            values = [
                row["reports"][condition][metric]
                for row in seed_reports
            ]
            actual_mean = statistics.mean(values)
            actual_sd = statistics.pstdev(values)
            if not close(actual_mean, expected_mean):
                errors.append(
                    f"{condition}.{metric} mean drifted: "
                    f"{actual_mean} != {expected_mean}"
                )
            if not close(actual_sd, expected_sd):
                errors.append(
                    f"{condition}.{metric} population SD drifted: "
                    f"{actual_sd} != {expected_sd}"
                )


def validate() -> list[str]:
    errors: list[str] = []
    required_files = [
        MANUSCRIPT,
        SCREEN,
        BENCHMARK,
        TARGET_CONTRACT,
        VISIBILITY,
        HISTORICAL,
        DOCX,
        PDF,
    ]
    for path in required_files:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing required artifact: {path.relative_to(ROOT)}")
    if errors:
        return errors

    text = MANUSCRIPT.read_text()
    screen = json.loads(SCREEN.read_text())
    benchmark = json.loads(BENCHMARK.read_text())
    target = json.loads(TARGET_CONTRACT.read_text())
    visibility = json.loads(VISIBILITY.read_text())
    historical = HISTORICAL.read_text()

    for section in REQUIRED_SECTIONS:
        if section not in text:
            errors.append(f"missing required section: {section}")
    for phrase in (
        "Protected-final subjects remain sealed",
        "P13/P14 are calibration evidence",
        "No detector result is reported",
        "exact element-wise equality",
        "0.5149",
        "[0.4487, 0.5795]",
        "0.4052",
        "[-0.1910, -0.0268]",
        "0.541826",
        "0.548506",
        "+0.006680",
        "0.553070 ± 0.002655",
        "0.550798",
        "0.115022 ± 0.000130",
        "81 of 100",
        "15 not visible",
        "4 uncertain",
    ):
        if phrase not in text:
            errors.append(f"manuscript omits required evidence phrase: {phrase}")

    for forbidden in (
        r"\bHPC\b",
        r"\bBlackwell\b",
        r"\bGoogle Drive\b",
        r"submission checklist",
        r"Working manuscript",
        r"\bphase\s+\d+",
    ):
        if re.search(forbidden, text, flags=re.IGNORECASE):
            errors.append(f"manuscript contains internal project wording: {forbidden}")
    if re.search(r"^https?://", text, flags=re.MULTILINE):
        errors.append("manuscript contains a bare URL outside Markdown link syntax")

    reference_numbers = {
        int(value)
        for value in re.findall(r"^\[(\d+)\]", text, flags=re.MULTILINE)
    }
    if reference_numbers != set(range(1, 16)):
        errors.append(
            "references are incomplete or non-contiguous: "
            f"{sorted(reference_numbers)}"
        )

    for figure in FIGURES:
        if f"]({figure}.svg)" not in text:
            errors.append(f"manuscript does not reference {figure}.svg")
        for suffix in (".svg", ".png"):
            path = PAPER / f"{figure}{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing generated figure: {path.relative_to(ROOT)}")

    protocol = screen.get("protocol", {})
    report_input = screen.get("input", {})
    if screen.get("acceptance_passed_all_seeds") is not False:
        errors.append("primary screen no longer records a negative gate decision")
    if protocol.get("fit_subjects") != [
        "P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12"
    ]:
        errors.append("primary screen fit subjects drifted")
    if protocol.get("evaluation_subjects") != ["P13", "P14"]:
        errors.append("primary screen evaluation subjects drifted")
    if protocol.get("evaluation_used_for_training_or_selection") is not False:
        errors.append("primary screen permits evaluation feedback")
    if (
        report_input.get("rows"),
        report_input.get("class_count"),
        report_input.get("appearance_dimensions"),
        report_input.get("cadence_seconds"),
    ) != (20246, 14, 64, 0.5):
        errors.append("primary screen input shape or cadence drifted")
    if any(row["acceptance"]["passed"] is not False for row in screen["seeds"]):
        errors.append("one or more fusion seeds unexpectedly passed")
    if any(
        row["acceptance"]["checks"]["exact_missing_fallback"] is not True
        for row in screen["seeds"]
    ):
        errors.append("exact missing-appearance fallback no longer passes")
    validate_condition_metrics(screen, errors)

    first_acceptance = screen["seeds"][0]["acceptance"]
    expected_subject_deltas = {
        "P13": -0.007183393070489874,
        "P14": 0.00782062114726434,
    }
    for subject, expected in expected_subject_deltas.items():
        actual = first_acceptance["deltas"]["per_subject_target_macro_f1"][subject]
        if not close(actual, expected):
            errors.append(f"{subject} fusion delta drifted: {actual} != {expected}")

    metrics = benchmark.get("metrics", {})
    intervals = benchmark.get("uncertainty", {})
    if not close(metrics["localized_cls"]["macro_f1"], 0.5148579708924536):
        errors.append("localized-CLS representation metric drifted")
    if not close(metrics["ordered"]["macro_f1"], 0.4052373525529892):
        errors.append("ordered representation metric drifted")
    if (
        intervals.get("resamples"),
        intervals.get("runs"),
    ) != (5000, 111):
        errors.append("representation bootstrap contract drifted")
    paired = intervals["ordered_minus_condition_macro_f1_intervals"]["localized_cls"]
    if not (
        close(paired["low"], -0.19100396649593496)
        and close(paired["high"], -0.026805711697248977)
    ):
        errors.append("ordered-minus-CLS paired interval drifted")

    support = target.get("support", {}).get("by_role", {})
    if target.get("scope", {}).get("protected_final_arrays_opened") is not False:
        errors.append("target contract does not preserve protected-final arrays")
    if target.get("scope", {}).get("protected_final_media_opened") is not False:
        errors.append("target contract does not preserve protected-final media")
    if support.get("fit", {}).get("classes") != {
        "2": 254, "3": 249, "8": 262, "9": 199
    }:
        errors.append("fit target support drifted")
    if support.get("calibration", {}).get("classes") != {
        "2": 33, "3": 32, "8": 32, "9": 22
    }:
        errors.append("calibration target support drifted")

    gate = visibility.get("visibility_gate", {})
    if gate.get("passed") is not False or gate.get("status") != "failed":
        errors.append("visibility gate no longer records a failed prerequisite")
    if gate.get("final_decision_counts") != {
        "yes": 81, "no": 15, "uncertain": 4, "pending": 0
    }:
        errors.append("visibility decision counts drifted")

    for historical_fragment in (
        "76.6 ± 1.5",
        "83.3 ± 0.1",
        "50.9 ± 2.4",
        "63.0 ± 2.0",
        "66.9 ± 1.4",
        "19.0 ± 1.9",
        "7.2 ± 0.6",
    ):
        if historical_fragment not in historical:
            errors.append(
                f"historical source table omits value: {historical_fragment}"
            )

    return errors


def write_receipt(page_count: int) -> None:
    artifacts = [
        MANUSCRIPT,
        DOCX,
        PDF,
        SCREEN,
        BENCHMARK,
        TARGET_CONTRACT,
        VISIBILITY,
        HISTORICAL,
        ROOT / "scripts" / "make_publication_results_figure.py",
        ROOT / "scripts" / "build_causal_skeleton_appearance_paper.py",
        ROOT / "scripts" / "check_causal_skeleton_appearance_paper.py",
        *[
            PAPER / f"{name}{suffix}"
            for name in FIGURES
            for suffix in (".svg", ".png")
        ],
    ]
    receipt = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "paper_title": (
            "From Trimmed Clips to Causal Streams: Evidence-Gated "
            "Skeleton-Appearance Fusion for Industrial Action Recognition"
        ),
        "source_format": "markdown",
        "rendered_formats": ["docx", "pdf"],
        "page_count": page_count,
        "causal_results_are_calibration_only": True,
        "protected_final_data_used": False,
        "detector_result_claimed": False,
        "acceptance_passed_all_seeds": False,
        "artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in artifacts
        ],
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PASS: wrote {RECEIPT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-receipt", action="store_true")
    parser.add_argument("--page-count", type=int)
    arguments = parser.parse_args()
    errors = validate()
    if errors:
        for error in errors:
            print("FAIL:", error)
        raise SystemExit(1)
    print(
        "PASS: manuscript structure, evidence values, controls, "
        "references, figures, DOCX, and PDF"
    )
    if arguments.write_receipt:
        if arguments.page_count is None or arguments.page_count < 1:
            raise SystemExit("--write-receipt requires a positive --page-count")
        write_receipt(arguments.page_count)


if __name__ == "__main__":
    main()
