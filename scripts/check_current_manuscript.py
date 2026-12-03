#!/usr/bin/env python3
"""Validate the current HAR manuscript's evidence and presentation boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"
MANUSCRIPT = PAPER / "current_manuscript.md"
EVIDENCE = PAPER / "current_evidence_manifest.json"
DOCX = PAPER / "current_manuscript.docx"
PDF = PAPER / "current_manuscript.pdf"
RECEIPT = PAPER / "current_build_receipt.json"

REQUIRED_SECTIONS = [
    "## Abstract",
    "## 1. Introduction",
    "## 2. Related Work and Platform Context",
    "## 3. Evidence Layers and Experimental Questions",
    "## 4. Data and Protocol",
    "## 5. Historical Trimmed-Clip Evidence",
    "## 6. Current Causal Results",
    "## 7. Negative-Result Analysis",
    "## 8. Completed True-S3 HPC Experiment",
    "## 9. Reproducibility and Provenance",
    "## 10. Limitations",
    "## 11. Conclusion",
    "## References",
]

FIGURES = [
    "fig_current_architecture",
    "fig_protocol_boundary",
    "fig_negative_result",
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def validate() -> list[str]:
    errors: list[str] = []
    if not MANUSCRIPT.is_file():
        return [f"missing manuscript: {MANUSCRIPT}"]
    if not EVIDENCE.is_file():
        return [f"missing evidence manifest: {EVIDENCE}"]

    text = MANUSCRIPT.read_text()
    evidence = json.loads(EVIDENCE.read_text())

    for section in REQUIRED_SECTIONS:
        if section not in text:
            errors.append(f"missing required section: {section}")

    if re.search(r"\bphase\s*\d+|\bphase\b", text, flags=re.IGNORECASE):
        errors.append("manuscript uses numbered-stage terminology")
    if "\\" in text:
        errors.append("manuscript contains raw LaTeX escape characters")

    normalized_text = " ".join(text.split())
    required_boundary_phrases = [
        "clean negative result",
        "No object-detector improvement",
        "protected-final result is claimed",
        "completed fit-only joint+bone+velocity true-S3 retrain",
        "failed the baseline gate for all three seeds",
        "restored immutable report verifies",
        "exact missing-appearance fallback",
    ]
    for phrase in required_boundary_phrases:
        if phrase not in normalized_text:
            errors.append(f"missing evidence-boundary phrase: {phrase}")

    if evidence.get("evidence_policy", {}).get("protected_final_data_used") is not False:
        errors.append("evidence manifest does not declare protected-final exclusion")
    if evidence.get("evidence_policy", {}).get("detector_result_claimed") is not False:
        errors.append("evidence manifest permits a detector claim")
    if evidence.get("evidence_policy", {}).get("true_s3_result_claimed") is not True:
        errors.append("evidence manifest omits the completed true-S3 result")
    if evidence.get("evidence_policy", {}).get("latest_screen_primary_report_present") is not True:
        errors.append("restored screen report is not represented honestly")

    for claim in evidence.get("claims", []):
        for source in claim.get("sources", []):
            if not (ROOT / source).exists():
                errors.append(f"claim {claim.get('id')} references missing source: {source}")

    for figure in FIGURES:
        for suffix in (".svg", ".png"):
            path = PAPER / f"{figure}{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing generated figure: {path}")
        if f"]({figure}.svg)" not in text:
            errors.append(f"manuscript does not reference figure source: {figure}.svg")

    metric_strings = [
        "0.5149",
        "0.4052",
        "−0.1096",
        "81 yes, 15 no",
        "19.0",
        "7.2",
        "6.7",
        "4.4",
        "+0.006680",
        "0.055129",
        "0.000885",
        "0.008463",
    ]
    for metric in metric_strings:
        if metric not in text:
            errors.append(f"expected evidence value absent from manuscript: {metric}")

    reference_numbers = {
        int(value) for value in re.findall(r"^\[(\d+)\]", text, flags=re.MULTILINE)
    }
    if reference_numbers != set(range(1, 7)):
        errors.append(f"references are incomplete or non-contiguous: {sorted(reference_numbers)}")

    for required_output in (DOCX,):
        if not required_output.is_file() or required_output.stat().st_size == 0:
            errors.append(f"missing rendered manuscript artifact: {required_output}")

    return errors


def write_receipt(page_count: int | None) -> None:
    artifacts = [
        MANUSCRIPT,
        EVIDENCE,
        DOCX,
        PDF,
        *[
            PAPER / f"{name}{suffix}"
            for name in FIGURES
            for suffix in (".svg", ".png")
        ],
    ]
    missing = [str(path) for path in artifacts if not path.is_file()]
    if missing:
        raise SystemExit("cannot write receipt; missing artifacts: " + ", ".join(missing))
    receipt = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_format": "markdown",
        "rendered_formats": [
            "docx",
            "pdf"
        ],
        "page_count": page_count,
        "protected_final_data_used": False,
        "true_s3_result_claimed": True,
        "detector_result_claimed": False,
        "latest_screen_primary_report_present": True,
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
    args = parser.parse_args()
    errors = validate()
    if errors:
        for error in errors:
            print("FAIL:", error)
        raise SystemExit(1)
    print("PASS: manuscript structure, evidence boundaries, sources, figures, and DOCX")
    if args.write_receipt:
        write_receipt(args.page_count)


if __name__ == "__main__":
    main()
