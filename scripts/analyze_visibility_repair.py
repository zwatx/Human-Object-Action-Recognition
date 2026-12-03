#!/usr/bin/env python3
"""Summarize the completed causal-context visibility repair."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

from har.evidence import atomic_write_json, sha256_file
from har.target_visibility import visibility_context_review_id


DEFAULT_ROOT = Path("docs/phase38_visibility_audit")
DECISIONS = ("yes", "no", "uncertain")


def _summary(rows: Iterable[Mapping[str, object]]) -> dict:
    values = list(rows)
    counts = Counter(str(row["decision"]) for row in values)
    unresolved = counts["no"] + counts["uncertain"]
    return {
        "reviewed": len(values),
        "yes": counts["yes"],
        "no": counts["no"],
        "uncertain": counts["uncertain"],
        "unresolved": unresolved,
        "repair_yes_rate": counts["yes"] / len(values) if values else None,
    }


def _grouped(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)
    return {name: _summary(group) for name, group in sorted(groups.items())}


def build_analysis(
    manifest: Mapping[str, object],
    repair: Mapping[str, object],
    gate: Mapping[str, object],
) -> dict:
    reviews = repair.get("reviews")
    samples = manifest.get("samples")
    visibility = gate.get("visibility_gate")
    object_lane = gate.get("object_lane")
    if (
        repair.get("kind") != "target_visibility_context_repair"
        or repair.get("evidence_level") != "human_review_completed"
        or not isinstance(reviews, list)
        or not isinstance(samples, list)
        or not isinstance(visibility, Mapping)
        or not isinstance(object_lane, Mapping)
    ):
        raise ValueError("visibility repair evidence is incomplete")
    review_by_id = {str(row.get("review_id")): row for row in reviews}
    if len(review_by_id) != len(reviews):
        raise ValueError("visibility repair review IDs are duplicated")
    rows = []
    for sample in samples:
        review_id = visibility_context_review_id(str(sample["sample_id"]))
        review = review_by_id.get(review_id)
        if review is None:
            continue
        decision = review.get("object_identifiable")
        if (
            review.get("status") != "completed"
            or review.get("reviewer_type") != "human"
            or decision not in DECISIONS
        ):
            raise ValueError(f"incomplete repair review: {review_id}")
        rows.append(
            {
                "review_id": review_id,
                "sample_id": str(sample["sample_id"]),
                "recording": str(sample["recording"]),
                "subject": str(sample["subject"]),
                "role": str(sample["role"]),
                "class_id": int(sample["class_id"]),
                "class_label": str(sample["class_label"]),
                "decision": str(decision),
            }
        )
    if len(rows) != len(reviews):
        raise ValueError("visibility repair contains an unknown review ID")
    residual = [row for row in rows if row["decision"] != "yes"]
    by_class = _grouped(rows, "class_label")
    by_subject = _grouped(rows, "subject")
    component_residual = sum(
        row["decision"] != "yes" and "component" in row["class_label"]
        for row in rows
    )
    largest_subject = max(
        by_subject,
        key=lambda subject: (
            by_subject[subject]["unresolved"],
            subject,
        ),
    )
    return {
        "artifact_version": 1,
        "kind": "target_visibility_context_failure_analysis",
        "scientific_status": "descriptive_only",
        "strict_visibility_gate": {
            "status": visibility.get("status"),
            "passed": visibility.get("passed"),
            "final_decision_counts": visibility.get("final_decision_counts"),
        },
        "object_lane": {
            "status": object_lane.get("status"),
            "detector_run_authorized": object_lane.get("status") == "eligible",
        },
        "repair": _summary(rows),
        "by_class": by_class,
        "by_role": _grouped(rows, "role"),
        "by_subject": by_subject,
        "by_recording": _grouped(rows, "recording"),
        "residual": residual,
        "concentration": {
            "component_residual": component_residual,
            "component_share_of_residual": (
                component_residual / len(residual) if residual else None
            ),
            "largest_residual_subject": largest_subject,
            "largest_residual_subject_count": by_subject[largest_subject][
                "unresolved"
            ],
            "largest_residual_subject_share": (
                by_subject[largest_subject]["unresolved"] / len(residual)
                if residual
                else None
            ),
        },
        "conclusion": (
            "stop_detector_and_treat_visibility_as_a_dataset_limitation"
            if object_lane.get("status") == "stopped"
            else "detector_screen_authorized"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_ROOT / "visibility_audit_manifest.json",
    )
    parser.add_argument(
        "--repair",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair.json",
    )
    parser.add_argument(
        "--gate",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair_gate.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_failure_analysis.json",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    repair = json.loads(args.repair.read_text())
    gate = json.loads(args.gate.read_text())
    analysis = build_analysis(manifest, repair, gate)
    analysis["inputs"] = {
        "manifest_sha256": sha256_file(args.manifest),
        "repair_sha256": sha256_file(args.repair),
        "gate_sha256": sha256_file(args.gate),
    }
    atomic_write_json(args.out, analysis)
    print(
        f"wrote {args.out}: residual={len(analysis['residual'])} "
        f"object_lane={analysis['object_lane']['status']}"
    )


if __name__ == "__main__":
    main()
