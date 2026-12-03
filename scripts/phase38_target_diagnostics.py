#!/usr/bin/env python3
"""Build post-hoc, non-promotable diagnostics for the Phase 38 local evidence."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Mapping

import numpy as np

from har.evidence import atomic_write_json, sha256_file
from har.rgb import CROP_SIDE


ARTIFACT_VERSION = 1
TARGET_CLASS_IDS = (2, 3, 8, 9)


def _paired_breakdown(
    labels: np.ndarray, ordered: np.ndarray, control: np.ndarray
) -> dict[str, int | float]:
    labels = np.asarray(labels, dtype=np.int64)
    ordered = np.asarray(ordered, dtype=np.int64)
    control = np.asarray(control, dtype=np.int64)
    if labels.shape != ordered.shape or labels.shape != control.shape or labels.ndim != 1:
        raise ValueError("paired diagnostic arrays must be aligned vectors")
    ordered_correct = ordered == labels
    control_correct = control == labels
    ordered_only = int(np.count_nonzero(ordered_correct & ~control_correct))
    control_only = int(np.count_nonzero(~ordered_correct & control_correct))
    discordant = ordered_only + control_only
    if discordant:
        lower = min(ordered_only, control_only)
        tail = sum(math.comb(discordant, value) for value in range(lower + 1)) / (
            2**discordant
        )
        exact_p = min(1.0, 2.0 * tail)
    else:
        exact_p = 1.0
    return {
        "updates": int(len(labels)),
        "both_correct": int(np.count_nonzero(ordered_correct & control_correct)),
        "ordered_only_correct": ordered_only,
        "control_only_correct": control_only,
        "both_wrong": int(np.count_nonzero(~ordered_correct & ~control_correct)),
        "control_minus_ordered_correct": control_only - ordered_only,
        "exact_mcnemar_p": exact_p,
    }


def _confusion(labels: np.ndarray, predictions: np.ndarray) -> list[list[int]]:
    return [
        [
            int(np.count_nonzero((labels == actual) & (predictions == predicted)))
            for predicted in TARGET_CLASS_IDS
        ]
        for actual in TARGET_CLASS_IDS
    ]


def _crop_risk(manifest: Mapping[str, object]) -> dict[str, object]:
    rows = []
    for sample in manifest.get("samples", []):
        crop = sample["crop_localization"]
        video = sample["source"]["video"]["ffprobe"]
        width, height = int(video["width"]) // 2, int(video["height"])
        center_x, center_y = (float(value) for value in crop["center_norm"])
        edge_clamped = (
            center_x * width < CROP_SIDE / 2
            or center_x * width > width - CROP_SIDE / 2
            or center_y * height < CROP_SIDE / 2
            or center_y * height > height - CROP_SIDE / 2
        )
        delta_x, delta_y = (float(value) for value in crop["center_delta_norm"])
        rows.append(
            {
                "class_id": int(sample["class_id"]),
                "subject": str(sample["subject"]),
                "crop_source": str(crop["crop_source"]),
                "localization_valid": bool(crop["localization_valid"]),
                "edge_clamped": edge_clamped,
                "center_delta_norm": math.hypot(delta_x, delta_y),
            }
        )
    if not rows:
        raise ValueError("crop diagnostic requires visibility samples")

    def summary(selected: list[dict]) -> dict[str, int | float]:
        return {
            "samples": len(selected),
            "edge_clamped": sum(row["edge_clamped"] for row in selected),
            "edge_clamp_rate": float(
                sum(row["edge_clamped"] for row in selected) / len(selected)
            ),
        }

    deltas = np.asarray([row["center_delta_norm"] for row in rows], dtype=np.float64)
    return {
        **summary(rows),
        "localization_valid": sum(row["localization_valid"] for row in rows),
        "crop_source_counts": dict(sorted(Counter(row["crop_source"] for row in rows).items())),
        "center_delta_norm": {
            "p50": float(np.quantile(deltas, 0.50)),
            "p95": float(np.quantile(deltas, 0.95)),
            "max": float(np.max(deltas)),
        },
        "by_class": {
            str(class_id): summary(
                [row for row in rows if row["class_id"] == class_id]
            )
            for class_id in TARGET_CLASS_IDS
        },
        "by_subject": {
            subject: summary([row for row in rows if row["subject"] == subject])
            for subject in sorted({row["subject"] for row in rows})
        },
    }


def build_diagnostics(
    probe_manifest: Mapping[str, object],
    predictions: Mapping[str, np.ndarray],
    visibility_manifest: Mapping[str, object],
    *,
    input_sha256: Mapping[str, str],
) -> dict[str, object]:
    if (
        probe_manifest.get("experiment")
        != "phase38_target_action_frozen_feature_probe"
        or probe_manifest.get("target_class_ids") != list(TARGET_CLASS_IDS)
        or probe_manifest.get("gate", {}).get("decision")
        != "stop_before_target_fusion_screen"
    ):
        raise ValueError("Phase 38 probe contract drifted")
    required = {"labels", "recordings", "ordered", "localized_cls"}
    if not required.issubset(predictions):
        raise ValueError(f"prediction artifact is missing {sorted(required - set(predictions))}")
    labels = np.asarray(predictions["labels"], dtype=np.int64)
    ordered = np.asarray(predictions["ordered"], dtype=np.int64)
    control = np.asarray(predictions["localized_cls"], dtype=np.int64)
    recordings = np.asarray(predictions["recordings"], dtype="U16")
    if recordings.shape != labels.shape or not np.isin(labels, TARGET_CLASS_IDS).all():
        raise ValueError("prediction labels or recordings drifted")

    paired = {
        "overall": _paired_breakdown(labels, ordered, control),
        "by_subject": {},
        "by_class": {},
    }
    for subject in ("P13", "P14"):
        selected = np.char.startswith(recordings, subject)
        if not selected.any():
            raise ValueError(f"prediction artifact is missing {subject}")
        paired["by_subject"][subject] = _paired_breakdown(
            labels[selected], ordered[selected], control[selected]
        )
    for class_id in TARGET_CLASS_IDS:
        selected = labels == class_id
        paired["by_class"][str(class_id)] = _paired_breakdown(
            labels[selected], ordered[selected], control[selected]
        )

    crop_risk = _crop_risk(visibility_manifest)
    return {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "phase38_target_action_posthoc_diagnostics",
        "scientific_status": "descriptive_only_not_promotion_evidence",
        "decision_unchanged": "stop_before_target_fusion_screen",
        "protocol": {
            "selection_arrays_opened": False,
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
            "no_model_or_threshold_selected": True,
        },
        "inputs": dict(input_sha256),
        "paired_ordered_vs_localized_cls": paired,
        "confusion_matrices": {
            "class_order": list(TARGET_CLASS_IDS),
            "ordered": _confusion(labels, ordered),
            "localized_cls": _confusion(labels, control),
        },
        "sampled_crop_risk": crop_risk,
        "interpretation": (
            "The localized-CLS control wins more paired calibration updates than the "
            "ordered grid representation on both subjects. The sampled metadata has "
            f"{crop_risk['crop_source_counts'].get('fresh_detection', 0)} fresh "
            f"localizations out of {crop_risk['samples']} and a "
            f"{crop_risk['edge_clamp_rate']:.1%} edge-clamp rate, so fallback/reuse "
            "is not an automatic explanation for B2; human object-identifiability "
            "labels remain required before testing a detector."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe-manifest", default="docs/phase38_target_probe_manifest.json"
    )
    parser.add_argument(
        "--predictions", default="docs/phase38_target_probe_predictions.npz"
    )
    parser.add_argument(
        "--visibility-manifest",
        default="docs/phase38_visibility_audit/visibility_audit_manifest.json",
    )
    parser.add_argument("--out", default="docs/phase38_target_diagnostics.json")
    args = parser.parse_args()
    probe_path = Path(args.probe_manifest)
    prediction_path = Path(args.predictions)
    visibility_path = Path(args.visibility_manifest)
    probe = json.loads(probe_path.read_text())
    visibility = json.loads(visibility_path.read_text())
    with np.load(prediction_path, allow_pickle=False) as artifact:
        predictions = {name: np.asarray(artifact[name]) for name in artifact.files}
    report = build_diagnostics(
        probe,
        predictions,
        visibility,
        input_sha256={
            "probe_manifest": sha256_file(probe_path),
            "predictions": sha256_file(prediction_path),
            "visibility_manifest": sha256_file(visibility_path),
        },
    )
    atomic_write_json(Path(args.out), report)
    paired = report["paired_ordered_vs_localized_cls"]["overall"]
    print(
        "wrote post-hoc diagnostics: "
        f"control-only={paired['control_only_correct']} "
        f"ordered-only={paired['ordered_only_correct']} "
        f"edge-clamp={report['sampled_crop_risk']['edge_clamp_rate']:.1%}"
    )


if __name__ == "__main__":
    main()
