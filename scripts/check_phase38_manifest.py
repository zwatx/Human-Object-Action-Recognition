#!/usr/bin/env python3
"""Validate the portable Phase 38 gated target-action decision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from har.evidence import (
    EvidenceError,
    confined_path,
    sha256_file,
    validate_artifact_records,
)
from har.target_visibility import visibility_review_id
from phase38_target_diagnostics import build_diagnostics

# Participant crops and their contact sheet are kept out of git. They are
# hash-checked whenever present; a fresh clone still validates every other
# record and every crop's metadata.
PARTICIPANT_MEDIA = "docs/phase38_visibility_audit/visibility_contact_sheet.jpg"


def participant_media_present(root: Path) -> bool:
    return (root / PARTICIPANT_MEDIA).is_file()


def validate_manifest(
    root: Path, manifest: dict, *, require_participant_media: bool = True
) -> dict[str, object]:
    if (
        manifest.get("artifact_version") != 1
        or manifest.get("phase") != 38
        or manifest.get("status") != "complete_not_promoted"
        or manifest.get("decision") != "stop_before_target_fusion_screen"
    ):
        raise EvidenceError("Phase 38 identity or decision drifted")
    protocol = manifest.get("protocol", {})
    if protocol.get("target_class_ids") != [2, 3, 8, 9] or any(
        protocol.get(name) is not False
        for name in (
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
        )
    ):
        raise EvidenceError("Phase 38 split or protected-final contract drifted")
    benchmarks = manifest.get("benchmarks", {})
    if set(benchmarks) != {
        "b0_target_contract",
        "b1_causal_visibility",
        "b2_frozen_feature_probe",
        "b3_target_fusion",
        "b4_runtime_contract",
    }:
        raise EvidenceError("Phase 38 benchmark set drifted")
    b0 = benchmarks["b0_target_contract"]
    b1 = benchmarks["b1_causal_visibility"]
    b2 = benchmarks["b2_frozen_feature_probe"]
    b3 = benchmarks["b3_target_fusion"]
    b4 = benchmarks["b4_runtime_contract"]
    if (
        b0.get("status") != "passed"
        or b0.get("take_pair_segments") != {"fit": 516, "calibration": 65, "selection": 83}
        or b0.get("put_down_pair_segments") != {"fit": 448, "calibration": 54, "selection": 78}
        or b0.get("source_linkage_issues") != 0
    ):
        raise EvidenceError("Phase 38 B0 support decision drifted")
    if (
        b1.get("status") != "media_rendered_visibility_not_evaluated"
        or b1.get("selected_total") != 100
        or b1.get("selected_per_class") != 25
        or b1.get("future_frame_violations") != 0
        or b1.get("rendered_crops") != 100
        or b1.get("source_recordings") != 25
        or b1.get("blocker") != "human object-identifiability annotations are pending"
    ):
        raise EvidenceError("Phase 38 B1 audit state drifted")
    expected_delta = b2.get("ordered_target_macro_f1") - b2.get(
        "strongest_control_target_macro_f1"
    )
    if (
        b2.get("decision") != "stop_before_target_fusion_screen"
        or abs(expected_delta - b2.get("ordered_minus_strongest_control")) > 1e-12
        or b2.get("p13_evidence_delta") >= 0
        or b2.get("p14_evidence_delta") >= 0
    ):
        raise EvidenceError("Phase 38 B2 gate decision drifted")
    if (
        b3.get("status") != "stopped_by_b2_prerequisite"
        or b3.get("registered_run_created") is not False
        or b3.get("implementation_smoke_benchmark_eligible") is not False
        or b4.get("benchmark_eligible") is not False
        or b4.get("missing_rgb_exact_skeleton") is not True
    ):
        raise EvidenceError("Phase 38 B3/B4 smoke labeling drifted")
    declared = manifest.get("portable_inputs", [])
    checked = (
        declared
        if require_participant_media
        else [row for row in declared if row.get("path") != PARTICIPANT_MEDIA]
    )
    validated = validate_artifact_records(root, checked)
    if (
        len(declared) != 9
        or sum(row.get("path") == PARTICIPANT_MEDIA for row in declared) != 1
        or len(validated) != len(checked)
    ):
        raise EvidenceError("Phase 38 portable input set drifted")
    sources = {path.relative_to(root).as_posix(): json.loads(path.read_text()) for path in validated if path.suffix == ".json"}
    contract = sources["docs/phase38_target_contract.json"]
    contract_gate = contract.get("gate", {})
    if (
        contract_gate.get("decision") != b0["decision"]
        or contract_gate.get("observed_pair_segments", {}).get("take") != b0["take_pair_segments"]
        or contract_gate.get("observed_pair_segments", {}).get("put_down") != b0["put_down_pair_segments"]
        or len(contract_gate.get("source_linkage_issues", [])) != b0["source_linkage_issues"]
    ):
        raise EvidenceError("Phase 38 B0 summary drifted from its receipt")
    visibility = sources["docs/phase38_visibility_audit/visibility_audit_manifest.json"]
    future_violations = sum(
        sample.get("causal_frames", {}).get("no_future_frame") is not True
        for sample in visibility.get("samples", [])
    )
    selected = visibility.get("sample_counts", {})
    if (
        visibility.get("packet_gate", {}).get("passed") is not True
        or visibility.get("visibility_gate", {}).get("status") != "not_evaluated"
        or selected.get("selected_total") != b1["selected_total"]
        or set(selected.get("selected_by_class", {}).values()) != {b1["selected_per_class"]}
        or future_violations != b1["future_frame_violations"]
    ):
        raise EvidenceError("Phase 38 B1 summary drifted from its receipt")
    media_path = root / "docs/phase38_visibility_audit/visibility_review_media.json"
    media = sources["docs/phase38_visibility_audit/visibility_review_media.json"]
    canonical_visibility = json.dumps(
        visibility, sort_keys=True, separators=(",", ":")
    ).encode()
    expected_ids = [sample.get("sample_id") for sample in visibility.get("samples", [])]
    crops = media.get("crops")
    required_videos = visibility.get("visual_review", {}).get(
        "required_source_videos", []
    )
    if (
        media.get("artifact_version") != 1
        or media.get("kind") != "phase38_target_visibility_review_media"
        or media.get("audit_manifest_sha256")
        != hashlib.sha256(canonical_visibility).hexdigest()
        or media.get("labels_blinded_in_images") is not True
        or media.get("raw_future_frames_written") is not False
        or not isinstance(crops, list)
        or [crop.get("sample_id") for crop in crops] != expected_ids
        or len(crops) != b1["rendered_crops"]
        or len(required_videos) != b1["source_recordings"]
    ):
        raise EvidenceError("Phase 38 B1 rendered-media contract drifted")
    media_root = media_path.parent.resolve()
    samples_by_id = {
        sample["sample_id"]: sample for sample in visibility.get("samples", [])
    }
    expected_review_ids = [visibility_review_id(sample_id) for sample_id in expected_ids]
    for crop in crops:
        sample = samples_by_id[crop["sample_id"]]
        expected_review_id = visibility_review_id(crop["sample_id"])
        expected_path = f"crops/{expected_review_id}.jpg"
        if require_participant_media:
            crop_path = confined_path(
                root,
                media_path.parent.relative_to(root) / str(crop.get("path", "")),
                kind="file",
            )
            if media_root not in crop_path.parents or crop.get(
                "sha256"
            ) != sha256_file(crop_path):
                raise EvidenceError(
                    f"Phase 38 B1 crop evidence drifted: {crop.get('sample_id')}"
                )
        if (
            crop.get("review_id") != expected_review_id
            or crop.get("path") != expected_path
            or crop.get("source_video_sha256")
            != sample.get("source", {}).get("video", {}).get("sha256")
            or crop.get("no_future_frame") is not True
            or crop.get("decode_stop_seconds", float("inf"))
            > sample.get("update_rgb_time_seconds", float("-inf")) + 1e-9
        ):
            raise EvidenceError(
                f"Phase 38 B1 crop evidence drifted: {crop.get('sample_id')}"
            )
    contact = media.get("contact_sheet", {})
    if contact.get("path") != "visibility_contact_sheet.jpg":
        raise EvidenceError("Phase 38 B1 contact-sheet evidence drifted")
    if require_participant_media:
        contact_path = confined_path(
            root,
            media_path.parent.relative_to(root) / str(contact.get("path", "")),
            kind="file",
        )
        if (
            media_root != contact_path.parent
            or contact.get("sha256") != sha256_file(contact_path)
        ):
            raise EvidenceError("Phase 38 B1 contact-sheet evidence drifted")
    annotation_review = media.get("annotation_review", {})
    annotation_path = confined_path(
        root,
        media_path.parent.relative_to(root)
        / str(annotation_review.get("path", "")),
        kind="file",
    )
    annotation_page = annotation_path.read_text()
    class_labels = visibility.get("selection_policy", {}).get(
        "target_class_labels", {}
    ).values()
    if (
        media_root != annotation_path.parent
        or annotation_review.get("path") != "visibility_annotation_review.html"
        or annotation_review.get("sha256") != sha256_file(annotation_path)
        or media.get("audit_manifest_sha256") not in annotation_page
        or any(review_id not in annotation_page for review_id in expected_review_ids)
        or any(sample_id in annotation_page for sample_id in expected_ids)
        or any(label in annotation_page for label in class_labels)
    ):
        raise EvidenceError("Phase 38 B1 blinded annotation workflow drifted")
    probe = sources["docs/phase38_target_probe_manifest.json"]
    probe_gate = probe.get("gate", {})
    if any(
        abs(probe_gate.get(source_name) - b2.get(summary_name)) > 1e-12
        for source_name, summary_name in (
            ("ordered_target_macro_f1", "ordered_target_macro_f1"),
            ("strongest_control_target_macro_f1", "strongest_control_target_macro_f1"),
            ("ordered_minus_strongest_control", "ordered_minus_strongest_control"),
        )
    ) or any(
        abs(probe_gate.get("by_subject", {}).get(subject, {}).get("evidence_vs_strongest_control") - b2.get(summary_name)) > 1e-12
        for subject, summary_name in (("P13", "p13_evidence_delta"), ("P14", "p14_evidence_delta"))
    ):
        raise EvidenceError("Phase 38 B2 summary drifted from its receipt")
    if (
        probe_gate.get("decision") != b2["decision"]
        or probe_gate.get("strongest_supported_control") != b2["strongest_control"]
    ):
        raise EvidenceError("Phase 38 B2 control decision drifted from its receipt")
    prediction_path = root / "docs/phase38_target_probe_predictions.npz"
    with np.load(prediction_path, allow_pickle=False) as artifact:
        prediction_arrays = {
            name: np.asarray(artifact[name]) for name in artifact.files
        }
    expected_diagnostics = build_diagnostics(
        probe,
        prediction_arrays,
        visibility,
        input_sha256={
            "probe_manifest": sha256_file(
                root / "docs/phase38_target_probe_manifest.json"
            ),
            "predictions": sha256_file(prediction_path),
            "visibility_manifest": sha256_file(
                root
                / "docs/phase38_visibility_audit/visibility_audit_manifest.json"
            ),
        },
    )
    if (
        sources["docs/phase38_target_diagnostics.json"] != expected_diagnostics
        or expected_diagnostics.get("scientific_status")
        != "descriptive_only_not_promotion_evidence"
        or expected_diagnostics.get("decision_unchanged") != b2["decision"]
    ):
        raise EvidenceError("Phase 38 post-hoc diagnostics drifted")
    smoke = sources["docs/phase38_smoke_receipt.json"]
    smoke_b3, smoke_b4 = smoke.get("b3_target_fusion", {}), smoke.get("b4_runtime", {})
    if (
        smoke.get("scientific_status") != "implementation_only_not_benchmark_evidence"
        or smoke_b3.get("status") != "smoke_passed"
        or smoke_b3.get("benchmark_eligible") is not b3["implementation_smoke_benchmark_eligible"]
        or smoke_b4.get("status") != "smoke_passed"
        or smoke_b4.get("benchmark_eligible") is not b4["benchmark_eligible"]
        or smoke_b4.get("corrected_causal_rgb_contract") is not b4["corrected_causal_rgb_contract"]
        or smoke_b4.get("missing_rgb_exact_skeleton") is not b4["missing_rgb_exact_skeleton"]
        or abs(smoke_b4.get("p95_ms_per_update_cpu") - b4["p95_ms_per_update_cpu"]) > 1e-12
        or abs(smoke_b4.get("cache_megabytes_per_second") - b4["cache_megabytes_per_second"]) > 1e-12
    ):
        raise EvidenceError("Phase 38 B3/B4 summary drifted from its receipt")
    return {
        "decision": manifest["decision"],
        "portable_inputs": len(validated),
        "participant_media": (
            "validated" if require_participant_media else "not_in_checkout"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = json.loads((root / "docs/phase38_results_manifest.json").read_text())
    print(json.dumps(validate_manifest(root, manifest), indent=2))
    print("PASS: Phase 38 stops before target fusion")


if __name__ == "__main__":
    main()
