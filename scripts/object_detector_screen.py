#!/usr/bin/env python3
"""Run the gated two-object OWLv2 feasibility screen on blinded audit crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score, recall_score

from har.evidence import atomic_write_json, capture_run_environment, sha256_file
from har.target_visibility import (
    CONTEXT_RENDER_PROFILE,
    visibility_context_review_id,
    visibility_manifest_sha256,
    visibility_review_id,
)


MODEL_ID = "google/owlv2-base-patch16-ensemble"
MODEL_REVISION = "27d9485a27e88c5f0435d0ed8382dcb3b911ab46"
PROMPTS = ("screwdriver", "component")
TARGET_OBJECT = {2: "screwdriver", 3: "screwdriver", 8: "component", 9: "component"}


def choose_fit_threshold(scores, labels, predictions, minimum_coverage=0.80):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if not (scores.ndim == labels.ndim == predictions.ndim == 1):
        raise ValueError("detector fit arrays must be one-dimensional")
    if not (len(scores) == len(labels) == len(predictions)) or not len(scores):
        raise ValueError("detector fit arrays must be nonempty and aligned")
    candidates = np.unique(np.concatenate(([0.0], scores)))
    eligible = []
    for threshold in candidates:
        covered = scores >= threshold
        coverage = float(covered.mean())
        if coverage < minimum_coverage or not covered.any():
            continue
        macro = float(
            f1_score(
                labels[covered],
                predictions[covered],
                average="macro",
                zero_division=0,
            )
        )
        eligible.append((macro, coverage, -float(threshold), float(threshold)))
    if not eligible:
        return 0.0
    return max(eligible)[-1]


def evaluate_detector(rows, threshold):
    selected = [row for row in rows if row["role"] == "calibration"]
    if not selected:
        raise ValueError("detector screen has no calibration rows")
    scores = np.asarray([row["score"] for row in selected], dtype=np.float64)
    truth = np.asarray([row["truth"] for row in selected])
    predicted = np.asarray([row["prediction"] for row in selected])
    covered = scores >= threshold
    coverage = float(covered.mean())
    macro = (
        float(
            f1_score(
                truth[covered],
                predicted[covered],
                labels=list(PROMPTS),
                average="macro",
                zero_division=0,
            )
        )
        if covered.any()
        else 0.0
    )
    recalls = (
        recall_score(
            truth[covered], predicted[covered], labels=list(PROMPTS), average=None,
            zero_division=0,
        ).tolist()
        if covered.any()
        else [0.0, 0.0]
    )
    checks = {
        "calibration_macro_f1_at_least_0_65": macro >= 0.65,
        "each_object_recall_at_least_0_60": all(value >= 0.60 for value in recalls),
        "coverage_at_least_0_80": coverage >= 0.80,
    }
    return {
        "threshold": float(threshold),
        "calibration_macro_f1": macro,
        "calibration_recall": dict(zip(PROMPTS, recalls)),
        "calibration_coverage": coverage,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _device(value):
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(value)


def select_best_frame_detection(frame_predictions):
    if not frame_predictions:
        raise ValueError("detector frame predictions must be nonempty")
    for position, row in enumerate(frame_predictions):
        if row.get("context_position") != position:
            raise ValueError("detector frame predictions are out of order")
        if not isinstance(row.get("score"), (int, float)):
            raise ValueError("detector frame prediction score is invalid")
    return dict(
        max(
            frame_predictions,
            key=lambda row: (float(row["score"]), -int(row["context_position"])),
        )
    )


def _best_detection(result):
    scores = result["scores"].detach().cpu().numpy()
    labels = result.get("text_labels", result.get("labels"))
    labels = list(labels) if not torch.is_tensor(labels) else labels.cpu().tolist()
    if len(scores):
        index = int(np.argmax(scores))
        label = labels[index]
        if isinstance(label, (int, np.integer)):
            label = PROMPTS[int(label)]
        return {
            "prediction": str(label),
            "score": float(scores[index]),
            "box_xyxy": result["boxes"][index].detach().cpu().tolist(),
        }
    return {"prediction": PROMPTS[0], "score": 0.0, "box_xyxy": None}


def _predict_images(processor, model, images, device):
    text = [list(PROMPTS) for _ in images]
    inputs = processor(text=text, images=images, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=0.0,
        target_sizes=[image.size[::-1] for image in images],
        text_labels=text,
    )
    return [_best_detection(result) for result in results]


def _context_rows(manifest, context_media):
    if (
        context_media.get("kind") != "target_visibility_context_review_media"
        or context_media.get("audit_manifest_sha256")
        != visibility_manifest_sha256(manifest)
        or context_media.get("render_profile", {}).get("id")
        != CONTEXT_RENDER_PROFILE
    ):
        raise ValueError("detector context media identity drifted")
    rows = context_media.get("crops")
    if not isinstance(rows, list) or len(rows) != len(manifest["samples"]):
        raise ValueError("detector context media must cover the full audit")
    by_sample = {str(row.get("sample_id")): row for row in rows}
    if len(by_sample) != len(rows):
        raise ValueError("detector context media sample IDs must be unique")
    return by_sample


def _predict(manifest, media_root, device, context_media=None):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    ).to(device).eval()
    context_by_sample = (
        _context_rows(manifest, context_media)
        if context_media is not None
        else None
    )
    rows = []
    with torch.no_grad():
        for sample in manifest["samples"]:
            sample_id = str(sample["sample_id"])
            if context_by_sample is not None:
                media_row = context_by_sample.get(sample_id)
                review_id = visibility_context_review_id(sample_id)
                if (
                    not isinstance(media_row, dict)
                    or media_row.get("review_id") != review_id
                    or media_row.get("no_future_frame") is not True
                ):
                    raise ValueError(f"{sample_id}: detector context row drifted")
                frame_records = media_row.get("frame_records")
                if not isinstance(frame_records, list) or len(frame_records) != 4:
                    raise ValueError(f"{sample_id}: detector context frames drifted")
                images = []
                verified_frames = []
                for position, frame in enumerate(frame_records):
                    relative = Path(str(frame.get("path")))
                    if (
                        frame.get("position") != position
                        or relative.is_absolute()
                        or ".." in relative.parts
                    ):
                        raise ValueError(f"{sample_id}: detector frame path drifted")
                    path = media_root / relative
                    if not path.is_file() or sha256_file(path) != frame.get("sha256"):
                        raise ValueError(f"{sample_id}: detector frame hash drifted")
                    with Image.open(path) as source:
                        images.append(source.convert("RGB"))
                    verified_frames.append((frame, relative))
                predictions = _predict_images(
                    processor, model, images, device
                )
                frame_predictions = []
                for position, (prediction, verified) in enumerate(
                    zip(predictions, verified_frames, strict=True)
                ):
                    frame, relative = verified
                    frame_predictions.append(
                        {
                            **prediction,
                            "context_position": position,
                            "frame_index": int(frame["frame_index"]),
                            "upper_bound_seconds": float(
                                frame["upper_bound_seconds"]
                            ),
                            "path": relative.as_posix(),
                            "sha256": str(frame["sha256"]),
                        }
                    )
                selected = select_best_frame_detection(frame_predictions)
                evidence = {
                    "evidence_source": "causal_context_frames",
                    "selected_context_position": selected["context_position"],
                    "selected_frame_index": selected["frame_index"],
                    "selected_frame_upper_bound_seconds": selected[
                        "upper_bound_seconds"
                    ],
                    "selected_frame_path": selected["path"],
                    "selected_frame_sha256": selected["sha256"],
                    "frame_predictions": frame_predictions,
                }
            else:
                review_id = visibility_review_id(sample_id)
                crop = media_root / "crops" / f"{review_id}.jpg"
                if not crop.is_file():
                    raise ValueError(f"{sample_id}: detector crop is missing")
                with Image.open(crop) as source:
                    image = source.convert("RGB")
                selected = _predict_images(
                    processor, model, [image], device
                )[0]
                evidence = {
                    "evidence_source": "single_original_crop",
                    "crop_sha256": sha256_file(crop),
                }
            rows.append(
                {
                    "review_id": review_id,
                    "recording": sample["recording"],
                    "subject": sample["subject"],
                    "role": sample["role"],
                    "truth": TARGET_OBJECT[int(sample["class_id"])],
                    "prediction": selected["prediction"],
                    "score": selected["score"],
                    "box_xyxy": selected["box_xyxy"],
                    **evidence,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--visibility-gate", required=True)
    parser.add_argument("--media-root", required=True)
    parser.add_argument(
        "--context-media",
        help="causal context receipt to score all four trailing frames",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    gate_path = Path(args.visibility_gate)
    output = Path(args.out)
    gate = json.loads(gate_path.read_text())
    visibility = gate.get("visibility_gate", gate)
    if visibility.get("passed") is not True:
        atomic_write_json(
            output,
            {
                "artifact_version": 1,
                "kind": "object_detector_screen",
                "status": "stopped_visibility_not_passed",
                "passed": False,
                "visibility_gate_sha256": sha256_file(gate_path),
            },
        )
        print("object detector lane stopped: visibility gate did not pass")
        return
    manifest = json.loads(manifest_path.read_text())
    context_media_path = (
        Path(args.context_media) if args.context_media is not None else None
    )
    context_media = (
        json.loads(context_media_path.read_text())
        if context_media_path is not None
        else None
    )
    device = _device(args.device)
    rows = _predict(
        manifest,
        Path(args.media_root),
        device,
        context_media=context_media,
    )
    fit = [row for row in rows if row["role"] == "fit"]
    threshold = choose_fit_threshold(
        [row["score"] for row in fit],
        [row["truth"] for row in fit],
        [row["prediction"] for row in fit],
    )
    decision = evaluate_detector(rows, threshold)
    atomic_write_json(
        output,
        {
            "artifact_version": 1,
            "kind": "object_detector_screen",
            "status": "passed" if decision["passed"] else "failed",
            "passed": decision["passed"],
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
            "prompts": list(PROMPTS),
            "manifest_sha256": sha256_file(manifest_path),
            "visibility_gate_sha256": sha256_file(gate_path),
            "context_media_sha256": (
                sha256_file(context_media_path)
                if context_media_path is not None
                else None
            ),
            "decision": decision,
            "rows": rows,
            "environment": capture_run_environment(),
        },
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
