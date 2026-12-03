"""Reproducible, causal visibility-audit packets for the four target actions.

Phase 21 caches intentionally retain DINO features and localization metadata, not
reviewable pixels.  This module therefore creates an auditable sample manifest and
a self-contained metadata review sheet, while keeping the human visibility gate
separate until a reviewer records object-identifiability annotations.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .evidence import atomic_write_json, sha256_file
from .local_rgb import load_validated_artifact
from .prepare_data import S_TRAIN, S_VAL
from .rgb import CROP_FPS, CROP_SIDE, square_crop, view_crop


ARTIFACT_VERSION = 1
ANNOTATION_ARTIFACT_VERSION = 2
MANIFEST_KIND = "phase38_target_visibility_audit"
TARGET_CLASS_IDS = (2, 3, 8, 9)
TARGET_CLASS_LABELS = {
    2: "take_screwdriver",
    3: "put_down_screwdriver",
    8: "take_component",
    9: "put_down_component",
}
AUDIT_ROLES = ("fit", "calibration")
CROP_SOURCE_NAMES = {
    0: "unavailable",
    1: "fresh_detection",
    2: "reused_past_detection",
    3: "fixed_fallback",
}
ANNOTATION_DECISIONS = ("yes", "no", "uncertain")
ANNOTATION_REVIEWER_TYPE = "model_assisted"
HUMAN_QC_REVIEWER_TYPE = "human"
PENDING_EVIDENCE_LEVEL = "model_assisted_pending_human_qc"
COMPLETED_EVIDENCE_LEVEL = "model_assisted_with_human_qc"
DEFAULT_HUMAN_QC_SEED = 3801
DEFAULT_HUMAN_QC_YES_COUNT = 20
CONTEXT_RENDER_PROFILE = "causal_context_4x320_v1"
CONTEXT_CROP_SIDE = 320
CONTEXT_FRAME_LAGS = (5, 3, 1, 0)
CONTEXT_CANVAS_SIDE = CONTEXT_CROP_SIDE * 2
CONTEXT_REPAIR_LAYOUT = "original_plus_causal_context_v1"
CONTEXT_REPAIR_WIDTH = CONTEXT_CROP_SIDE * 3
CONTEXT_REPAIR_HEIGHT = CONTEXT_CROP_SIDE * 2
PROTECTED_FINAL_SUBJECTS = frozenset({"P02", "P05", "P06", "P07"})
DEVELOPMENT_RECORDINGS = frozenset(
    recording
    for recording in (*S_TRAIN, *S_VAL)
    if recording[:3] not in PROTECTED_FINAL_SUBJECTS
)


def _stable_rank(seed: int, class_id: int, row: Mapping[str, object]) -> str:
    value = f"{seed}|{class_id}|{row['recording']}|{row['cache_update_index']}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_sha256(value: Mapping[str, object]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def visibility_manifest_sha256(manifest: Mapping[str, object]) -> str:
    """Return the canonical digest used to bind review media to a manifest."""

    return _json_sha256(manifest)


def visibility_review_id(sample_id: str) -> str:
    """Return a stable opaque ID that does not expose the target class suffix."""

    digest = hashlib.sha256(
        f"phase38-visibility-review\0{sample_id}".encode("utf-8")
    ).hexdigest()
    return f"V-{digest[:12].upper()}"


def visibility_context_review_id(sample_id: str) -> str:
    """Return a blinded ID that cannot be confused with the original crop."""

    digest = hashlib.sha256(
        f"{CONTEXT_RENDER_PROFILE}\0{sample_id}".encode("utf-8")
    ).hexdigest()
    return f"R-{digest[:12].upper()}"


def _cache_contract(cache_root: Path, sequence_index_sha256: str) -> dict:
    path = cache_root / "cache_config.json"
    config = json.loads(path.read_text())
    if (
        config.get("artifact_version") != 1
        or config.get("source_sequence_index_sha256") != sequence_index_sha256
        or config.get("final_split_cached") is not False
        or config.get("protected_final_arrays_opened") is not False
        or config.get("protected_final_media_opened") is not False
    ):
        raise ValueError("Phase 21 cache configuration violates the protected-final contract")
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "cached_recordings": list(config.get("cached_recordings", [])),
        "final_split_cached": False,
        "protected_final_arrays_opened": False,
        "protected_final_media_opened": False,
    }


def _load_stream(stream_path: Path, expected_updates: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    with np.load(stream_path, allow_pickle=False) as values:
        required = {"ends", "gt", "bvh_frame_time_seconds", "bvh_decimation_step", "split"}
        missing = required - set(values.files)
        if missing:
            raise ValueError(f"{stream_path}: source stream is missing {sorted(missing)}")
        if str(np.asarray(values["split"]).item()) != "train":
            raise ValueError(f"{stream_path}: visibility audit refuses a non-train stream")
        ends = np.asarray(values["ends"], dtype=np.int64)
        gt = np.asarray(values["gt"], dtype=np.int64)
        frame_time = float(np.asarray(values["bvh_frame_time_seconds"]).item())
        decimation = int(np.asarray(values["bvh_decimation_step"]).item())
    if len(ends) != expected_updates or not np.isfinite(frame_time) or frame_time <= 0 or decimation < 1:
        raise ValueError(f"{stream_path}: source stream contract drifted")
    if np.any(ends < 0) or np.any(ends >= len(gt)):
        raise ValueError(f"{stream_path}: endpoint indices escape source labels")
    return ends, gt, frame_time, decimation


def collect_candidates(
    cache_root: Path,
    data_root: Path,
    entries: Iterable[Mapping[str, object]],
    sequence_index_sha256: str,
) -> tuple[list[dict], dict]:
    """Validate permitted Phase 21 caches and return target-class candidate rows."""

    candidates: list[dict] = []
    excluded_unavailable = Counter()
    checked_recordings = []
    for entry in entries:
        recording = str(entry["recording"])
        role = str(entry["role"])
        if role not in AUDIT_ROLES:
            continue
        subject = recording[:3]
        if subject in PROTECTED_FINAL_SUBJECTS:
            raise ValueError(f"{recording}: visibility audit refuses a protected-final subject")
        start, stop = int(entry["start"]), int(entry["stop"])
        stream_path = data_root / str(entry["stream"])
        cache_path = cache_root / f"{recording}.npz"
        sidecar_path = cache_path.with_suffix(".json")
        if not cache_path.is_file() or not sidecar_path.is_file() or not stream_path.is_file():
            raise ValueError(f"{recording}: required cache, sidecar, or source stream is missing")
        sidecar = json.loads(sidecar_path.read_text())
        expected_updates = stop - start
        ends, gt, frame_time, decimation = _load_stream(stream_path, expected_updates)
        source = sidecar.get("source", {})
        expected_source = {
            "sequence_index_sha256": sequence_index_sha256,
            "inhard_csv_sha256": source.get("inhard_csv_sha256"),
            "stream_sha256": sha256_file(stream_path),
            "bvh_frame_time_seconds": frame_time,
            "bvh_decimation_step": decimation,
        }
        if not isinstance(source.get("inhard_csv_sha256"), str):
            raise ValueError(f"{recording}: cache sidecar lacks CSV provenance")
        expected = {
            "recording": recording,
            "role": role,
            "sequence_slice": [start, stop],
            "ends": ends,
            "update_rgb_times": (ends.astype(np.float64) * decimation * frame_time),
            "encoder": sidecar.get("encoder"),
            "source": expected_source,
        }
        arrays, validated_sidecar = load_validated_artifact(cache_path, expected)
        if validated_sidecar.get("causal") is not True or validated_sidecar.get("frame_order") != "oldest_then_newest":
            raise ValueError(f"{recording}: cache does not carry the registered causal frame contract")
        labels = gt[ends]
        cache_sha256 = sha256_file(cache_path)
        sidecar_sha256 = sha256_file(sidecar_path)
        for update_index in np.flatnonzero(np.isin(labels, TARGET_CLASS_IDS)):
            class_id = int(labels[update_index])
            available = bool(np.all(arrays["available"][update_index]))
            if not available:
                excluded_unavailable[class_id] += 1
                continue
            upper_bounds = arrays["frame_time_upper_bounds"][update_index]
            update_time = float(arrays["update_rgb_times"][update_index])
            if np.any(upper_bounds > update_time + 1e-9):
                raise ValueError(f"{recording}: candidate contains a future frame")
            crop_code = int(arrays["crop_source"][update_index, 0])
            candidates.append(
                {
                    "sample_id": f"{recording}-u{int(update_index):05d}-c{class_id}",
                    "class_id": class_id,
                    "class_label": TARGET_CLASS_LABELS[class_id],
                    "recording": recording,
                    "subject": subject,
                    "role": role,
                    "cache_update_index": int(update_index),
                    "global_update_index": start + int(update_index),
                    "stream_endpoint_index": int(ends[update_index]),
                    "update_rgb_time_seconds": update_time,
                    "causal_frames": {
                        "frame_indices": [int(value) for value in arrays["frame_indices"][update_index]],
                        "slot_times_seconds": [float(value) for value in arrays["frame_slot_times"][update_index]],
                        "upper_bounds_seconds": [float(value) for value in upper_bounds],
                        "max_upper_bound_seconds": float(np.max(upper_bounds)),
                        "no_future_frame": True,
                    },
                    "crop_localization": {
                        "available": True,
                        "localization_valid": bool(np.all(arrays["localization_valid"][update_index])),
                        "crop_source_code": crop_code,
                        "crop_source": CROP_SOURCE_NAMES[crop_code],
                        "center_norm": [float(value) for value in arrays["crop_center_norm"][update_index, 0]],
                        "center_delta_norm": [float(value) for value in arrays["crop_center_delta_norm"][update_index, 0]],
                    },
                    "source": {
                        "cache": {"path": cache_path.name, "sha256": cache_sha256},
                        "sidecar": {"path": sidecar_path.name, "sha256": sidecar_sha256},
                        "stream": {"path": str(entry["stream"]), "sha256": expected_source["stream_sha256"]},
                        "sequence_index_sha256": sequence_index_sha256,
                        "inhard_csv_sha256": expected_source["inhard_csv_sha256"],
                        "bvh_frame_time_seconds": frame_time,
                        "bvh_decimation_step": decimation,
                        "video": validated_sidecar.get("video"),
                    },
                }
            )
        checked_recordings.append(recording)
    return candidates, {
        "checked_recordings": checked_recordings,
        "eligible_candidates": {
            str(class_id): int(sum(row["class_id"] == class_id for row in candidates))
            for class_id in TARGET_CLASS_IDS
        },
        "excluded_unavailable_target_updates": {
            str(class_id): int(excluded_unavailable[class_id]) for class_id in TARGET_CLASS_IDS
        },
    }


def balanced_sample(candidates: Iterable[Mapping[str, object]], maximum_per_class: int, seed: int) -> list[dict]:
    """Select a deterministic, role-balanced target-class audit sample."""

    if maximum_per_class < 1:
        raise ValueError("maximum_per_class must be positive")
    grouped: dict[int, dict[str, list[dict]]] = {
        class_id: {role: [] for role in AUDIT_ROLES} for class_id in TARGET_CLASS_IDS
    }
    for candidate in candidates:
        class_id, role = int(candidate["class_id"]), str(candidate["role"])
        if class_id in grouped and role in grouped[class_id]:
            grouped[class_id][role].append(dict(candidate))
    selected = []
    for class_id in TARGET_CLASS_IDS:
        pools = {
            role: sorted(rows, key=lambda row: _stable_rank(seed, class_id, row))
            for role, rows in grouped[class_id].items()
        }
        offsets = {role: 0 for role in AUDIT_ROLES}
        role_order = list(AUDIT_ROLES)
        while len([row for row in selected if row["class_id"] == class_id]) < maximum_per_class:
            added = False
            for role in role_order:
                if len([row for row in selected if row["class_id"] == class_id]) >= maximum_per_class:
                    break
                if offsets[role] < len(pools[role]):
                    selected.append(pools[role][offsets[role]])
                    offsets[role] += 1
                    added = True
            if not added:
                break
    return selected


def build_manifest(
    *,
    candidates: Iterable[Mapping[str, object]],
    selected: Iterable[Mapping[str, object]],
    cache_contract: Mapping[str, object],
    collection: Mapping[str, object],
    maximum_per_class: int,
    seed: int,
) -> dict:
    selected = list(selected)
    candidate_counts = Counter(int(row["class_id"]) for row in candidates)
    selected_counts = Counter(int(row["class_id"]) for row in selected)
    role_counts = {
        str(class_id): {role: sum(row["class_id"] == class_id and row["role"] == role for row in selected) for role in AUDIT_ROLES}
        for class_id in TARGET_CLASS_IDS
    }
    complete = all(selected_counts[class_id] > 0 for class_id in TARGET_CLASS_IDS)
    required_video_by_recording = {}
    for row in selected:
        video = row["source"].get("video")
        if isinstance(video, dict) and isinstance(video.get("sha256"), str):
            required_video_by_recording[row["recording"]] = {
                "recording": row["recording"],
                "sha256": video["sha256"],
            }
    return {
        "artifact_version": ARTIFACT_VERSION,
        "kind": MANIFEST_KIND,
        "packet_gate": {
            "status": "generated" if complete else "incomplete",
            "passed": complete,
            "reason": "packet generation is separate from the human visibility decision",
        },
        "visibility_gate": {
            "status": "not_evaluated",
            "passed": False,
            "reason": "object-identifiability labels have not been supplied by a human reviewer",
        },
        "selection_policy": {
            "target_class_ids": list(TARGET_CLASS_IDS),
            "target_class_labels": {str(key): value for key, value in TARGET_CLASS_LABELS.items()},
            "roles": list(AUDIT_ROLES),
            "maximum_per_class": maximum_per_class,
            "seed": seed,
            "method": "stable_sha256_rank_then_fit_calibration_round_robin",
            "selection_arrays_opened": False,
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
            "future_frames_opened": False,
        },
        "cache_contract": dict(cache_contract),
        "collection": dict(collection),
        "sample_counts": {
            "eligible_by_class": {str(class_id): int(candidate_counts[class_id]) for class_id in TARGET_CLASS_IDS},
            "selected_by_class": {str(class_id): int(selected_counts[class_id]) for class_id in TARGET_CLASS_IDS},
            "selected_by_class_and_role": role_counts,
            "selected_total": len(selected),
        },
        "visual_review": {
            "status": "metadata_packet_only",
            "reason": "Phase 21 caches retain feature tensors and causal localization metadata, not reconstructable crop pixels",
            "raw_video_frames_written": False,
            "required_source_videos": [required_video_by_recording[key] for key in sorted(required_video_by_recording)],
        },
        "samples": selected,
    }


def annotation_template(
    manifest: Mapping[str, object],
    manifest_sha256: str,
    *,
    model_id: str = "pending",
    human_qc_seed: int = DEFAULT_HUMAN_QC_SEED,
    human_qc_yes_count: int = DEFAULT_HUMAN_QC_YES_COUNT,
) -> dict:
    return {
        "artifact_version": ANNOTATION_ARTIFACT_VERSION,
        "kind": "phase38_target_visibility_annotations",
        "audit_manifest_sha256": manifest_sha256,
        "reviewer_type": ANNOTATION_REVIEWER_TYPE,
        "model_id": model_id,
        "evidence_level": PENDING_EVIDENCE_LEVEL,
        "instructions": "Record model-assisted yes, no, or uncertain judgments from only the listed causal crops. Required human QC must be completed before this artifact can pass the visibility gate.",
        "human_qc_policy": {
            "seed": human_qc_seed,
            "sampled_yes_count": human_qc_yes_count,
            "required": "all no/uncertain model judgments plus a deterministic sample of yes judgments",
        },
        "annotations": [
            {
                "review_id": visibility_review_id(str(row["sample_id"])),
                "object_identifiable": "pending",
                "confidence": None,
                "note": "",
            }
            for row in manifest["samples"]
        ],
        "human_qc": [],
    }


def required_human_qc_review_ids(
    annotations: Iterable[Mapping[str, object]],
    *,
    seed: int = DEFAULT_HUMAN_QC_SEED,
    yes_count: int = DEFAULT_HUMAN_QC_YES_COUNT,
) -> list[str]:
    """Return all negative/uncertain IDs plus a seeded sample of affirmative IDs."""

    if yes_count < 0:
        raise ValueError("human-QC yes_count must be nonnegative")
    rows = [dict(row) for row in annotations]
    flagged = {
        str(row["review_id"])
        for row in rows
        if row.get("object_identifiable") in ("no", "uncertain")
    }
    yes_rows = [row for row in rows if row.get("object_identifiable") == "yes"]
    ranked_yes = sorted(
        yes_rows,
        key=lambda row: hashlib.sha256(
            f"{seed}|{row['review_id']}".encode("utf-8")
        ).hexdigest(),
    )
    sampled = {
        str(row["review_id"]) for row in ranked_yes[: min(yes_count, len(ranked_yes))]
    }
    required = flagged | sampled
    return [str(row["review_id"]) for row in rows if str(row["review_id"]) in required]


def build_model_assisted_annotations(
    manifest: Mapping[str, object],
    *,
    model_id: str,
    judgments: Iterable[Mapping[str, object]],
    expected_count: int | None = None,
    human_qc_seed: int = DEFAULT_HUMAN_QC_SEED,
    human_qc_yes_count: int = DEFAULT_HUMAN_QC_YES_COUNT,
) -> dict:
    """Bind model judgments to a manifest and create the deterministic human-QC queue."""

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    expected_ids = [
        visibility_review_id(str(row["sample_id"]))
        for row in manifest.get("samples", [])
    ]
    if expected_count is not None and len(expected_ids) != expected_count:
        raise ValueError(
            f"model-assisted review requires exactly {expected_count} samples, got {len(expected_ids)}"
        )
    rows = [dict(row) for row in judgments]
    if [row.get("review_id") for row in rows] != expected_ids:
        raise ValueError("model judgments must cover each manifest sample once in manifest order")
    for row in rows:
        decision = row.get("object_identifiable")
        confidence = row.get("confidence")
        if decision not in ANNOTATION_DECISIONS:
            raise ValueError("model judgment must be yes, no, or uncertain")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise ValueError("model judgment confidence must be numeric")
        if not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("model judgment confidence must be between zero and one")
        if not isinstance(row.get("note"), str):
            raise ValueError("model judgment note must be a string")
        row["confidence"] = float(confidence)
    required_ids = required_human_qc_review_ids(
        rows,
        seed=human_qc_seed,
        yes_count=human_qc_yes_count,
    )
    artifact = annotation_template(
        manifest,
        visibility_manifest_sha256(manifest),
        model_id=model_id,
        human_qc_seed=human_qc_seed,
        human_qc_yes_count=human_qc_yes_count,
    )
    artifact["annotations"] = rows
    artifact["human_qc"] = [
        {
            "review_id": review_id,
            "required_reviewer_type": HUMAN_QC_REVIEWER_TYPE,
            "reviewer_type": "pending",
            "reviewer_id": "pending",
            "status": "pending",
            "object_identifiable": "pending",
            "note": "",
        }
        for review_id in required_ids
    ]
    return artifact


def validate_completed_human_qc(
    pending: Mapping[str, object], completed: Mapping[str, object]
) -> dict:
    """Accept only human-QC fields changed by the blinded browser workflow."""

    pending_keys = set(pending)
    completed_keys = set(completed)
    if completed_keys != pending_keys:
        raise ValueError("completed human QC changed the annotation artifact fields")
    for key in pending_keys - {"evidence_level", "human_qc"}:
        if completed.get(key) != pending.get(key):
            raise ValueError(f"completed human QC changed immutable model evidence: {key}")
    if pending.get("evidence_level") == COMPLETED_EVIDENCE_LEVEL:
        if dict(pending) != dict(completed):
            raise ValueError("completed human QC does not match finalized evidence")
        return dict(completed)
    if pending.get("evidence_level") != PENDING_EVIDENCE_LEVEL:
        raise ValueError("the source annotation artifact is not pending human QC")
    if completed.get("evidence_level") != COMPLETED_EVIDENCE_LEVEL:
        raise ValueError("completed human QC requires the completed evidence level")

    pending_rows = pending.get("human_qc")
    completed_rows = completed.get("human_qc")
    if not isinstance(pending_rows, list) or not isinstance(completed_rows, list):
        raise ValueError("human-QC rows must be lists")
    if len(completed_rows) != len(pending_rows):
        raise ValueError("completed human QC changed the deterministic queue length")
    immutable_fields = {"review_id", "required_reviewer_type"}
    expected_fields = {
        "review_id",
        "required_reviewer_type",
        "reviewer_type",
        "reviewer_id",
        "status",
        "object_identifiable",
        "note",
    }
    for pending_row, completed_row in zip(
        pending_rows, completed_rows, strict=True
    ):
        if not isinstance(pending_row, Mapping) or not isinstance(
            completed_row, Mapping
        ):
            raise ValueError("human-QC rows must be objects")
        if set(completed_row) != expected_fields:
            raise ValueError("completed human QC changed the row fields")
        if any(
            completed_row.get(field) != pending_row.get(field)
            for field in immutable_fields
        ):
            raise ValueError("completed human QC changed the deterministic queue")
    return dict(completed)


def evaluate_annotations(manifest: Mapping[str, object], annotations: Mapping[str, object]) -> dict:
    """Evaluate model-assisted judgments and fail closed until required human QC exists."""

    expected_digest = _json_sha256(manifest)
    if (
        annotations.get("artifact_version") != ANNOTATION_ARTIFACT_VERSION
        or annotations.get("kind") != "phase38_target_visibility_annotations"
        or annotations.get("audit_manifest_sha256") != expected_digest
    ):
        raise ValueError("annotations do not bind to these exact audit-manifest bytes")
    if annotations.get("reviewer_type") != ANNOTATION_REVIEWER_TYPE:
        raise ValueError("annotations must explicitly identify a model-assisted reviewer")
    model_id = annotations.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("annotations require a non-empty model_id")
    if annotations.get("evidence_level") not in (
        PENDING_EVIDENCE_LEVEL,
        COMPLETED_EVIDENCE_LEVEL,
    ):
        raise ValueError("annotations require a registered evidence_level")
    expected_ids = [
        visibility_review_id(str(row["sample_id"]))
        for row in manifest.get("samples", [])
    ]
    rows = annotations.get("annotations")
    if not isinstance(rows, list) or [row.get("review_id") for row in rows] != expected_ids:
        raise ValueError("annotations must cover each manifest sample once in manifest order")
    decisions = [row.get("object_identifiable") for row in rows]
    if any(value not in (*ANNOTATION_DECISIONS, "pending") for value in decisions):
        raise ValueError("annotation decision must be pending, yes, no, or uncertain")
    for row in rows:
        confidence = row.get("confidence")
        if row.get("object_identifiable") == "pending":
            if confidence is not None:
                raise ValueError("pending annotations cannot claim model confidence")
        elif (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(float(confidence))
            or not 0.0 <= float(confidence) <= 1.0
        ):
            raise ValueError("completed annotations require confidence between zero and one")
        if not isinstance(row.get("note"), str):
            raise ValueError("annotation note must be a string")
    counts = {value: decisions.count(value) for value in (*ANNOTATION_DECISIONS, "pending")}
    policy = annotations.get("human_qc_policy")
    if not isinstance(policy, Mapping):
        raise ValueError("annotations require a human_qc_policy")
    seed = policy.get("seed")
    yes_count = policy.get("sampled_yes_count")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("human-QC seed must be an integer")
    if not isinstance(yes_count, int) or isinstance(yes_count, bool) or yes_count < 0:
        raise ValueError("human-QC sampled_yes_count must be nonnegative")
    if len(expected_ids) == 100 and (
        seed != DEFAULT_HUMAN_QC_SEED
        or yes_count != DEFAULT_HUMAN_QC_YES_COUNT
    ):
        raise ValueError("the 100-crop audit requires the registered 20-yes human-QC policy")

    required_ids = [] if counts["pending"] else required_human_qc_review_ids(
        rows,
        seed=seed,
        yes_count=yes_count,
    )
    qc_rows = annotations.get("human_qc")
    if not isinstance(qc_rows, list):
        raise ValueError("annotations require a human_qc list")
    qc_ids = [row.get("review_id") for row in qc_rows]
    qc_queue_valid = qc_ids == required_ids
    qc_complete = not counts["pending"] and qc_queue_valid and all(
        row.get("required_reviewer_type") == HUMAN_QC_REVIEWER_TYPE
        and row.get("reviewer_type") == HUMAN_QC_REVIEWER_TYPE
        and isinstance(row.get("reviewer_id"), str)
        and row.get("reviewer_id") not in ("", "pending")
        and row.get("status") == "completed"
        and row.get("object_identifiable") in ANNOTATION_DECISIONS
        and isinstance(row.get("note"), str)
        for row in qc_rows
    )
    adjudicated = dict(zip(expected_ids, decisions))
    if qc_complete:
        adjudicated.update(
            {str(row["review_id"]): str(row["object_identifiable"]) for row in qc_rows}
        )
    final_decisions = list(adjudicated.values())
    final_counts = {
        value: final_decisions.count(value)
        for value in (*ANNOTATION_DECISIONS, "pending")
    }
    if counts["pending"]:
        status, passed = "not_evaluated", False
        reason = "model-assisted judgments are incomplete"
    elif not qc_queue_valid:
        status, passed = "not_evaluated", False
        reason = "the deterministic human-QC queue is missing or does not match policy"
    elif not qc_complete:
        status, passed = "not_evaluated", False
        reason = "required human QC has not been completed"
    elif final_counts["no"] or final_counts["uncertain"]:
        status, passed = "failed", False
        reason = "at least one human-adjudicated visibility decision is not yes"
    else:
        status, passed = "passed", True
        reason = "all model judgments and required human-QC decisions end as yes"
    effective_evidence_level = (
        COMPLETED_EVIDENCE_LEVEL if qc_complete else PENDING_EVIDENCE_LEVEL
    )
    if annotations.get("evidence_level") != effective_evidence_level:
        status, passed = "not_evaluated", False
        reason = "artifact evidence_level does not match human-QC completion state"
    return {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "phase38_target_visibility_gate",
        "audit_manifest_sha256": expected_digest,
        "annotation_sha256": _json_sha256(annotations),
        "visibility_gate": {
            "status": status,
            "passed": passed,
            "decision_counts": counts,
            "human_qc": {
                "required_count": len(required_ids),
                "submitted_count": len(qc_rows),
                "queue_valid": qc_queue_valid,
                "completed": qc_complete,
            },
            "final_decision_counts": final_counts,
            "reviewer_type": ANNOTATION_REVIEWER_TYPE,
            "model_id": model_id,
            "evidence_level": effective_evidence_level,
            "criterion": "every sampled endpoint ends as yes after deterministic human QC",
            "reason": reason,
        },
        "object_lane": {
            "status": "eligible" if passed else "stopped",
            "reason": reason,
        },
    }


def review_html(manifest: Mapping[str, object], *, media_available: bool = False) -> str:
    """Render a standalone audit sheet, optionally linking rendered causal crops."""

    cards = []
    for row in manifest["samples"]:
        crop = row["crop_localization"]
        frame = row["causal_frames"]
        cards.append(
            "<article><h2>{}</h2><p><b>{}</b> · {} · {} · cache update {} / endpoint {}</p>"
            "<p>crop: {} ({}, fresh={}); center={}; frames={}, max bound={:.6f}s ≤ update={:.6f}s</p>"
            "<p>trace: {} / {}</p></article>".format(
                html.escape(row["sample_id"]),
                html.escape(row["class_label"]),
                html.escape(row["recording"]),
                html.escape(row["role"]),
                row["cache_update_index"],
                row["stream_endpoint_index"],
                html.escape(crop["crop_source"]),
                crop["crop_source_code"],
                crop["localization_valid"],
                html.escape(str(crop["center_norm"])),
                html.escape(str(frame["frame_indices"])),
                frame["max_upper_bound_seconds"],
                row["update_rgb_time_seconds"],
                html.escape(row["source"]["cache"]["sha256"]),
                html.escape(row["source"]["stream"]["sha256"]),
            )
        )
    payload = html.escape(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    if media_available:
        introduction = (
            "<p>Review the blinded contact sheet before consulting the metadata cards. "
            "The cards reveal class labels and exist only for traceability after the blinded review. "
            "The visibility gate remains pending until the annotation file is completed.</p>"
            '<p><a href="visibility_contact_sheet.jpg"><img src="visibility_contact_sheet.jpg" '
            'alt="Blinded causal visibility contact sheet" style="max-width:100%;height:auto"></a></p>'
        )
    else:
        introduction = (
            "<p>The source pixels have not been rendered yet. The visibility gate remains pending "
            "until the causal crops are recovered and the annotation file is completed.</p>"
        )
    return """<!doctype html><meta charset=\"utf-8\"><title>Phase 38 causal visibility audit</title>
<style>body{{font:15px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}article{{border:1px solid #bbb;border-radius:8px;padding:.6rem 1rem;margin:.7rem 0}}h1,h2{{margin:.35rem 0}}p{{overflow-wrap:anywhere}}</style>
<h1>Phase 38 causal visibility audit</h1>{}
{}<script id=\"audit-manifest\" type=\"application/json\">{}</script>""".format(
        introduction, "\n".join(cards), payload
    )


def annotation_review_html(manifest: Mapping[str, object]) -> str:
    """Render a label-blinded, browser-local annotation workflow."""

    review_ids = [
        visibility_review_id(str(row["sample_id"])) for row in manifest["samples"]
    ]
    digest = visibility_manifest_sha256(manifest)
    instructions = (
        "Set object_identifiable to yes, no, or uncertain after reviewing only the "
        "listed causal endpoint evidence. Do not add samples or inspect selection/final examples."
    )
    payload = html.escape(json.dumps(review_ids, separators=(",", ":")))
    return f"""<!doctype html><meta charset="utf-8"><title>Phase 38 blinded visibility review</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#171717;background:#fafafa}}
main{{background:white;border:1px solid #ccc;border-radius:10px;padding:1.25rem}}h1{{margin-top:0}}
#crop{{display:block;width:min(448px,100%);height:auto;image-rendering:auto;margin:1rem auto;border:1px solid #999}}
.choices,.navigation,.export{{display:flex;flex-wrap:wrap;gap:.6rem;margin:.8rem 0}}button{{font:inherit;padding:.65rem 1rem;cursor:pointer}}
.choice[aria-pressed="true"]{{outline:3px solid #2463eb;background:#e8efff}}textarea{{width:100%;min-height:5rem;box-sizing:border-box}}
.muted{{color:#555}}code{{overflow-wrap:anywhere}}
</style><main>
<h1>Blinded object-visibility review</h1>
<p>For each causal crop, answer one question: <strong>can you identify the object being handled?</strong> Use “uncertain” whenever you would have to guess. The action and class labels stay hidden.</p>
<p class="muted">Progress is saved in this browser. Keyboard shortcuts: Y, N, U, left arrow, and right arrow.</p>
<p><strong id="progress">0 / {len(review_ids)}</strong> · <code id="sample"></code></p>
<img id="crop" alt="Causal object crop">
<div class="choices" role="group" aria-label="Object identifiable">
  <button class="choice" data-value="yes">Yes (Y)</button>
  <button class="choice" data-value="no">No (N)</button>
  <button class="choice" data-value="uncertain">Uncertain (U)</button>
</div>
<label>Optional note<textarea id="note" placeholder="Why was this hard to identify?"></textarea></label>
<div class="navigation"><button id="back">← Back</button><button id="next">Next →</button></div>
<div class="export"><button id="download">Download annotations JSON</button><button id="copy">Copy annotations JSON</button></div>
<p class="muted" id="status">Complete all 100 decisions, then export the JSON and pass it to the audit evaluator.</p>
<noscript>This review tool needs JavaScript enabled in the local browser.</noscript>
</main>
<script type="application/json" id="review-ids">{payload}</script>
<script>
(() => {{
  const reviewIds = JSON.parse(document.getElementById("review-ids").textContent);
  const digest = {json.dumps(digest)};
  const instructions = {json.dumps(instructions)};
  const storageKey = `phase38-visibility-${{digest}}`;
  let saved = {{}};
  try {{ saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}") || {{}}; }} catch (_) {{ saved = {{}}; }}
  const state = Object.fromEntries(reviewIds.map(id => [id, {{
    object_identifiable: ["yes", "no", "uncertain"].includes(saved[id]?.object_identifiable) ? saved[id].object_identifiable : "pending",
    note: typeof saved[id]?.note === "string" ? saved[id].note : ""
  }}]));
  let index = 0;
  const crop = document.getElementById("crop");
  const note = document.getElementById("note");
  const status = document.getElementById("status");
  const save = () => {{ try {{ localStorage.setItem(storageKey, JSON.stringify(state)); }} catch (_) {{}} }};
  const completed = () => reviewIds.filter(id => state[id].object_identifiable !== "pending").length;
  function render() {{
    const id = reviewIds[index];
    crop.src = `crops/${{id}}.jpg`;
    document.getElementById("sample").textContent = id;
    document.getElementById("progress").textContent = `${{completed()}} / ${{reviewIds.length}} · sample ${{index + 1}}`;
    note.value = state[id].note;
    document.querySelectorAll(".choice").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.value === state[id].object_identifiable)));
    document.getElementById("back").disabled = index === 0;
    document.getElementById("next").disabled = index === reviewIds.length - 1;
  }}
  function choose(value) {{
    state[reviewIds[index]].object_identifiable = value;
    save();
    if (index < reviewIds.length - 1) index += 1;
    render();
  }}
  function artifact() {{
    return {{artifact_version: 1, kind: "phase38_target_visibility_annotations", audit_manifest_sha256: digest, instructions,
      annotations: reviewIds.map(review_id => ({{review_id, ...state[review_id]}}))}};
  }}
  document.querySelectorAll(".choice").forEach(button => button.addEventListener("click", () => choose(button.dataset.value)));
  note.addEventListener("input", () => {{ state[reviewIds[index]].note = note.value; save(); }});
  document.getElementById("back").addEventListener("click", () => {{ if (index > 0) index -= 1; render(); }});
  document.getElementById("next").addEventListener("click", () => {{ if (index < reviewIds.length - 1) index += 1; render(); }});
  document.getElementById("download").addEventListener("click", () => {{
    const blob = new Blob([JSON.stringify(artifact(), null, 2) + "\\n"], {{type: "application/json"}});
    const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "visibility_annotations.json"; link.click(); URL.revokeObjectURL(link.href);
    status.textContent = completed() === reviewIds.length ? "Downloaded complete annotations." : `Downloaded with ${{reviewIds.length - completed()}} pending decision(s).`;
  }});
  document.getElementById("copy").addEventListener("click", async () => {{
    await navigator.clipboard.writeText(JSON.stringify(artifact(), null, 2) + "\\n"); status.textContent = "Copied annotations JSON.";
  }});
  document.addEventListener("keydown", event => {{
    if (event.target === note) return;
    const key = event.key.toLowerCase();
    if (key === "y") choose("yes"); else if (key === "n") choose("no"); else if (key === "u") choose("uncertain");
    else if (key === "arrowleft" && index > 0) {{ index -= 1; render(); }}
    else if (key === "arrowright" && index < reviewIds.length - 1) {{ index += 1; render(); }}
  }});
  render();
}})();
</script>"""


def human_qc_review_html(annotations: Mapping[str, object]) -> str:
    """Render a blinded browser workflow for the required human-QC subset."""

    qc_rows = annotations.get("human_qc")
    if not isinstance(qc_rows, list) or not qc_rows:
        raise ValueError("human-QC review requires a non-empty deterministic queue")
    review_ids = [row.get("review_id") for row in qc_rows]
    if any(not isinstance(value, str) or not value for value in review_ids):
        raise ValueError("human-QC rows require review IDs")
    if len(set(review_ids)) != len(review_ids):
        raise ValueError("human-QC review IDs must be unique")
    payload = json.dumps(annotations, sort_keys=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    storage_digest = _json_sha256(annotations)
    return f"""<!doctype html><meta charset="utf-8"><title>Visibility human QC</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#171717;background:#fafafa}}
main{{background:white;border:1px solid #ccc;border-radius:10px;padding:1.25rem}}h1{{margin-top:0}}
#crop{{display:block;width:min(448px,100%);height:auto;margin:1rem auto;border:1px solid #999}}
.choices,.navigation,.export{{display:flex;flex-wrap:wrap;gap:.6rem;margin:.8rem 0}}button,input{{font:inherit;padding:.65rem}}
.choice[aria-pressed="true"]{{outline:3px solid #2463eb;background:#e8efff}}textarea{{width:100%;min-height:4rem;box-sizing:border-box}}
.muted{{color:#555}}code{{overflow-wrap:anywhere}}
</style><main>
<h1>Blinded visibility quality control</h1>
<p>Review every queued crop independently. Choose “yes” only when the handled object itself is clear enough to identify as a specific physical object. Choose “no” when it is absent, missed by the crop, fully occluded, too small, or too blurred to identify. Choose “uncertain” whenever you might be able to identify it but are not confident. Do not infer the answer from the hand pose or surrounding task. Model judgments and action labels remain hidden.</p>
<label>Reviewer ID <input id="reviewer" autocomplete="off" placeholder="required before completion"></label>
<p><strong id="progress">0 / {len(review_ids)}</strong> · <code id="sample"></code></p>
<img id="crop" alt="Causal object crop">
<div class="choices" role="group" aria-label="Object identifiable">
  <button class="choice" data-value="yes">Yes (Y)</button>
  <button class="choice" data-value="no">No (N)</button>
  <button class="choice" data-value="uncertain">Uncertain (U)</button>
</div>
<label>Optional note<textarea id="note"></textarea></label>
<div class="navigation"><button id="back">← Back</button><button id="next">Next →</button></div>
<div class="export"><button id="download">Download QC-completed artifact</button></div>
<p class="muted" id="status">Complete all {len(review_ids)} queued decisions and enter a reviewer ID.</p>
</main>
<script type="application/json" id="artifact">{payload}</script>
<script>
(() => {{
  const artifact = JSON.parse(document.getElementById("artifact").textContent);
  const rows = artifact.human_qc;
  const storageKey = "har-visibility-human-qc-{storage_digest}";
  let index = 0;
  const crop = document.getElementById("crop");
  const note = document.getElementById("note");
  const reviewer = document.getElementById("reviewer");
  const status = document.getElementById("status");
  try {{
    const saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}") || {{}};
    reviewer.value = typeof saved.reviewer_id === "string" ? saved.reviewer_id : "";
    rows.forEach(row => {{
      const prior = saved.rows?.[row.review_id];
      if (prior && ["yes", "no", "uncertain"].includes(prior.object_identifiable)) {{
        row.object_identifiable = prior.object_identifiable; row.status = "completed";
        row.note = typeof prior.note === "string" ? prior.note : "";
      }}
    }});
  }} catch (_) {{}}
  const save = () => {{
    try {{ localStorage.setItem(storageKey, JSON.stringify({{
      reviewer_id: reviewer.value,
      rows: Object.fromEntries(rows.map(row => [row.review_id, {{object_identifiable: row.object_identifiable, note: row.note || ""}}]))
    }})); }} catch (_) {{}}
  }};
  const completed = () => rows.filter(row => ["yes", "no", "uncertain"].includes(row.object_identifiable)).length;
  function render() {{
    const row = rows[index];
    crop.src = `crops/${{row.review_id}}.jpg`;
    document.getElementById("sample").textContent = row.review_id;
    document.getElementById("progress").textContent = `${{completed()}} / ${{rows.length}} · sample ${{index + 1}}`;
    note.value = row.note || "";
    document.querySelectorAll(".choice").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.value === row.object_identifiable)));
    document.getElementById("back").disabled = index === 0;
    document.getElementById("next").disabled = index === rows.length - 1;
  }}
  function choose(value) {{
    rows[index].object_identifiable = value;
    rows[index].status = "completed";
    save();
    if (index < rows.length - 1) index += 1;
    render();
  }}
  document.querySelectorAll(".choice").forEach(button => button.addEventListener("click", () => choose(button.dataset.value)));
  note.addEventListener("input", () => {{ rows[index].note = note.value; save(); }});
  reviewer.addEventListener("input", save);
  document.getElementById("back").addEventListener("click", () => {{ if (index > 0) index -= 1; render(); }});
  document.getElementById("next").addEventListener("click", () => {{ if (index < rows.length - 1) index += 1; render(); }});
  document.getElementById("download").addEventListener("click", () => {{
    const reviewerId = reviewer.value.trim();
    if (completed() !== rows.length || !reviewerId) {{ status.textContent = "Every queued decision and a reviewer ID are required."; return; }}
    rows.forEach(row => {{ row.reviewer_type = "human"; row.reviewer_id = reviewerId; row.status = "completed"; }});
    artifact.evidence_level = "model_assisted_with_human_qc";
    const blob = new Blob([JSON.stringify(artifact, null, 2) + "\\n"], {{type: "application/json"}});
    const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "visibility_annotations.qc_completed.json"; link.click(); URL.revokeObjectURL(link.href);
    status.textContent = "Downloaded the QC-completed artifact. Evaluate it before opening the object lane.";
  }});
  document.addEventListener("keydown", event => {{
    if (event.target === note || event.target === reviewer) return;
    const key = event.key.toLowerCase();
    if (key === "y") choose("yes"); else if (key === "n") choose("no"); else if (key === "u") choose("uncertain");
    else if (key === "arrowleft" && index > 0) {{ index -= 1; render(); }}
    else if (key === "arrowright" && index < rows.length - 1) {{ index += 1; render(); }}
  }});
  render();
}})();
</script>"""


def _final_annotation_decisions(
    manifest: Mapping[str, object], annotations: Mapping[str, object]
) -> dict[str, str]:
    gate = evaluate_annotations(manifest, annotations)
    if gate["visibility_gate"]["human_qc"]["completed"] is not True:
        raise ValueError("context repair requires completed parent human QC")
    decisions = {
        str(row["review_id"]): str(row["object_identifiable"])
        for row in annotations["annotations"]
    }
    decisions.update(
        {
            str(row["review_id"]): str(row["object_identifiable"])
            for row in annotations["human_qc"]
        }
    )
    return decisions


def _portable_media_path(root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"media path is not portable: {value}")
    path = root / relative
    if not path.is_file():
        raise ValueError(f"media file is missing: {path}")
    return path


def _pixel_sha256(image: object) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def build_monotone_context_repair_media(
    manifest: Mapping[str, object],
    annotations: Mapping[str, object],
    gate: Mapping[str, object],
    original_media: Mapping[str, object],
    context_media: Mapping[str, object],
    output_dir: Path,
) -> dict:
    """Add causal context without discarding the exact original failed crop."""

    from PIL import Image, ImageDraw

    recomputed_gate = evaluate_annotations(manifest, annotations)
    if dict(gate) != recomputed_gate or gate["visibility_gate"]["status"] != "failed":
        raise ValueError("repair media requires its completed failed parent gate")
    manifest_sha = visibility_manifest_sha256(manifest)
    if (
        original_media.get("kind") != "phase38_target_visibility_review_media"
        or original_media.get("audit_manifest_sha256") != manifest_sha
    ):
        raise ValueError("original visibility media identity drifted")
    if (
        context_media.get("kind") != "target_visibility_context_review_media"
        or context_media.get("audit_manifest_sha256") != manifest_sha
        or context_media.get("render_profile", {}).get("id")
        != CONTEXT_RENDER_PROFILE
    ):
        raise ValueError("causal context media identity drifted")
    original_rows = original_media.get("crops")
    context_rows = context_media.get("crops")
    if not isinstance(original_rows, list) or not isinstance(context_rows, list):
        raise ValueError("repair media parents must contain crop lists")
    original_by_sample = {
        str(row.get("sample_id")): row for row in original_rows
    }
    context_by_sample = {
        str(row.get("sample_id")): row for row in context_rows
    }
    if (
        len(original_by_sample) != len(manifest["samples"])
        or len(context_by_sample) != len(manifest["samples"])
    ):
        raise ValueError("repair media parents must cover the full audit")

    output_dir = Path(output_dir)
    repair_dir = output_dir / "repair_crops"
    repair_dir.mkdir(parents=True, exist_ok=True)
    decisions = _final_annotation_decisions(manifest, annotations)
    records = []
    for sample in manifest["samples"]:
        sample_id = str(sample["sample_id"])
        original_id = visibility_review_id(sample_id)
        if decisions[original_id] == "yes":
            continue
        repair_id = visibility_context_review_id(sample_id)
        original_row = original_by_sample.get(sample_id)
        context_row = context_by_sample.get(sample_id)
        if (
            not isinstance(original_row, Mapping)
            or original_row.get("review_id") != original_id
            or original_row.get("no_future_frame") is not True
            or not isinstance(context_row, Mapping)
            or context_row.get("review_id") != repair_id
            or context_row.get("no_future_frame") is not True
        ):
            raise ValueError(f"{sample_id}: repair media parent row drifted")
        original_path = _portable_media_path(output_dir, original_row.get("path"))
        if sha256_file(original_path) != original_row.get("sha256"):
            raise ValueError(f"{sample_id}: original crop hash drifted")
        original_image = Image.open(original_path).convert("RGB")
        if original_image.size != (CROP_SIDE, CROP_SIDE):
            raise ValueError(f"{sample_id}: original crop size drifted")

        frame_rows = context_row.get("frame_records")
        if not isinstance(frame_rows, list) or len(frame_rows) != len(
            CONTEXT_FRAME_LAGS
        ):
            raise ValueError(f"{sample_id}: causal context frame list drifted")
        context_images = []
        for position, frame_row in enumerate(frame_rows):
            if (
                not isinstance(frame_row, Mapping)
                or frame_row.get("position") != position
            ):
                raise ValueError(f"{sample_id}: causal context order drifted")
            frame_path = _portable_media_path(output_dir, frame_row.get("path"))
            if sha256_file(frame_path) != frame_row.get("sha256"):
                raise ValueError(f"{sample_id}: causal context hash drifted")
            frame_image = Image.open(frame_path).convert("RGB")
            if frame_image.size != (CONTEXT_CROP_SIDE, CONTEXT_CROP_SIDE):
                raise ValueError(f"{sample_id}: causal context size drifted")
            context_images.append(frame_image)

        canvas = Image.new(
            "RGB",
            (CONTEXT_REPAIR_WIDTH, CONTEXT_REPAIR_HEIGHT),
            color=(255, 255, 255),
        )
        original_offset = (
            (CONTEXT_CROP_SIDE - CROP_SIDE) // 2,
            (CONTEXT_CROP_SIDE - CROP_SIDE) // 2,
        )
        canvas.paste(original_image, original_offset)
        for position, frame_image in enumerate(context_images, start=1):
            canvas.paste(
                frame_image,
                (
                    (position % 3) * CONTEXT_CROP_SIDE,
                    (position // 3) * CONTEXT_CROP_SIDE,
                ),
            )
        drawer = ImageDraw.Draw(canvas)
        drawer.text((8, 8), "exact original crop", fill=(0, 0, 0))
        drawer.text(
            (2 * CONTEXT_CROP_SIDE + 12, CONTEXT_CROP_SIDE + 110),
            f"{repair_id}\ncontext: oldest to newest",
            fill=(0, 0, 0),
        )
        repair_path = repair_dir / f"{repair_id}.png"
        canvas.save(repair_path, format="PNG")
        embedded = Image.open(repair_path).convert("RGB").crop(
            (
                original_offset[0],
                original_offset[1],
                original_offset[0] + CROP_SIDE,
                original_offset[1] + CROP_SIDE,
            )
        )
        original_pixel_sha = _pixel_sha256(original_image)
        embedded_pixel_sha = _pixel_sha256(embedded)
        if embedded_pixel_sha != original_pixel_sha:
            raise ValueError(f"{sample_id}: exact original crop was not preserved")
        records.append(
            {
                "sample_id": sample_id,
                "review_id": repair_id,
                "original_review_id": original_id,
                "path": (Path("repair_crops") / repair_path.name).as_posix(),
                "sha256": sha256_file(repair_path),
                "original_crop_path": str(original_row["path"]),
                "original_crop_sha256": str(original_row["sha256"]),
                "original_pixel_sha256": original_pixel_sha,
                "embedded_original_pixel_sha256": embedded_pixel_sha,
                "original_pixels_preserved": True,
                "no_future_frame": True,
                "context_frame_records": [dict(row) for row in frame_rows],
            }
        )
    if not records:
        raise ValueError("repair media has no failed crops to render")
    media = {
        "artifact_version": 1,
        "kind": "target_visibility_context_repair_media",
        "audit_manifest_sha256": manifest_sha,
        "layout": {
            "id": CONTEXT_REPAIR_LAYOUT,
            "width": CONTEXT_REPAIR_WIDTH,
            "height": CONTEXT_REPAIR_HEIGHT,
            "exact_original_crop_included": True,
            "causal_context_frames": len(CONTEXT_FRAME_LAGS),
            "context_oldest_to_newest": True,
        },
        "original_media_sha256": _json_sha256(original_media),
        "context_media_sha256": _json_sha256(context_media),
        "crops": records,
    }
    atomic_write_json(output_dir / "visibility_context_repair_media.json", media)
    return media


def build_context_repair_artifact(
    manifest: Mapping[str, object],
    annotations: Mapping[str, object],
    gate: Mapping[str, object],
    media: Mapping[str, object],
) -> dict:
    """Create a human queue only for failures under the frozen context repair."""

    recomputed_gate = evaluate_annotations(manifest, annotations)
    if dict(gate) != recomputed_gate:
        raise ValueError("context repair parent gate does not match its evidence")
    if gate["visibility_gate"]["status"] != "failed":
        raise ValueError("context repair requires a failed completed visibility gate")
    if (
        media.get("kind") != "target_visibility_context_repair_media"
        or media.get("audit_manifest_sha256")
        != visibility_manifest_sha256(manifest)
        or media.get("layout", {}).get("id") != CONTEXT_REPAIR_LAYOUT
    ):
        raise ValueError("context repair media identity drifted")
    media_rows = media.get("crops")
    expected_failure_count = sum(
        decision != "yes"
        for decision in _final_annotation_decisions(manifest, annotations).values()
    )
    if not isinstance(media_rows, list) or len(media_rows) != expected_failure_count:
        raise ValueError("context repair media must cover every failed crop")
    media_by_sample = {str(row.get("sample_id")): row for row in media_rows}
    if len(media_by_sample) != len(media_rows):
        raise ValueError("context repair media sample IDs must be unique")

    original = _final_annotation_decisions(manifest, annotations)
    queue = []
    for sample in manifest["samples"]:
        original_id = visibility_review_id(str(sample["sample_id"]))
        if original[original_id] == "yes":
            continue
        media_row = media_by_sample.get(str(sample["sample_id"]))
        repair_id = visibility_context_review_id(str(sample["sample_id"]))
        if (
            not isinstance(media_row, Mapping)
            or media_row.get("review_id") != repair_id
            or media_row.get("no_future_frame") is not True
            or media_row.get("original_pixels_preserved") is not True
        ):
            raise ValueError("context repair media does not bind the review queue")
        queue.append(
            {
                "review_id": repair_id,
                "original_review_id": original_id,
                "media_path": str(media_row["path"]),
                "media_sha256": str(media_row["sha256"]),
                "status": "pending",
                "reviewer_type": "pending",
                "reviewer_id": "pending",
                "object_identifiable": "pending",
                "note": "",
            }
        )
    if not queue:
        raise ValueError("context repair has no failed crops to review")
    return {
        "artifact_version": 1,
        "kind": "target_visibility_context_repair",
        "audit_manifest_sha256": visibility_manifest_sha256(manifest),
        "parent_annotations_sha256": _json_sha256(annotations),
        "parent_gate_sha256": _json_sha256(gate),
        "repair_media_sha256": _json_sha256(media),
        "render_profile": CONTEXT_RENDER_PROFILE,
        "review_layout": CONTEXT_REPAIR_LAYOUT,
        "evidence_level": "pending_human_review",
        "instructions": (
            "Review the exact original crop plus four strictly causal larger frames "
            "from oldest to newest. Answer yes only when the handled object is "
            "identifiable in at least one panel."
        ),
        "reviews": queue,
    }


def validate_completed_context_repair(
    pending: Mapping[str, object], completed: Mapping[str, object]
) -> dict:
    """Accept only the human fields changed by the context browser workflow."""

    if set(pending) != set(completed):
        raise ValueError("completed context repair changed artifact fields")
    for key in set(pending) - {"evidence_level", "reviews"}:
        if pending.get(key) != completed.get(key):
            raise ValueError(f"completed context repair changed immutable evidence: {key}")
    if pending.get("evidence_level") == "human_review_completed":
        if dict(pending) != dict(completed):
            raise ValueError("completed context repair does not match finalized evidence")
        return dict(completed)
    if pending.get("evidence_level") != "pending_human_review":
        raise ValueError("context repair source is not pending human review")
    if completed.get("evidence_level") != "human_review_completed":
        raise ValueError("context repair has not claimed completed human review")
    pending_rows = pending.get("reviews")
    completed_rows = completed.get("reviews")
    if not isinstance(pending_rows, list) or not isinstance(completed_rows, list):
        raise ValueError("context repair reviews must be lists")
    if len(pending_rows) != len(completed_rows):
        raise ValueError("completed context repair changed queue length")
    immutable = {
        "review_id",
        "original_review_id",
        "media_path",
        "media_sha256",
    }
    expected = immutable | {
        "status",
        "reviewer_type",
        "reviewer_id",
        "object_identifiable",
        "note",
    }
    for pending_row, completed_row in zip(
        pending_rows, completed_rows, strict=True
    ):
        if (
            not isinstance(pending_row, Mapping)
            or not isinstance(completed_row, Mapping)
            or set(completed_row) != expected
        ):
            raise ValueError("completed context repair changed row fields")
        if any(
            pending_row.get(key) != completed_row.get(key) for key in immutable
        ):
            raise ValueError("completed context repair changed the review queue")
    return dict(completed)


def evaluate_context_repair(
    manifest: Mapping[str, object],
    annotations: Mapping[str, object],
    parent_gate: Mapping[str, object],
    media: Mapping[str, object],
    artifact: Mapping[str, object],
) -> dict:
    """Merge completed repair decisions into the original strict visibility gate."""

    expected = build_context_repair_artifact(
        manifest, annotations, parent_gate, media
    )
    for key in set(expected) - {"evidence_level", "reviews"}:
        if artifact.get(key) != expected[key]:
            raise ValueError(f"context repair evidence drifted: {key}")
    rows = artifact.get("reviews")
    if not isinstance(rows, list) or [
        (row.get("review_id"), row.get("original_review_id")) for row in rows
    ] != [
        (row["review_id"], row["original_review_id"])
        for row in expected["reviews"]
    ]:
        raise ValueError("context repair queue drifted")
    complete = (
        artifact.get("evidence_level") == "human_review_completed"
        and all(
            row.get("status") == "completed"
            and row.get("reviewer_type") == "human"
            and isinstance(row.get("reviewer_id"), str)
            and row.get("reviewer_id") not in ("", "pending")
            and row.get("object_identifiable") in ANNOTATION_DECISIONS
            and isinstance(row.get("note"), str)
            for row in rows
        )
    )
    final = _final_annotation_decisions(manifest, annotations)
    if complete:
        final.update(
            {
                str(row["original_review_id"]): str(
                    row["object_identifiable"]
                )
                for row in rows
            }
        )
    counts = {
        value: list(final.values()).count(value)
        for value in ANNOTATION_DECISIONS
    }
    passed = complete and counts["no"] == 0 and counts["uncertain"] == 0
    status = "passed" if passed else ("failed" if complete else "not_evaluated")
    reason = (
        "all original failures became identifiable under the frozen causal context"
        if passed
        else (
            "at least one context repair decision is not yes"
            if complete
            else "context repair human review is incomplete"
        )
    )
    return {
        "artifact_version": 1,
        "kind": "target_visibility_context_repair_gate",
        "audit_manifest_sha256": visibility_manifest_sha256(manifest),
        "repair_artifact_sha256": _json_sha256(artifact),
        "visibility_gate": {
            "status": status,
            "passed": passed,
            "final_decision_counts": {**counts, "pending": 0},
            "reviewed_repair_count": len(rows),
            "render_profile": CONTEXT_RENDER_PROFILE,
            "criterion": "all 100 audit samples end as yes",
            "reason": reason,
        },
        "object_lane": {
            "status": "eligible" if passed else "stopped",
            "reason": reason,
        },
    }


def context_repair_review_html(artifact: Mapping[str, object]) -> str:
    """Render a blinded browser review for the failed original crops."""

    rows = artifact.get("reviews")
    if not isinstance(rows, list) or not rows:
        raise ValueError("context repair review requires a non-empty queue")
    payload = json.dumps(artifact, sort_keys=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    storage_digest = _json_sha256(artifact)
    return f"""<!doctype html><meta charset="utf-8"><title>Visibility context repair</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#171717;background:#fafafa}}
main{{background:white;border:1px solid #ccc;border-radius:10px;padding:1.25rem}}h1{{margin-top:0}}
#crop{{display:block;width:min(720px,100%);height:auto;margin:1rem auto;border:1px solid #999}}
.choices,.navigation,.export{{display:flex;flex-wrap:wrap;gap:.6rem;margin:.8rem 0}}button,input{{font:inherit;padding:.65rem}}
.choice[aria-pressed="true"]{{outline:3px solid #2463eb;background:#e8efff}}textarea{{width:100%;min-height:4rem;box-sizing:border-box}}
.muted{{color:#555}}code{{overflow-wrap:anywhere}}
</style><main>
<h1>Blinded causal-context repair review</h1>
<p>Each image starts with the exact original crop, followed by four larger causal crops ordered from oldest to newest. Choose “yes” only if the handled object is identifiable in at least one panel. Choose “no” when it remains absent, missed, blocked, too small, or too blurred. Choose “uncertain” rather than inferring from the hand motion or task.</p>
<label>Reviewer ID <input id="reviewer" autocomplete="off" placeholder="required before completion"></label>
<p><strong id="progress">0 / {len(rows)}</strong> · <code id="sample"></code></p>
<img id="crop" alt="Exact original crop and four causal context crops">
<div class="choices" role="group" aria-label="Object identifiable">
  <button class="choice" data-value="yes">Yes (Y)</button>
  <button class="choice" data-value="no">No (N)</button>
  <button class="choice" data-value="uncertain">Uncertain (U)</button>
</div>
<label>Optional note<textarea id="note"></textarea></label>
<div class="navigation"><button id="back">← Back</button><button id="next">Next →</button></div>
<div class="export"><button id="download">Download completed repair</button></div>
<p class="muted" id="status">Complete all {len(rows)} decisions and enter a reviewer ID.</p>
</main>
<script type="application/json" id="artifact">{payload}</script>
<script>
(() => {{
  const artifact = JSON.parse(document.getElementById("artifact").textContent);
  const rows = artifact.reviews;
  const storageKey = "har-visibility-context-repair-{storage_digest}";
  let index = 0;
  const crop = document.getElementById("crop");
  const note = document.getElementById("note");
  const reviewer = document.getElementById("reviewer");
  const status = document.getElementById("status");
  try {{
    const saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}") || {{}};
    reviewer.value = typeof saved.reviewer_id === "string" ? saved.reviewer_id : "";
    rows.forEach(row => {{
      const prior = saved.rows?.[row.review_id];
      if (prior && ["yes", "no", "uncertain"].includes(prior.object_identifiable)) {{
        row.object_identifiable = prior.object_identifiable; row.status = "completed";
        row.note = typeof prior.note === "string" ? prior.note : "";
      }}
    }});
  }} catch (_) {{}}
  const save = () => {{
    try {{ localStorage.setItem(storageKey, JSON.stringify({{
      reviewer_id: reviewer.value,
      rows: Object.fromEntries(rows.map(row => [row.review_id, {{object_identifiable: row.object_identifiable, note: row.note || ""}}]))
    }})); }} catch (_) {{}}
  }};
  const completed = () => rows.filter(row => ["yes", "no", "uncertain"].includes(row.object_identifiable)).length;
  function render() {{
    const row = rows[index];
    crop.src = row.media_path;
    document.getElementById("sample").textContent = row.review_id;
    document.getElementById("progress").textContent = `${{completed()}} / ${{rows.length}} · sample ${{index + 1}}`;
    note.value = row.note || "";
    document.querySelectorAll(".choice").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.value === row.object_identifiable)));
    document.getElementById("back").disabled = index === 0;
    document.getElementById("next").disabled = index === rows.length - 1;
  }}
  function choose(value) {{
    rows[index].object_identifiable = value; rows[index].status = "completed"; save();
    if (index < rows.length - 1) index += 1; render();
  }}
  document.querySelectorAll(".choice").forEach(button => button.addEventListener("click", () => choose(button.dataset.value)));
  note.addEventListener("input", () => {{ rows[index].note = note.value; save(); }});
  reviewer.addEventListener("input", save);
  document.getElementById("back").addEventListener("click", () => {{ if (index > 0) index -= 1; render(); }});
  document.getElementById("next").addEventListener("click", () => {{ if (index < rows.length - 1) index += 1; render(); }});
  document.getElementById("download").addEventListener("click", () => {{
    const reviewerId = reviewer.value.trim();
    if (completed() !== rows.length || !reviewerId) {{ status.textContent = "Every decision and a reviewer ID are required."; return; }}
    rows.forEach(row => {{ row.reviewer_type = "human"; row.reviewer_id = reviewerId; row.status = "completed"; }});
    artifact.evidence_level = "human_review_completed";
    const blob = new Blob([JSON.stringify(artifact, null, 2) + "\\n"], {{type: "application/json"}});
    const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "visibility_context_repair.completed.json"; link.click(); URL.revokeObjectURL(link.href);
    status.textContent = "Downloaded completed repair evidence.";
  }});
  document.addEventListener("keydown", event => {{
    if (event.target === note || event.target === reviewer) return;
    const key = event.key.toLowerCase();
    if (key === "y") choose("yes"); else if (key === "n") choose("no"); else if (key === "u") choose("uncertain");
    else if (key === "arrowleft" && index > 0) {{ index -= 1; render(); }}
    else if (key === "arrowright" && index < rows.length - 1) {{ index += 1; render(); }}
  }});
  render();
}})();
</script>"""


def _decode_causal_view_prefix(video: Path, crop: tuple[int, int, int, int], start: float, stop: float) -> np.ndarray:
    """Decode no later than ``stop``; unlike general RGB helpers, never widen it."""

    if stop <= start:
        raise ValueError("causal crop decode has an empty prefix")
    width, height, x0, y0 = crop
    command = [
        "ffmpeg", "-v", "error", "-ss", f"{start:.6f}", "-t", f"{stop - start:.6f}",
        "-i", str(video), "-vf", f"crop={width}:{height}:{x0}:{y0},fps={CROP_FPS}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    return np.frombuffer(raw, np.uint8, count=count * frame_bytes).reshape(count, height, width, 3)


def source_video_inventory(
    manifest: Mapping[str, object],
    *,
    video_root: Path | None = None,
    recordings: Iterable[str] | None = None,
) -> list[dict]:
    """Check every required source video once and report all failures together."""

    validate_development_visibility_manifest(manifest)
    selected_recordings = None if recordings is None else set(recordings)
    requirements: dict[str, dict] = {}
    sample_counts = Counter()
    for sample in manifest.get("samples", []):
        recording = str(sample["recording"])
        if selected_recordings is not None and recording not in selected_recordings:
            continue
        video_meta = sample["source"].get("video")
        if not isinstance(video_meta, dict) or not isinstance(video_meta.get("sha256"), str):
            raise ValueError(f"{sample['sample_id']}: cache sidecar lacks source-video provenance")
        recorded_path = Path(video_meta.get("path", ""))
        path = Path(video_root) / recorded_path.name if video_root is not None else recorded_path
        requirement = {
            "recording": recording,
            "path": str(path),
            "expected_sha256": video_meta["sha256"],
            "expected_bytes": int(video_meta.get("bytes", 0)),
        }
        previous = requirements.setdefault(recording, requirement)
        if previous != requirement:
            raise ValueError(f"{recording}: samples disagree about source-video provenance")
        sample_counts[recording] += 1

    inventory = []
    for recording in sorted(requirements):
        row = dict(requirements[recording])
        path = Path(row["path"])
        row["sample_count"] = int(sample_counts[recording])
        if not path.is_file():
            row["status"] = "missing"
        else:
            actual = sha256_file(path)
            row["actual_sha256"] = actual
            row["status"] = "available" if actual == row["expected_sha256"] else "hash_mismatch"
        inventory.append(row)
    return inventory


def validate_development_visibility_manifest(manifest: Mapping[str, object]) -> None:
    """Reject media requests outside the registered development-only audit."""

    if manifest.get("kind") != MANIFEST_KIND:
        raise ValueError("visibility recovery requires a registered target-visibility manifest")
    policy = manifest.get("selection_policy")
    if not isinstance(policy, Mapping) or any(
        policy.get(name) is not False
        for name in (
            "selection_arrays_opened",
            "protected_final_arrays_opened",
            "protected_final_media_opened",
            "future_frames_opened",
        )
    ):
        raise ValueError("visibility manifest violates the development-only media contract")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("visibility manifest has no audit samples")
    sample_ids = [sample.get("sample_id") for sample in samples]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise ValueError("visibility manifest requires non-empty sample IDs")
    review_ids = [visibility_review_id(sample_id) for sample_id in sample_ids]
    if len(set(sample_ids)) != len(sample_ids) or len(set(review_ids)) != len(review_ids):
        raise ValueError("visibility manifest sample and review IDs must be unique")
    for sample in samples:
        recording = str(sample.get("recording", ""))
        subject = recording[:3]
        if subject in PROTECTED_FINAL_SUBJECTS:
            raise ValueError(f"{recording}: visibility recovery refuses a protected-final subject")
        if recording not in DEVELOPMENT_RECORDINGS:
            raise ValueError(f"{recording}: visibility recovery refuses an unknown development recording")
        if sample.get("role") not in AUDIT_ROLES:
            raise ValueError(f"{recording}: visibility recovery requires a development role")
        if sample.get("class_id") not in TARGET_CLASS_IDS:
            raise ValueError(f"{recording}: visibility recovery requires a target class")
        update_index = sample.get("cache_update_index")
        expected_sample_id = (
            f"{recording}-u{update_index:05d}-c{sample['class_id']}"
            if isinstance(update_index, int) and not isinstance(update_index, bool)
            else None
        )
        if sample.get("sample_id") != expected_sample_id:
            raise ValueError(f"{recording}: visibility recovery rejects an invalid sample ID")


def _causal_decode_bounds(sample: Mapping[str, object]) -> tuple[float, float, int]:
    frame = sample["causal_frames"]
    update_time = float(sample["update_rgb_time_seconds"])
    max_upper = float(frame["max_upper_bound_seconds"])
    if max_upper > update_time + 1e-9:
        raise ValueError(f"{sample['sample_id']}: refusing future-frame crop rendering")
    decode_start = max(0.0, math.floor(update_time / 60.0) * 60.0 - 1.0)
    newest = int(frame["frame_indices"][-1])
    decode_stop = min(update_time, decode_start + (newest + 1) / CROP_FPS)
    return decode_start, decode_stop, newest


def render_blinded_causal_crop_subset(
    manifest: Mapping[str, object],
    output_dir: Path,
    *,
    recordings: Iterable[str],
    video_root: Path | None = None,
) -> dict:
    """Render a recording subset without requiring every audit video at once."""

    from PIL import Image, ImageDraw

    selected_recordings = set(recordings)
    inventory = source_video_inventory(
        manifest,
        video_root=video_root,
        recordings=selected_recordings,
    )
    failures = [row for row in inventory if row["status"] != "available"]
    if failures:
        detail = "; ".join(
            f"{row['recording']}={row['status']} ({row['path']})" for row in failures
        )
        raise ValueError(f"source-video preflight failed: {detail}")
    videos = {row["recording"]: Path(row["path"]) for row in inventory}

    output_dir = Path(output_dir)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for sample in manifest["samples"]:
        recording = str(sample["recording"])
        if recording not in selected_recordings:
            continue
        video_meta = sample["source"]["video"]
        decode_start, decode_stop, newest = _causal_decode_bounds(sample)
        info = video_meta.get("ffprobe", {})
        width, height = int(info["width"]), int(info["height"])
        frames = _decode_causal_view_prefix(
            videos[recording],
            view_crop(width, height, "overhead"),
            decode_start,
            decode_stop,
        )
        if newest < 0 or newest >= len(frames):
            raise ValueError(f"{sample['sample_id']}: causal decoder did not reproduce selected frame index")
        center = sample["crop_localization"]["center_norm"]
        crop = square_crop(
            frames[newest],
            float(center[0]) * (width // 2),
            float(center[1]) * (height // 2),
            CROP_SIDE,
        )
        image = Image.fromarray(crop)
        drawer = ImageDraw.Draw(image)
        drawer.rectangle((0, 0, image.width, 16), fill=(0, 0, 0))
        review_id = visibility_review_id(str(sample["sample_id"]))
        drawer.text((3, 2), review_id, fill=(255, 255, 255))
        path = crops_dir / f"{review_id}.jpg"
        image.save(path, quality=92)
        rendered.append(
            {
                "sample_id": sample["sample_id"],
                "review_id": review_id,
                "sha256": sha256_file(path),
            }
        )
    return {
        "manifest_sha256": visibility_manifest_sha256(manifest),
        "recordings": sorted(selected_recordings),
        "rendered": rendered,
    }


def _context_indices(
    sample: Mapping[str, object], newest: int
) -> tuple[list[int], list[float]]:
    if newest < max(CONTEXT_FRAME_LAGS):
        raise ValueError(f"{sample['sample_id']}: causal context is too short")
    decode_start, _, _ = _causal_decode_bounds(sample)
    indices = [newest - lag for lag in CONTEXT_FRAME_LAGS]
    upper_bounds = [decode_start + (index + 1) / CROP_FPS for index in indices]
    update_time = float(sample["update_rgb_time_seconds"])
    if any(value > update_time + 1e-9 for value in upper_bounds):
        raise ValueError(f"{sample['sample_id']}: context includes a future frame")
    return indices, upper_bounds


def render_blinded_causal_context_subset(
    manifest: Mapping[str, object],
    output_dir: Path,
    *,
    recordings: Iterable[str],
    video_root: Path | None = None,
) -> dict:
    """Render four larger strictly trailing crops."""

    from PIL import Image, ImageDraw

    selected_recordings = set(recordings)
    inventory = source_video_inventory(
        manifest,
        video_root=video_root,
        recordings=selected_recordings,
    )
    failures = [row for row in inventory if row["status"] != "available"]
    if failures:
        detail = "; ".join(
            f"{row['recording']}={row['status']} ({row['path']})"
            for row in failures
        )
        raise ValueError(f"source-video preflight failed: {detail}")
    videos = {row["recording"]: Path(row["path"]) for row in inventory}

    output_dir = Path(output_dir)
    composites_dir = output_dir / "context_crops"
    frames_dir = output_dir / "context_frames"
    composites_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for sample in manifest["samples"]:
        recording = str(sample["recording"])
        if recording not in selected_recordings:
            continue
        video_meta = sample["source"]["video"]
        decode_start, decode_stop, newest = _causal_decode_bounds(sample)
        info = video_meta.get("ffprobe", {})
        width, height = int(info["width"]), int(info["height"])
        overhead = view_crop(width, height, "overhead")
        frames = _decode_causal_view_prefix(
            videos[recording],
            overhead,
            decode_start,
            decode_stop,
        )
        indices, upper_bounds = _context_indices(sample, newest)
        if indices[-1] >= len(frames):
            raise ValueError(
                f"{sample['sample_id']}: causal decoder did not reproduce context"
            )
        center = sample["crop_localization"]["center_norm"]
        review_id = visibility_context_review_id(str(sample["sample_id"]))
        canvas = Image.new(
            "RGB",
            (CONTEXT_CANVAS_SIDE, CONTEXT_CANVAS_SIDE),
            color=(255, 255, 255),
        )
        frame_records = []
        for position, (index, upper_bound) in enumerate(
            zip(indices, upper_bounds, strict=True)
        ):
            crop = square_crop(
                frames[index],
                float(center[0]) * overhead[0],
                float(center[1]) * overhead[1],
                CONTEXT_CROP_SIDE,
            )
            image = Image.fromarray(crop)
            frame_path = frames_dir / f"{review_id}-f{position}.jpg"
            image.save(frame_path, quality=94)
            canvas.paste(
                image,
                (
                    (position % 2) * CONTEXT_CROP_SIDE,
                    (position // 2) * CONTEXT_CROP_SIDE,
                ),
            )
            frame_records.append(
                {
                    "position": position,
                    "frame_index": index,
                    "upper_bound_seconds": upper_bound,
                    "path": (Path("context_frames") / frame_path.name).as_posix(),
                    "sha256": sha256_file(frame_path),
                }
            )
        drawer = ImageDraw.Draw(canvas)
        drawer.rectangle((0, 0, canvas.width, 18), fill=(0, 0, 0))
        drawer.text(
            (3, 3),
            f"{review_id}  oldest to newest",
            fill=(255, 255, 255),
        )
        composite_path = composites_dir / f"{review_id}.jpg"
        canvas.save(composite_path, quality=94)
        rendered.append(
            {
                "sample_id": sample["sample_id"],
                "review_id": review_id,
                "path": (Path("context_crops") / composite_path.name).as_posix(),
                "sha256": sha256_file(composite_path),
                "source_video_sha256": video_meta["sha256"],
                "decode_start_seconds": decode_start,
                "decode_stop_seconds": decode_stop,
                "no_future_frame": True,
                "frame_records": frame_records,
            }
        )
    return {
        "manifest_sha256": visibility_manifest_sha256(manifest),
        "render_profile": CONTEXT_RENDER_PROFILE,
        "recordings": sorted(selected_recordings),
        "rendered": rendered,
    }


def finalize_blinded_causal_crops(
    manifest: Mapping[str, object],
    output_dir: Path,
    *,
    video_root_override_used: bool,
) -> dict:
    """Assemble the complete contact sheet from resumably rendered crop files."""

    from PIL import Image, ImageDraw

    validate_development_visibility_manifest(manifest)
    output_dir = Path(output_dir)
    tiles = []
    records = []
    missing = []
    for sample in manifest["samples"]:
        review_id = visibility_review_id(str(sample["sample_id"]))
        path = output_dir / "crops" / f"{review_id}.jpg"
        legacy = output_dir / "crops" / f"{sample['sample_id']}.jpg"
        if not path.is_file() and legacy.is_file():
            image = Image.open(legacy).convert("RGB")
            drawer = ImageDraw.Draw(image)
            drawer.rectangle((0, 0, image.width, 16), fill=(0, 0, 0))
            drawer.text((3, 2), review_id, fill=(255, 255, 255))
            image.save(path, quality=92)
            legacy.unlink()
        if not path.is_file():
            missing.append(sample["sample_id"])
            continue
        image = Image.open(path).convert("RGB")
        if image.size != (CROP_SIDE, CROP_SIDE):
            raise ValueError(f"{path}: rendered crop size drifted")
        tiles.append(image.copy())
        decode_start, decode_stop, _ = _causal_decode_bounds(sample)
        records.append(
            {
                "sample_id": sample["sample_id"],
                "review_id": review_id,
                "path": (Path("crops") / path.name).as_posix(),
                "sha256": sha256_file(path),
                "source_video_sha256": sample["source"]["video"]["sha256"],
                "decode_start_seconds": decode_start,
                "decode_stop_seconds": decode_stop,
                "no_future_frame": True,
            }
        )
    if missing:
        raise ValueError(
            f"cannot finalize visibility media: {len(missing)} crop(s) are missing; first={missing[0]}"
        )
    if not tiles:
        raise ValueError("cannot finalize an empty visibility packet")

    columns = 5
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new("RGB", (columns * CROP_SIDE, rows * CROP_SIDE), color=(255, 255, 255))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * CROP_SIDE, (index // columns) * CROP_SIDE))
    sheet_path = output_dir / "visibility_contact_sheet.jpg"
    sheet.save(sheet_path, quality=92)
    annotation_path = output_dir / "visibility_annotation_review.html"
    annotation_path.write_text(annotation_review_html(manifest))
    media = {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "phase38_target_visibility_review_media",
        "audit_manifest_sha256": visibility_manifest_sha256(manifest),
        "labels_blinded_in_images": True,
        "raw_future_frames_written": False,
        "video_root_override_used": video_root_override_used,
        "crops": records,
        "contact_sheet": {"path": sheet_path.name, "sha256": sha256_file(sheet_path)},
        "annotation_review": {
            "path": annotation_path.name,
            "sha256": sha256_file(annotation_path),
        },
    }
    atomic_write_json(output_dir / "visibility_review_media.json", media)
    (output_dir / "visibility_audit_review.html").write_text(
        review_html(manifest, media_available=True)
    )
    return media


def finalize_blinded_causal_context(
    manifest: Mapping[str, object],
    output_dir: Path,
    *,
    video_root_override_used: bool,
) -> dict:
    """Bind every context composite and frame into one portable receipt."""

    from PIL import Image

    validate_development_visibility_manifest(manifest)
    output_dir = Path(output_dir)
    records = []
    tiles = []
    for sample in manifest["samples"]:
        review_id = visibility_context_review_id(str(sample["sample_id"]))
        composite = output_dir / "context_crops" / f"{review_id}.jpg"
        if not composite.is_file():
            raise ValueError(f"context crop is missing: {composite}")
        image = Image.open(composite).convert("RGB")
        if image.size != (CONTEXT_CANVAS_SIDE, CONTEXT_CANVAS_SIDE):
            raise ValueError(f"{composite}: context canvas size drifted")
        decode_start, decode_stop, newest = _causal_decode_bounds(sample)
        indices, upper_bounds = _context_indices(sample, newest)
        frame_records = []
        for position, (index, upper_bound) in enumerate(
            zip(indices, upper_bounds, strict=True)
        ):
            frame = output_dir / "context_frames" / f"{review_id}-f{position}.jpg"
            if not frame.is_file():
                raise ValueError(f"context frame is missing: {frame}")
            if Image.open(frame).size != (CONTEXT_CROP_SIDE, CONTEXT_CROP_SIDE):
                raise ValueError(f"{frame}: context frame size drifted")
            frame_records.append(
                {
                    "position": position,
                    "frame_index": index,
                    "upper_bound_seconds": upper_bound,
                    "path": (Path("context_frames") / frame.name).as_posix(),
                    "sha256": sha256_file(frame),
                }
            )
        records.append(
            {
                "sample_id": sample["sample_id"],
                "review_id": review_id,
                "path": (Path("context_crops") / composite.name).as_posix(),
                "sha256": sha256_file(composite),
                "source_video_sha256": sample["source"]["video"]["sha256"],
                "decode_start_seconds": decode_start,
                "decode_stop_seconds": decode_stop,
                "no_future_frame": True,
                "frame_records": frame_records,
            }
        )
        tiles.append(image.resize((256, 256)))
    media = {
        "artifact_version": 1,
        "kind": "target_visibility_context_review_media",
        "audit_manifest_sha256": visibility_manifest_sha256(manifest),
        "render_profile": {
            "id": CONTEXT_RENDER_PROFILE,
            "frames": len(CONTEXT_FRAME_LAGS),
            "frame_lags_at_6hz": list(CONTEXT_FRAME_LAGS),
            "crop_side": CONTEXT_CROP_SIDE,
            "oldest_to_newest": True,
            "strictly_causal": True,
        },
        "video_root_override_used": bool(video_root_override_used),
        "crops": records,
    }
    atomic_write_json(output_dir / "visibility_context_review_media.json", media)
    columns = 5
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new(
        "RGB", (columns * 256, rows * 256), color=(255, 255, 255)
    )
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 256, (index // columns) * 256))
    sheet.save(output_dir / "visibility_context_contact_sheet.jpg", quality=90)
    return media


def render_blinded_causal_crops(
    manifest: Mapping[str, object], output_dir: Path, *, video_root: Path | None = None
) -> dict:
    """Render selected causal crops and a contact sheet when their source videos exist.

    Labels are deliberately omitted from the image pixels.  The text overlay is
    only the opaque sample ID needed to connect a human annotation to the manifest.
    """

    recordings = {str(sample["recording"]) for sample in manifest["samples"]}
    render_blinded_causal_crop_subset(
        manifest,
        output_dir,
        recordings=recordings,
        video_root=video_root,
    )
    return finalize_blinded_causal_crops(
        manifest,
        output_dir,
        video_root_override_used=video_root is not None,
    )


def generate_packet(
    *,
    cache_root: Path,
    data_root: Path,
    entries: Iterable[Mapping[str, object]],
    sequence_index_sha256: str,
    output_dir: Path,
    maximum_per_class: int = 25,
    seed: int = 3801,
) -> dict:
    """Create manifest, standalone review sheet, and pending annotation template."""

    cache_root, data_root, output_dir = Path(cache_root), Path(data_root), Path(output_dir)
    cache_contract = _cache_contract(cache_root, sequence_index_sha256)
    candidates, collection = collect_candidates(cache_root, data_root, entries, sequence_index_sha256)
    selected = balanced_sample(candidates, maximum_per_class, seed)
    manifest = build_manifest(
        candidates=candidates,
        selected=selected,
        cache_contract=cache_contract,
        collection=collection,
        maximum_per_class=maximum_per_class,
        seed=seed,
    )
    manifest_path = output_dir / "visibility_audit_manifest.json"
    atomic_write_json(manifest_path, manifest)
    (output_dir / "visibility_audit_review.html").parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "visibility_audit_review.html").write_text(review_html(manifest))
    atomic_write_json(
        output_dir / "visibility_annotations.template.json",
        annotation_template(manifest, _json_sha256(manifest)),
    )
    return manifest
