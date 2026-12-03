"""Deterministic capture and machine-verifiable evidence for the G2-A pilot.

The module uses JSON artifacts and fixed numerical recipes, but never treats
stored rows or summaries as proof. Production validation reopens receipt-bound
MP4/BVH capture, strictly reloads the registered encoders, and replays every
scientific result. Nothing here records media or authorizes training.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .evidence import EvidenceError, sha256_file, write_once_json


SUBJECTS = ("N01", "N02")
SESSION = "session_01"
CLASSES = (2, 3, 8, 9)
REGIONS = ("north_west", "north_east", "south_west", "south_east")
CLASS_INFO = {
    2: ("take", "screwdriver"),
    3: ("put_down", "screwdriver"),
    8: ("take", "component"),
    9: ("put_down", "component"),
}
SCHEMA_VERSION = 2
RECIPE = {
    "name": "balanced_multinomial_linear_v1",
    "standardize": True,
    "learning_rate": 0.08,
    "iterations": 600,
    "l2": 0.001,
    "class_order": list(CLASSES),
}
ANNOTATION_FIELDS = {
    "schema_version", "event_id", "subject", "session", "recording",
    "observed_object", "frames", "state_transitions", "visibility",
    "causal_annotation", "annotator", "adjudication",
}
FRAME_FIELDS = {"event_onset", "decision_frame", "event_offset"}
VISIBILITY_FIELDS = {
    "object", "contact", "release_surface", "usable", "missingness_reason",
}
VISIBILITY_REASONS = {
    None, "blur", "hand_occlusion", "object_occlusion", "out_of_frame",
    "synchronization", "other",
}
ORACLE_FEATURE_SCHEMA = {
    "object_identity": ["screwdriver", "component"],
    "causal_hand_object_state": ["no_contact", "contact", "grasped", "released"],
    "visibility": ["object", "contact", "release_surface"],
}
ORACLE_FEATURE_LENGTH = 9
FEATURE_CACHE_FIELDS = {
    "schema_version", "artifact_type", "encoder", "encoder_provenance",
    "extraction_receipt", "source_hashes", "frame_timestamp_mappings", "rows",
    "feature_length", "protected_final_excluded", "legacy_arrays_excluded",
    "training_authorized",
}
FEATURE_ROW_FIELDS = {
    "event_id", "subject", "session", "source_rgb_path", "source_rgb_sha256",
    "source_frame", "feature_timestamp", "causal_cutoff_timestamp", "features",
    "input_recipe", "model_input_fields", "scene",
    "object_location", "balanced_block",
    "protected_final_excluded",
}
FEATURE_MODEL_INPUT_FIELDS = ["rgb_frame"]
RGB_CAPTURE_FORMAT = "mp4_video_v1"
RGB_LAYOUT = "single_camera_rgb_v1"
SKELETON_CAPTURE_FORMAT = "bvh_v1"
DINO_INPUT_RECIPE = "full_rgb_frame_at_observed_causal_decision_frame_v2"
DINO_FEATURE_LENGTH = 7680
SYNC_RECIPE = "pulse_frame_anchor_v1"
MAX_SYNC_RESIDUAL_SECONDS = 0.020
PRIVATE_TEST_ENCODER_PROVENANCE = {
    "contract": "private_in_memory_test_only_v1",
    "file_sha256": {},
}
SKELETON_MODEL_HASHES = {
    "endpoint_checkpoint": "eb2f705a844917e7f62a70c25e3672ea48f9149c72a265c3d65064af6f683b70",
    "endpoint_config": "c0f6b108a74443a24e81889554b350d234659ab0bed38efc7b5038e0c1140c01",
    "temporal_checkpoint": "bbfa2bc448c188383eb5b6df93f63802cb3ae0468bc01a09a1d8ccd00eed159e",
    "temporal_config": "05cc1fd18556293fdb9dd1a66782c1705c74fc5dddd392fff1380cbb52b8b38d",
    "classes": "5c9171a428b174d206969934de692eee51353134069565e4ad598f8a1e994566",
    "parents": "aa5104991c3e1596479470c95c40741deccf050630e2af63091cfee150b00149",
}
SKELETON_MODEL_FIELDS = tuple(SKELETON_MODEL_HASHES)
BUILDER_FILES = (
    "scripts/g2a_build_dinov2_cache.py",
    "scripts/g2a_build_skeleton_endpoint.py",
    "src/har/bvh.py",
    "src/har/causal_seg.py",
    "src/har/g2a_evidence.py",
    "src/har/embed.py",
    "src/har/graph.py",
    "src/har/model.py",
    "src/har/prepare_data.py",
    "src/har/rgb.py",
    "src/har/stream_eval.py",
)
SHORTCUT_RECIPE = {
    "name": "balanced_block_centroid_permutation_v1",
    "folds": 4,
    "permutations": 199,
    "chance_tolerance": 0.10,
    "seed_namespace": "g2a:shortcut:v1",
    "target_labels_used_as_features": False,
}
CONTROL_RECIPE = {
    "name": "stratified_object_correspondence_controls_v2",
    "seed_namespace": "g2a:control:v2",
    "shuffle_strata": ["subject", "session", "causal_hand_object_state"],
    "within_session_shuffle_changed_fraction": {
        "minimum": 0.25,
        "maximum": 0.75,
    },
    "matched_wrong_object": "always_opposite_observed_object",
    "matched_wrong_object_changed_fraction": 1.0,
}
OBSERVED_OBJECT_COUNT_BAND = {"minimum": 16, "maximum": 24, "total": 40}


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


def _load_json(path: Path) -> Any:
    path = Path(path)
    if path.is_symlink():
        raise EvidenceError(f"symlink is not allowed: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"invalid JSON {path}: {exc}") from exc


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    write_once_json(path, json.loads(canonical_json(value)))


def _record(base: Path, path: Path) -> dict[str, str]:
    base = Path(base).resolve()
    path = Path(path)
    if path.is_symlink():
        raise EvidenceError(f"symlink is not allowed: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise EvidenceError(f"required evidence file is missing: {path}") from exc
    if base != resolved and base not in resolved.parents:
        raise EvidenceError(f"path escapes evidence root: {path}")
    if not resolved.is_file():
        raise EvidenceError(f"expected a regular file: {path}")
    return {"path": resolved.relative_to(base).as_posix(), "sha256": sha256_file(resolved)}


def _validate_records(base: Path, records: Any) -> list[Path]:
    if not isinstance(records, list) or not records:
        raise EvidenceError("source_hashes must be a nonempty array")
    paths: list[Path] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            raise EvidenceError("source hash records require only path and sha256")
        rel = record["path"]
        if not isinstance(rel, str) or rel in seen or Path(rel).is_absolute():
            raise EvidenceError(f"invalid or duplicate source path: {rel!r}")
        seen.add(rel)
        path = Path(base) / rel
        actual = _record(base, path)["sha256"]
        if actual != record["sha256"]:
            raise EvidenceError(f"source hash drift: {rel}")
        paths.append(path.resolve())
    return paths


def _provenance(kind: str, source_hashes: list[dict[str, str]], argv: Sequence[str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": kind,
        "source_hashes": source_hashes,
        "invocation": {"argv": list(argv), "recipe": kind + "_v1"},
        "subject_roles": {"N01": "g2a_capture_subject", "N02": "g2a_capture_subject"},
        "protected_final_excluded": True,
        "legacy_arrays_excluded": True,
        "training_authorized": False,
    }


def prepare_capture(root: Path, repository_root: Path, *, seed: int = 20260729) -> dict[str, Any]:
    """Create deterministic schedules and draft-only templates in a new root."""

    root = Path(root)
    repository_root = Path(repository_root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise EvidenceError(f"capture target must be absent or empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    contracts = {
        name: _record(repository_root, repository_root / rel)
        for name, rel in {
            "plan": ".plans/2026-07-29_har_learned_merger_final_accuracy_closeout.html",
            "protocol": "docs/model_recovery/object_contact_pilot_protocol.md",
            "annotation_schema": "docs/model_recovery/object_contact_annotation_schema.json",
            "session_manifest_schema": "docs/model_recovery/g2a_session_manifest_schema.json",
            "shortcut_recipe": "docs/model_recovery/g2a_shortcut_recipe.json",
        }.items()
    }
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "registered",
        "stage": "G2-A",
        "subjects": list(SUBJECTS),
        "sessions": [SESSION],
        "events_per_subject": 40,
        "events_per_class_per_subject": 10,
        "double_annotation_count": 32,
        "eventual_six_subject_double_annotation_count": 96,
        "observed_object_count_band_per_subject": dict(
            OBSERVED_OBJECT_COUNT_BAND
        ),
        "negative_control_recipe": CONTROL_RECIPE,
        "schedule_seed": seed,
        "source_contracts": contracts,
        "protected_final_excluded": True,
        "legacy_arrays_excluded": True,
        "training_authorized": False,
    }
    _write_once(root / "protocol.json", protocol)
    all_rows: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        session = root / "subjects" / subject / SESSION
        (session / "annotations").mkdir(parents=True)
        rng = random.Random(_seed(f"g2a:{seed}:{subject}"))
        rows = []
        previous: list[int] | None = None
        for block in range(1, 11):
            order = list(CLASSES)
            while True:
                rng.shuffle(order)
                if order != list(CLASSES) and order != previous:
                    break
            previous = list(order)
            screwdriver_regions = list(REGIONS)
            component_regions = list(REGIONS)
            rng.shuffle(screwdriver_regions)
            rng.shuffle(component_regions)
            for position, class_id in enumerate(order, 1):
                ordinal = (block - 1) * 4 + position
                verb, obj = CLASS_INFO[class_id]
                row = {
                    "event_id": f"{subject}_S01_E{ordinal:03d}",
                    "subject": subject,
                    "session": 1,
                    "block": block,
                    "block_position": position,
                    "class_id": class_id,
                    "verb": verb,
                    "object": obj,
                    "screwdriver_region": screwdriver_regions[position - 1],
                    "component_region": component_regions[position - 1],
                }
                rows.append(row)
                all_rows.append(row)
        _write_once(session / "schedule.json", {
            "schema_version": SCHEMA_VERSION, "status": "frozen", "rows": rows,
            "protected_final_excluded": True,
        })
        _write_once(session / "session_manifest.draft.json", {
            "schema_version": SCHEMA_VERSION, "status": "DRAFT_NOT_EVIDENCE",
            "subject": subject, "session": SESSION,
            "instructions": "Rename and complete only after real synchronized capture.",
            "schedule_sha256": sha256_file(session / "schedule.json"),
            "recording_id": None, "scene_id": None,
            "rgb_capture": {
                "format": RGB_CAPTURE_FORMAT, "layout": RGB_LAYOUT,
                "path": None, "frame_count": None, "width": None, "height": None,
            },
            "skeleton_capture": {
                "format": SKELETON_CAPTURE_FORMAT, "path": None,
                "frame_count": None,
            },
            "rgb_files": [], "skeleton_files": [], "source_timestamps": {},
            "monotonic_capture_clock": None, "camera_transform": None,
            "skeleton_transform": None, "frame_rates": None,
            "dropped_frames": None, "synchronization": None,
            "causal_visibility_checked": None,
        })
        _write_once(session / "annotations" / "events.draft.json", {
            "schema_version": SCHEMA_VERSION, "status": "DRAFT_NOT_EVIDENCE",
            "events": [{"event_id": row["event_id"], "annotation": None} for row in rows],
        })
    selected = []
    by_stratum: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in all_rows:
        by_stratum[(row["subject"], row["class_id"])].append(row["event_id"])
    for key in sorted(by_stratum):
        rng = random.Random(_seed(f"g2a:double:{seed}:{key[0]}:{key[1]}"))
        selected.extend(sorted(rng.sample(by_stratum[key], 4)))
    rng = random.Random(_seed(f"g2a:assignments:{seed}"))
    primary = list(selected)
    secondary = list(selected)
    rng.shuffle(primary)
    rng.shuffle(secondary)
    if primary == secondary:
        secondary = secondary[1:] + secondary[:1]
    qa = root / "qa"
    qa.mkdir()
    common = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen",
        "labels_revealed": False,
        "target_labels_included": False,
        "assignment_fields": ["event_id"],
        "hidden_schedule_fields": ["class_id", "verb", "object"],
    }
    _write_once(qa / "primary_assignments.json", {**common, "role": "primary", "event_ids": primary})
    _write_once(qa / "secondary_assignments.json", {**common, "role": "secondary", "event_ids": secondary})
    _write_once(qa / "double_annotation_assignments.json", {
        **common, "event_ids": sorted(selected), "events_per_subject_class": 4,
        "primary_sha256": sha256_file(qa / "primary_assignments.json"),
        "secondary_sha256": sha256_file(qa / "secondary_assignments.json"),
    })
    (root / "receipts").mkdir()
    return protocol


REGISTERED_PLAN_PATHS = (
    "protocol.json",
    "subjects/N01/session_01/schedule.json",
    "subjects/N02/session_01/schedule.json",
    "qa/primary_assignments.json",
    "qa/secondary_assignments.json",
    "qa/double_annotation_assignments.json",
)


def _validate_registered_capture_plan(root: Path) -> None:
    """Regenerate the seeded registration and compare every authority-bearing byte."""

    root = Path(root).resolve()
    protocol = _load_json(root / "protocol.json")
    seed = protocol.get("schedule_seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvidenceError("registered protocol schedule_seed must be an integer")
    with tempfile.TemporaryDirectory(prefix="g2a-registration-replay-") as temporary:
        replay = Path(temporary) / "capture"
        prepare_capture(replay, _repository_root(), seed=seed)
        for relative in REGISTERED_PLAN_PATHS:
            actual = root / relative
            expected = replay / relative
            try:
                matches = actual.read_bytes() == expected.read_bytes()
            except OSError as exc:
                raise EvidenceError(f"registered capture plan is incomplete: {relative}") from exc
            if not matches:
                raise EvidenceError(f"registered capture plan does not replay: {relative}")


def _annotation_rows(value: Any) -> list[dict[str, Any]]:
    rows = value.get("events") if isinstance(value, Mapping) else value
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise EvidenceError("annotations must be an array of event objects")
    return rows


def validate_annotation(
    row: Any,
    *,
    expected: Mapping[str, Any] | None = None,
    pre_adjudication: bool = True,
) -> dict[str, Any]:
    """Validate an observation without consulting its hidden target label."""

    if not isinstance(row, dict) or set(row) != ANNOTATION_FIELDS:
        raise EvidenceError("annotation fields drift from the complete registered schema")
    if row["schema_version"] != SCHEMA_VERSION:
        raise EvidenceError("annotation schema_version drift")
    if expected is not None:
        for key in ("event_id", "subject", "session"):
            if row.get(key) != expected.get(key):
                raise EvidenceError(f"annotation schedule drift at {expected.get('event_id')}: {key}")
    if row.get("observed_object") not in {"screwdriver", "component"}:
        raise EvidenceError("annotation observed_object is invalid")
    if not isinstance(row.get("recording"), str) or not row["recording"].strip():
        raise EvidenceError("annotation recording must be nonblank")
    if row.get("causal_annotation") is not True:
        raise EvidenceError("annotation must be causal")
    if not isinstance(row.get("annotator"), str) or not row["annotator"].strip():
        raise EvidenceError("annotation annotator must be nonblank")
    if pre_adjudication and row.get("adjudication") is not None:
        raise EvidenceError("completed capture annotations must be pre-adjudication")

    frames = row.get("frames")
    if not isinstance(frames, dict) or set(frames) != FRAME_FIELDS:
        raise EvidenceError("annotation frame fields drift")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in frames.values()
    ) or not (
        frames["event_onset"] <= frames["decision_frame"] <= frames["event_offset"]
    ):
        raise EvidenceError("annotation event/decision frames must be finite and monotonic")
    transitions = row.get("state_transitions")
    if not isinstance(transitions, list) or not transitions or any(
        not isinstance(item, dict) or set(item) != {"frame", "state"}
        for item in transitions
    ):
        raise EvidenceError("annotation requires observed state transitions")
    transition_frames = [item["frame"] for item in transitions]
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in transition_frames
    ) or any(
        item["state"] not in {"no_contact", "contact", "grasped", "released"}
        for item in transitions
    ) or any(
        left > right for left, right in zip(transition_frames, transition_frames[1:])
    ) or transition_frames[0] < frames["event_onset"] or (
        transition_frames[-1] > frames["decision_frame"]
    ):
        raise EvidenceError("annotation state observations exceed the causal cutoff")
    visibility = row.get("visibility")
    if not isinstance(visibility, dict) or set(visibility) != VISIBILITY_FIELDS:
        raise EvidenceError("annotation visibility fields drift")
    if any(
        not isinstance(visibility[key], bool)
        for key in ("object", "contact", "release_surface", "usable")
    ) or visibility["missingness_reason"] not in VISIBILITY_REASONS:
        raise EvidenceError("annotation visibility values are invalid")
    release_observed = any(item["state"] == "released" for item in transitions)
    usable = visibility["object"] and visibility["contact"] and (
        not release_observed or visibility["release_surface"]
    )
    if visibility["usable"] != usable or (
        (visibility["missingness_reason"] is None) != usable
    ):
        raise EvidenceError("annotation visibility/missingness contract is inconsistent")
    return row


def validate_observed_object_support(
    rows: Sequence[Mapping[str, Any]], subject: str
) -> dict[str, int]:
    """Require pre-registered aggregate support without consulting schedule labels."""

    counts = Counter(row.get("observed_object") for row in rows)
    minimum = OBSERVED_OBJECT_COUNT_BAND["minimum"]
    maximum = OBSERVED_OBJECT_COUNT_BAND["maximum"]
    total = OBSERVED_OBJECT_COUNT_BAND["total"]
    if len(rows) != total or set(counts) - {"screwdriver", "component"} or any(
        counts[observed_object] < minimum or counts[observed_object] > maximum
        for observed_object in ("screwdriver", "component")
    ):
        raise EvidenceError(
            f"{subject} observed-object counts must each be within "
            f"[{minimum}, {maximum}] across exactly {total} blinded observations"
        )
    return {
        observed_object: counts[observed_object]
        for observed_object in ("screwdriver", "component")
    }


def _session_context(
    root: Path, subject: str, *, _allow_private_test: bool = False
) -> dict[str, Any]:
    """Load one exact closed-session annotation/manifest/receipt tree."""

    _validate_registered_capture_plan(root)
    session = root / "subjects" / subject / SESSION
    schedule_path = session / "schedule.json"
    manifest_path = session / "session_manifest.json"
    annotations_path = session / "annotations/events.json"
    receipt_path = root / "receipts" / f"{subject}_{SESSION}.json"
    schedule = _load_json(schedule_path)
    manifest = _load_json(manifest_path)
    annotations = _annotation_rows(_load_json(annotations_path))
    receipt = _load_json(receipt_path)
    if receipt.get("artifact_type") != "g2a_session_receipt":
        raise EvidenceError("oracle source requires a machine closed-session receipt")
    mode = receipt.get("capture_verification_mode")
    if mode != "production" and not (_allow_private_test and mode == "private_test"):
        raise EvidenceError("closed session was not verified by the production capture decoder")
    _validate_records(root, receipt.get("source_hashes"))
    expected = schedule.get("rows")
    if not isinstance(expected, list) or len(expected) != 40:
        raise EvidenceError("closed-session schedule is invalid")
    if manifest.get("schedule_sha256") != sha256_file(schedule_path):
        raise EvidenceError("closed-session manifest schedule hash drift")
    if not isinstance(manifest.get("scene_id"), str) or not manifest["scene_id"].strip() or (
        receipt.get("scene_id") != manifest["scene_id"]
    ):
        raise EvidenceError("closed-session scene_id is missing or not receipt-bound")
    if not isinstance(manifest.get("recording_id"), str) or not manifest["recording_id"].strip() or (
        receipt.get("recording_id") != manifest["recording_id"]
    ):
        raise EvidenceError("closed-session recording_id is missing or not receipt-bound")
    if [row.get("event_id") for row in annotations] != [
        row.get("event_id") for row in expected
    ]:
        raise EvidenceError("closed-session annotation order drift")
    for registered, row in zip(expected, annotations):
        validate_annotation(row, expected=registered)
    validate_observed_object_support(annotations, subject)
    receipt_hashes = {
        record["path"]: record["sha256"] for record in receipt["source_hashes"]
    }
    annotation_rel = annotations_path.relative_to(root).as_posix()
    manifest_rel = manifest_path.relative_to(root).as_posix()
    if receipt_hashes.get(annotation_rel) != sha256_file(annotations_path) or (
        receipt_hashes.get(manifest_rel) != sha256_file(manifest_path)
    ):
        raise EvidenceError("closed-session receipt does not bind annotation/manifest bytes")
    return {
        "schedule": schedule,
        "manifest": manifest,
        "annotations": annotations,
        "receipt": receipt,
        "annotation_path": annotations_path,
        "manifest_path": manifest_path,
        "receipt_path": receipt_path,
        "annotation_sha256": sha256_file(annotations_path),
        "manifest_sha256": sha256_file(manifest_path),
        "receipt_sha256": sha256_file(receipt_path),
        "schedule_sha256": sha256_file(schedule_path),
    }


def closed_session_tree(
    root: Path, *, _allow_private_test: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    contexts = {
        subject: _session_context(
            Path(root).resolve(), subject, _allow_private_test=_allow_private_test
        )
        for subject in SUBJECTS
    }
    rows = [row for subject in SUBJECTS for row in contexts[subject]["annotations"]]
    lineage = {
        subject: {
            "annotation_sha256": contexts[subject]["annotation_sha256"],
            "manifest_sha256": contexts[subject]["manifest_sha256"],
            "receipt_sha256": contexts[subject]["receipt_sha256"],
            "schedule_sha256": contexts[subject]["schedule_sha256"],
            "scene_id": contexts[subject]["manifest"]["scene_id"],
            "recording_id": contexts[subject]["manifest"]["recording_id"],
            "event_ids": [row["event_id"] for row in contexts[subject]["annotations"]],
        }
        for subject in SUBJECTS
    }
    return rows, lineage


def replay_capture_contract(root: Path, subject: str) -> dict[str, Any]:
    """Freshly decode the registered MP4/BVH contract for readiness."""

    root = Path(root).resolve()
    session = root / "subjects" / subject / SESSION
    manifest = _load_json(session / "session_manifest.json")
    annotations = _annotation_rows(_load_json(session / "annotations/events.json"))
    return _inspect_capture_contract(session, manifest, annotations)


def _no_placeholder(value: Any, field: str = "artifact") -> None:
    if value is None:
        raise EvidenceError(f"{field} contains a null placeholder")
    if isinstance(value, str) and (not value.strip() or any(
        token in value.lower() for token in ("draft", "placeholder", "todo", "tbd")
    )):
        raise EvidenceError(f"{field} contains a placeholder")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _no_placeholder(child, f"{field}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _no_placeholder(child, f"{field}[{index}]")


def _finite_numeric_leaves(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        return [number for child in value.values() for number in _finite_numeric_leaves(child)]
    if isinstance(value, list):
        return [number for child in value for number in _finite_numeric_leaves(child)]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise EvidenceError("transform contains a non-finite or nonnumeric value")
    return [float(value)]


def _relative_capture_path(session: Path, value: Any, directory: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"{directory} capture path must be nonempty")
    path = session / value
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise EvidenceError(f"{directory} capture is missing: {value}") from exc
    expected = (session / directory).resolve()
    if path.is_symlink() or expected not in resolved.parents or not resolved.is_file():
        raise EvidenceError(f"{directory} capture must be a regular file below {directory}/")
    return resolved


def _probe_rgb_capture(path: Path) -> dict[str, Any]:
    """Return exact native stream facts and presentation timestamps from ffprobe."""

    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]
    try:
        output = subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout
        value = json.loads(output)
        stream = value["streams"][0]
        numerator, denominator = stream["r_frame_rate"].split("/")
        timestamps = [
            float(frame["best_effort_timestamp_time"]) for frame in value["frames"]
        ]
        facts = {
            "rgb_frame_count": int(stream["nb_frames"]),
            "rgb_width": int(stream["width"]),
            "rgb_height": int(stream["height"]),
            "rgb_frame_rate": float(numerator) / float(denominator),
            "rgb_timestamps": timestamps,
        }
    except (
        OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError,
        IndexError, TypeError, ValueError, ZeroDivisionError,
    ) as exc:
        raise EvidenceError(f"MP4 timing probe failed closed: {exc}") from exc
    if len(timestamps) != facts["rgb_frame_count"] or not np.isfinite(timestamps).all() or (
        any(left >= right for left, right in zip(timestamps, timestamps[1:]))
    ):
        raise EvidenceError("MP4 must expose one finite strictly increasing PTS per frame")
    return facts


def _inspect_capture_contract(
    session: Path,
    manifest: Mapping[str, Any],
    annotations: Sequence[Mapping[str, Any]],
    *,
    _capture_inspector: Callable[[Path, Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate the only supported physical formats and return decoded facts."""

    recording_id = manifest.get("recording_id")
    scene_id = manifest.get("scene_id")
    if not isinstance(recording_id, str) or not recording_id.strip():
        raise EvidenceError("manifest recording_id must be nonempty")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise EvidenceError("manifest scene_id must be nonempty")
    if any(row.get("recording") != recording_id for row in annotations):
        raise EvidenceError("annotation recording must equal the closed manifest recording_id")
    rgb = manifest.get("rgb_capture")
    skeleton = manifest.get("skeleton_capture")
    if not isinstance(rgb, Mapping) or set(rgb) != {
        "format", "layout", "path", "frame_count", "width", "height"
    }:
        raise EvidenceError("manifest RGB capture contract is incomplete")
    if not isinstance(skeleton, Mapping) or set(skeleton) != {
        "format", "path", "frame_count"
    }:
        raise EvidenceError("manifest skeleton capture contract is incomplete")
    if rgb.get("format") != RGB_CAPTURE_FORMAT or rgb.get("layout") != RGB_LAYOUT:
        raise EvidenceError("unsupported RGB capture format/layout")
    if skeleton.get("format") != SKELETON_CAPTURE_FORMAT:
        raise EvidenceError("unsupported skeleton capture format")
    rgb_path = _relative_capture_path(session, rgb.get("path"), "rgb")
    skeleton_path = _relative_capture_path(session, skeleton.get("path"), "skeleton")
    if rgb_path.suffix.lower() != ".mp4" or skeleton_path.suffix.lower() != ".bvh":
        raise EvidenceError("supported capture paths must end in .mp4 and .bvh")
    mode = "private_test" if _capture_inspector is not None else "production"
    if _capture_inspector is not None:
        facts = dict(_capture_inspector(session, manifest))
    else:
        try:
            from . import bvh

            facts = _probe_rgb_capture(rgb_path)
            mocap = bvh.load(str(skeleton_path))
        except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
            raise EvidenceError(f"capture decode failed closed: {exc}") from exc
        if not np.isfinite(mocap.frames).all() or not math.isfinite(mocap.frame_time) or (
            mocap.frame_time <= 0
        ):
            raise EvidenceError("BVH contains non-finite motion or frame time")
        facts.update({
            "skeleton_frame_count": int(len(mocap.frames)),
            "skeleton_joint_names": list(mocap.joint_names),
            "skeleton_frame_time": float(mocap.frame_time),
        })
    required_facts = {
        "rgb_frame_count", "rgb_width", "rgb_height", "rgb_frame_rate",
        "rgb_timestamps", "skeleton_frame_count", "skeleton_joint_names",
        "skeleton_frame_time",
    }
    if set(facts) != required_facts:
        raise EvidenceError("capture inspector returned an incomplete contract")
    for key in ("rgb_frame_count", "rgb_width", "rgb_height", "skeleton_frame_count"):
        if isinstance(facts[key], bool) or not isinstance(facts[key], int) or facts[key] < 1:
            raise EvidenceError(f"decoded capture fact {key} must be a positive integer")
    from .prepare_data import BODY_JOINTS

    if not isinstance(facts["skeleton_joint_names"], list) or any(
        name not in facts["skeleton_joint_names"] for name in BODY_JOINTS
    ):
        raise EvidenceError("BVH does not contain the registered 21 body joints")
    declared = {
        "rgb_frame_count": rgb.get("frame_count"),
        "rgb_width": rgb.get("width"),
        "rgb_height": rgb.get("height"),
        "skeleton_frame_count": skeleton.get("frame_count"),
    }
    if any(facts[key] != value for key, value in declared.items()):
        raise EvidenceError("manifest capture dimensions/frame counts disagree with decoding")
    timestamps = manifest.get("source_timestamps", {})
    if len(timestamps.get("rgb", [])) != facts["rgb_frame_count"] or (
        len(timestamps.get("skeleton", [])) != facts["skeleton_frame_count"]
    ):
        raise EvidenceError("manifest timestamps must cover every decoded native frame")
    rates = manifest.get("frame_rates", {})
    skeleton_frame_time = facts["skeleton_frame_time"]
    if isinstance(skeleton_frame_time, bool) or not isinstance(
        skeleton_frame_time, (int, float)
    ) or not math.isfinite(float(skeleton_frame_time)) or skeleton_frame_time <= 0:
        raise EvidenceError("decoded BVH frame_time must be finite and positive")
    if not np.allclose(
        timestamps["rgb"], facts["rgb_timestamps"], rtol=0, atol=1e-9
    ):
        raise EvidenceError("manifest RGB timestamps disagree with decoded MP4 PTS")
    if not np.allclose(
        np.diff(timestamps["skeleton"]), skeleton_frame_time, rtol=0, atol=1e-9
    ):
        raise EvidenceError("manifest skeleton timestamps disagree with decoded BVH frame_time")
    if not math.isclose(
        float(rates.get("rgb", math.nan)), float(facts["rgb_frame_rate"]),
        rel_tol=0, abs_tol=1e-9,
    ) or not math.isclose(
        float(rates.get("skeleton", math.nan)), 1.0 / float(skeleton_frame_time),
        rel_tol=0, abs_tol=1e-9,
    ):
        raise EvidenceError("manifest frame rates disagree with decoded capture timing")
    sync = manifest["synchronization"]
    rgb_pulse_frame = sync["rgb_pulse_frame"]
    skeleton_pulse_frame = sync["skeleton_pulse_frame"]
    if rgb_pulse_frame >= facts["rgb_frame_count"] or (
        skeleton_pulse_frame >= facts["skeleton_frame_count"]
    ):
        raise EvidenceError("synchronization pulse frame lies outside decoded capture")
    measured_residual = abs(
        float(timestamps["rgb"][rgb_pulse_frame])
        - float(timestamps["skeleton"][skeleton_pulse_frame])
    )
    if measured_residual > MAX_SYNC_RESIDUAL_SECONDS or not math.isclose(
        measured_residual, float(sync["residual_seconds"]), rel_tol=0, abs_tol=1e-9
    ):
        raise EvidenceError("RGB/BVH pulse alignment exceeds or disagrees with the registered residual")
    if any(row["frames"]["event_offset"] >= facts["rgb_frame_count"] for row in annotations):
        raise EvidenceError("annotation frame lies outside the exact RGB capture")
    return {
        **facts,
        "rgb_path": rgb_path,
        "skeleton_path": skeleton_path,
        "verification_mode": mode,
    }


def close_session(
    root: Path,
    subject: str,
    *,
    argv: Sequence[str],
    _capture_inspector: Callable[[Path, Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate a real completed session and create its write-once receipt."""

    root = Path(root).resolve()
    if subject not in SUBJECTS:
        raise EvidenceError("G2-A subject must be N01 or N02")
    _validate_registered_capture_plan(root)
    session = root / "subjects" / subject / SESSION
    schedule_path = session / "schedule.json"
    manifest_path = session / "session_manifest.json"
    annotations_path = session / "annotations" / "events.json"
    schedule = _load_json(schedule_path)
    manifest = _load_json(manifest_path)
    annotations = _annotation_rows(_load_json(annotations_path))
    if manifest.get("status") != "complete":
        raise EvidenceError("session manifest must have status=complete")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise EvidenceError("session manifest schema_version drift")
    if manifest.get("subject") != subject or manifest.get("session") != SESSION:
        raise EvidenceError("manifest subject/session drift")
    if manifest.get("schedule_sha256") != sha256_file(schedule_path):
        raise EvidenceError("completed manifest does not bind the exact schedule")
    expected = schedule.get("rows")
    if not isinstance(expected, list) or len(expected) != 40:
        raise EvidenceError("invalid frozen schedule")
    expected_ids = [row["event_id"] for row in expected]
    actual_ids = [row.get("event_id") for row in annotations]
    if actual_ids != expected_ids or len(set(actual_ids)) != 40:
        raise EvidenceError("annotations must match the exact schedule order and unique event set")
    for expected_row, row in zip(expected, annotations):
        validate_annotation(row, expected=expected_row)
    validate_observed_object_support(annotations, subject)
    _no_placeholder(manifest, "manifest")
    required = {
        "source_timestamps", "monotonic_capture_clock", "camera_transform",
        "skeleton_transform", "frame_rates", "dropped_frames", "synchronization",
        "causal_visibility_checked", "raw_capture_hashes",
    }
    if required - set(manifest):
        raise EvidenceError(f"manifest missing fields: {sorted(required - set(manifest))}")
    if manifest["monotonic_capture_clock"] is not True or manifest["causal_visibility_checked"] is not True:
        raise EvidenceError("capture clock and causal visibility must be explicitly verified")
    for field in ("camera_transform", "skeleton_transform"):
        numbers = _finite_numeric_leaves(manifest[field])
        if not numbers:
            raise EvidenceError(f"{field} must contain nonempty finite numeric values")
    rates = manifest["frame_rates"]
    dropped = manifest["dropped_frames"]
    for stream in ("rgb", "skeleton"):
        rate = rates.get(stream) if isinstance(rates, Mapping) else None
        count = dropped.get(stream) if isinstance(dropped, Mapping) else None
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or (
            not math.isfinite(float(rate)) or float(rate) <= 0
        ):
            raise EvidenceError(f"{stream} frame rate must be finite and positive")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise EvidenceError(f"{stream} dropped-frame counter must be a nonnegative integer")
    timestamps = manifest["source_timestamps"]
    for stream in ("rgb", "skeleton"):
        values = timestamps.get(stream) if isinstance(timestamps, Mapping) else None
        if not isinstance(values, list) or len(values) < 2 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
            for x in values
        ) or any(a >= b for a, b in zip(values, values[1:])):
            raise EvidenceError(f"{stream} source timestamps are not strictly monotonic")
    sync = manifest["synchronization"]
    residual = sync.get("residual_seconds") if isinstance(sync, Mapping) else None
    if not isinstance(sync, Mapping) or set(sync) != {
        "recipe", "pulse_observed", "rgb_pulse_frame",
        "skeleton_pulse_frame", "residual_seconds",
    } or sync.get("recipe") != SYNC_RECIPE or sync.get("pulse_observed") is not True or (
        isinstance(residual, bool) or not isinstance(residual, (int, float))
        or not math.isfinite(float(residual)) or float(residual) < 0
        or float(residual) > MAX_SYNC_RESIDUAL_SECONDS
    ) or any(
        isinstance(sync.get(field), bool) or not isinstance(sync.get(field), int)
        or sync[field] < 0
        for field in ("rgb_pulse_frame", "skeleton_pulse_frame")
    ):
        raise EvidenceError("registered synchronization pulse mapping is invalid")
    capture = _inspect_capture_contract(
        session, manifest, annotations, _capture_inspector=_capture_inspector
    )
    raw = manifest["raw_capture_hashes"]
    paths = _validate_records(session, raw)
    actual: set[Path] = set()
    for stream in ("rgb", "skeleton"):
        directory = session / stream
        if directory.is_symlink() or not directory.is_dir():
            raise EvidenceError(f"{stream} must be a real directory")
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise EvidenceError(f"raw symlink is forbidden: {path}")
            if path.is_file():
                actual.add(path.resolve())
    if set(paths) != actual:
        raise EvidenceError("raw capture hash coverage must be exact")
    for stream in ("rgb", "skeleton"):
        if not any(path.parent == (session / stream).resolve() or
                   (session / stream).resolve() in path.parents for path in paths):
            raise EvidenceError(f"{stream} requires at least one regular capture file")
    if actual != {capture["rgb_path"], capture["skeleton_path"]}:
        raise EvidenceError("closed session supports exactly one MP4 and one BVH capture")
    source_paths = [
        root / "protocol.json", schedule_path, manifest_path, annotations_path, *sorted(actual)
    ]
    receipt = {
        **_provenance("g2a_session_receipt", [_record(root, p) for p in source_paths], argv),
        "subject_roles": {subject: "g2a_capture_subject"},
        "subject": subject,
        "session": SESSION,
        "schedule_sha256": sha256_file(schedule_path),
        "event_ids": expected_ids,
        "raw_capture_count": len(actual),
        "physical_capture_verified": True,
        "capture_verification_mode": capture["verification_mode"],
        "scene_id": manifest["scene_id"],
        "recording_id": manifest["recording_id"],
    }
    _write_once(root / "receipts" / f"{subject}_{SESSION}.json", receipt)
    return receipt


def _kappa(a: Sequence[Any], b: Sequence[Any]) -> tuple[float, dict[str, Any]]:
    labels = sorted(set(a) | set(b), key=str)
    confusion = [[sum(x == left and y == right for x, y in zip(a, b)) for right in labels] for left in labels]
    n = len(a)
    observed = sum(a[i] == b[i] for i in range(n)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in labels) / (n * n)
    value = 1.0 if expected == 1.0 and observed == 1.0 else (observed - expected) / (1 - expected)
    return value, {"labels": labels, "matrix": confusion}


def run_agreement(root: Path, primary_path: Path, secondary_path: Path, out: Path,
                  *, argv: Sequence[str], _allow_private_test: bool = False) -> dict[str, Any]:
    root = Path(root).resolve()
    _validate_registered_capture_plan(root)
    assignments_path = root / "qa" / "double_annotation_assignments.json"
    primary_assignments_path = root / "qa" / "primary_assignments.json"
    secondary_assignments_path = root / "qa" / "secondary_assignments.json"
    if primary_path.resolve() != (root / "qa/primary_annotations.json").resolve() or (
        secondary_path.resolve() != (root / "qa/secondary_annotations.json").resolve()
    ):
        raise EvidenceError("agreement inputs must use the registered QA paths")
    assignments = _load_json(assignments_path)
    primary_assignments = _load_json(primary_assignments_path)
    secondary_assignments = _load_json(secondary_assignments_path)
    primary = _annotation_rows(_load_json(primary_path))
    secondary = _annotation_rows(_load_json(secondary_path))
    assigned = assignments.get("event_ids")
    pmap = {row.get("event_id"): row for row in primary}
    smap = {row.get("event_id"): row for row in secondary}
    if not isinstance(assigned, list) or len(assigned) != 32 or len(set(assigned)) != 32:
        raise EvidenceError("frozen assignment must contain exactly 32 unique event IDs")
    if assignments.get("primary_sha256") != sha256_file(primary_assignments_path) or (
        assignments.get("secondary_sha256") != sha256_file(secondary_assignments_path)
    ):
        raise EvidenceError("double-annotation assignment hashes do not replay")
    if [row.get("event_id") for row in primary] != primary_assignments.get("event_ids") or (
        [row.get("event_id") for row in secondary] != secondary_assignments.get("event_ids")
    ):
        raise EvidenceError("annotation input order must equal its frozen role assignment")
    if set(pmap) != set(assigned) or set(smap) != set(assigned) or len(pmap) != len(primary) or len(smap) != len(secondary):
        raise EvidenceError("both annotation files must equal the exact frozen event set")
    main_annotations, closed_lineage = closed_session_tree(
        root, _allow_private_test=_allow_private_test
    )
    main_by_id = {row["event_id"]: row for row in main_annotations}
    expected_primary = [main_by_id[event_id] for event_id in primary_assignments["event_ids"]]
    if canonical_json(primary) != canonical_json(expected_primary):
        raise EvidenceError(
            "primary QA annotations must exactly equal the assigned receipt-bound "
            "main annotation rows before agreement metrics"
        )
    schedule_rows = {}
    frame_rates = {}
    for subject in SUBJECTS:
        schedule = _load_json(root / f"subjects/{subject}/{SESSION}/schedule.json")
        schedule_rows.update({row["event_id"]: row for row in schedule["rows"]})
        manifest_path = root / f"subjects/{subject}/{SESSION}/session_manifest.json"
        manifest = _load_json(manifest_path)
        if sha256_file(manifest_path) != closed_lineage[subject]["manifest_sha256"]:
            raise EvidenceError("closed-session manifest changed during agreement replay")
        rate = manifest.get("frame_rates", {}).get("rgb")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or (
            not math.isfinite(float(rate)) or float(rate) <= 0
        ):
            raise EvidenceError("closed-session RGB frame rate is invalid")
        frame_rates[subject] = float(rate)
    for event in assigned:
        validate_annotation(pmap[event], expected=schedule_rows[event])
        validate_annotation(smap[event], expected=schedule_rows[event])
        if pmap[event]["annotator"] == smap[event]["annotator"]:
            raise EvidenceError(
                "secondary QA rows require an independent blinded annotator "
                "before agreement metrics"
            )
    strata = Counter(
        (schedule_rows[event]["subject"], schedule_rows[event]["class_id"])
        for event in assigned
    )
    if any(strata[(subject, cls)] != 4 for subject in SUBJECTS for cls in CLASSES):
        raise EvidenceError("double annotations must contain four rows per subject/class")
    object_kappa, object_confusion = _kappa(
        [pmap[e]["observed_object"] for e in assigned],
        [smap[e]["observed_object"] for e in assigned],
    )
    primary_states: list[str] = []
    secondary_states: list[str] = []
    framewise_rows = []
    def state_at(row: Mapping[str, Any], frame: int) -> str:
        state = row["state_transitions"][0]["state"]
        for transition in row["state_transitions"][1:]:
            if frame >= transition["frame"]:
                state = transition["state"]
        return state
    for event in assigned:
        p, s = pmap[event], smap[event]
        start = min(p["frames"]["event_onset"], s["frames"]["event_onset"])
        stop = max(p["frames"]["event_offset"], s["frames"]["event_offset"])
        event_primary = [state_at(p, frame) for frame in range(start, stop + 1)]
        event_secondary = [state_at(s, frame) for frame in range(start, stop + 1)]
        primary_states.extend(event_primary)
        secondary_states.extend(event_secondary)
        framewise_rows.append({
            "event_id": event, "interval": [start, stop],
            "primary_counts": dict(Counter(event_primary)),
            "secondary_counts": dict(Counter(event_secondary)),
        })
    contact_kappa, contact_confusion = _kappa(primary_states, secondary_states)
    boundaries: list[float] = []
    visibility: dict[str, Any] = {}
    rows = []
    for event in assigned:
        p, s = pmap[event], smap[event]
        fps = frame_rates[p["subject"]]
        onset = abs(p["frames"]["event_onset"] - s["frames"]["event_onset"]) / fps
        offset = abs(p["frames"]["event_offset"] - s["frames"]["event_offset"]) / fps
        boundaries.extend((onset, offset))
        rows.append({"event_id": event, "onset_abs_seconds": onset, "offset_abs_seconds": offset})
    for key in ("object", "contact", "release_surface", "usable"):
        matches = sum(pmap[e]["visibility"][key] == smap[e]["visibility"][key] for e in assigned)
        visibility[key] = {"matches": matches, "total": 32, "agreement": matches / 32}
    median_boundary = float(np.median(boundaries))
    state = "pass" if object_kappa >= .85 and contact_kappa >= .85 and median_boundary <= .20 else (
        "review" if object_kappa >= .75 and contact_kappa >= .75 and median_boundary <= .30 else "stop"
    )
    report = {
        **_provenance("g2a_agreement", [
            _record(root, assignments_path),
            _record(root, primary_assignments_path),
            _record(root, secondary_assignments_path),
            _record(root, primary_path),
            _record(root, secondary_path),
            *[_record(root, root / f"subjects/{subject}/{SESSION}/annotations/events.json")
              for subject in SUBJECTS],
            *[_record(root, root / f"receipts/{subject}_{SESSION}.json")
              for subject in SUBJECTS],
        ], argv),
        "closed_session_lineage": closed_lineage,
        "annotation_input_sha256": {
            "primary": sha256_file(primary_path),
            "secondary": sha256_file(secondary_path),
        },
        "double_annotated_event_ids": sorted(assigned),
        "stratum_counts": {f"{s}:{c}": strata[(s, c)] for s in SUBJECTS for c in CLASSES},
        "object_identity": {"kappa": object_kappa, "confusion": object_confusion},
        "contact_state": {
            "kappa": contact_kappa, "confusion": contact_confusion,
            "frame_observations": len(primary_states), "event_intervals": framewise_rows,
        },
        "boundary_rows": rows,
        "median_boundary_disagreement_seconds": median_boundary,
        "visibility_agreement": visibility,
        "classification": state,
        "passed": state == "pass",
    }
    _write_once(out, report)
    return report


def recompute_agreement(artifact: Mapping[str, Any]) -> dict[str, Any]:
    objects = artifact.get("object_identity")
    contacts = artifact.get("contact_state")
    boundaries = artifact.get("boundary_rows")
    if not isinstance(objects, Mapping) or not isinstance(contacts, Mapping) \
            or not isinstance(boundaries, list) or len(boundaries) != 32:
        raise EvidenceError("agreement counts or boundary rows are incomplete")
    def from_confusion(value: Mapping[str, Any]) -> float:
        confusion = value.get("confusion")
        matrix = confusion.get("matrix") if isinstance(confusion, Mapping) else None
        if not isinstance(matrix, list) or not matrix or any(
            not isinstance(row, list) or len(row) != len(matrix) for row in matrix
        ):
            raise EvidenceError("agreement confusion matrix is malformed")
        data = np.asarray(matrix, dtype=float)
        n = data.sum()
        expected_n = 32 if value is objects else contacts.get("frame_observations")
        if n != expected_n:
            raise EvidenceError("agreement confusion matrix observation count drift")
        observed = float(np.trace(data) / n)
        expected = float((data.sum(0) * data.sum(1)).sum() / (n * n))
        return 1.0 if expected == observed == 1.0 else (observed - expected) / (1 - expected)
    object_kappa = from_confusion(objects)
    contact_kappa = from_confusion(contacts)
    values = []
    for row in boundaries:
        values.extend((float(row["onset_abs_seconds"]), float(row["offset_abs_seconds"])))
    median = float(np.median(values))
    state = "pass" if object_kappa >= .85 and contact_kappa >= .85 and median <= .20 else (
        "review" if object_kappa >= .75 and contact_kappa >= .75 and median <= .30 else "stop"
    )
    return {"object_kappa": object_kappa, "contact_kappa": contact_kappa,
            "median_boundary_disagreement_seconds": median,
            "classification": state, "passed": state == "pass"}


def _metric(y: Sequence[int], pred: Sequence[int]) -> dict[str, Any]:
    per_class = {}
    for cls in CLASSES:
        tp = sum(a == cls and b == cls for a, b in zip(y, pred))
        fp = sum(a != cls and b == cls for a, b in zip(y, pred))
        fn = sum(a == cls and b != cls for a, b in zip(y, pred))
        denom = 2 * tp + fp + fn
        per_class[str(cls)] = 0.0 if denom == 0 else 2 * tp / denom
    return {
        "accuracy": sum(a == b for a, b in zip(y, pred)) / len(y),
        "macro_f1": sum(per_class.values()) / len(CLASSES),
        "per_class_f1": per_class,
        "confusion": [[sum(a == x and b == z for a, b in zip(y, pred)) for z in CLASSES] for x in CLASSES],
    }


def _fit_predict(train_x: np.ndarray, train_y: Sequence[int], test_x: np.ndarray,
                 recipe: Mapping[str, Any] = RECIPE) -> np.ndarray:
    if dict(recipe) != RECIPE:
        raise EvidenceError("fixed linear recipe drift")
    mean, std = train_x.mean(0), train_x.std(0)
    std[std == 0] = 1
    x = (train_x - mean) / std
    z = (test_x - mean) / std
    x = np.c_[x, np.ones(len(x))]
    z = np.c_[z, np.ones(len(z))]
    weights = np.zeros((x.shape[1], len(CLASSES)), dtype=np.float64)
    targets = np.array([[float(label == cls) for cls in CLASSES] for label in train_y])
    class_counts = Counter(train_y)
    sample_weight = np.array([len(train_y) / (len(CLASSES) * class_counts[label]) for label in train_y])
    for _ in range(RECIPE["iterations"]):
        logits = x @ weights
        logits -= logits.max(1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(1, keepdims=True)
        grad = x.T @ ((probs - targets) * sample_weight[:, None]) / len(x)
        grad[:-1] += RECIPE["l2"] * weights[:-1]
        weights -= RECIPE["learning_rate"] * grad
    return z @ weights


def _probabilities(value: Mapping[str, Any]) -> list[float]:
    probs = value.get("calibrated_probabilities", value.get("raw_probabilities"))
    if probs is None and "logits" in value:
        logits = np.asarray(value["logits"], dtype=float)
        logits -= logits.max()
        probs = (np.exp(logits) / np.exp(logits).sum()).tolist()
    if not isinstance(probs, list) or len(probs) != 4:
        raise EvidenceError("skeleton rows need four probabilities or logits")
    numbers = [float(x) for x in probs]
    if any(not math.isfinite(x) for x in numbers):
        raise EvidenceError("non-finite skeleton prediction")
    if "logits" not in value and (
        any(number < 0 or number > 1 for number in numbers)
        or not math.isclose(sum(numbers), 1.0, rel_tol=0, abs_tol=1e-6)
    ):
        raise EvidenceError("skeleton probabilities must lie on the probability simplex")
    return numbers


def _decision_state(row: Mapping[str, Any]) -> str:
    cutoff = row["frames"]["decision_frame"]
    eligible = [
        transition for transition in row["state_transitions"]
        if transition["frame"] <= cutoff
    ]
    if not eligible:
        raise EvidenceError("causal observation has no state at its decision frame")
    return eligible[-1]["state"]


def _causal_features(row: Mapping[str, Any]) -> dict[str, Any]:
    """Construct the only permitted oracle feature vector inside trusted code."""

    state = _decision_state(row)
    visibility = row["visibility"]
    structured = {
        "object_identity": [
            float(row["observed_object"] == value)
            for value in ORACLE_FEATURE_SCHEMA["object_identity"]
        ],
        "causal_hand_object_state": [
            float(state == value)
            for value in ORACLE_FEATURE_SCHEMA["causal_hand_object_state"]
        ],
        "visibility": [
            float(visibility[value])
            for value in ORACLE_FEATURE_SCHEMA["visibility"]
        ],
    }
    structured["vector"] = [
        *structured["object_identity"],
        *structured["causal_hand_object_state"],
        *structured["visibility"],
    ]
    return structured


def _evaluation_labels(
    root: Path,
    annotations: Sequence[Mapping[str, Any]],
    *,
    _allow_private_test: bool = False,
) -> dict[str, int]:
    """Join hidden randomized-schedule labels only after observations exist."""

    annotation_ids = {row["event_id"] for row in annotations}
    labels: dict[str, int] = {}
    for subject in SUBJECTS:
        context = _session_context(
            root, subject, _allow_private_test=_allow_private_test
        )
        for scheduled in context["schedule"]["rows"]:
            event_id = scheduled["event_id"]
            label = scheduled["class_id"]
            if event_id in labels or label not in CLASSES:
                raise EvidenceError("randomized schedule label contract drift")
            labels[event_id] = label
    if set(labels) != annotation_ids:
        raise EvidenceError("evaluation-label join requires the exact closed event set")
    return labels


def _oracle_rows(
    annotations: Sequence[Mapping[str, Any]],
    skeleton: Sequence[Mapping[str, Any]],
    lineage: Mapping[str, Any],
    evaluation_labels: Mapping[str, int],
) -> list[dict[str, Any]]:
    amap = {row.get("event_id"): row for row in annotations}
    smap = {row.get("event_id"): row for row in skeleton}
    if len(amap) != 80 or len(smap) != 80 or set(amap) != set(smap):
        raise EvidenceError("oracle requires the same exact 80 unique annotation and skeleton event IDs")
    feature_rows = []
    for event_id in sorted(amap):
        a, s = amap[event_id], smap[event_id]
        subject = a.get("subject")
        if subject not in SUBJECTS or s.get("subject") != subject or s.get("session") not in (1, SESSION):
            raise EvidenceError("oracle subject/session drift")
        training_subjects = s.get("training_subjects")
        if not isinstance(training_subjects, list) or subject in training_subjects or any(x in SUBJECTS for x in training_subjects):
            raise EvidenceError("skeleton artifact leaks N01/N02 into expert training subjects")
        if s.get("protected_final_excluded") is not True:
            raise EvidenceError("skeleton artifact must exclude protected-final")
        features = _causal_features(a)
        probs = _probabilities(s)
        feature_rows.append({
            "event_id": event_id, "subject": subject, "session": SESSION,
            "skeleton_probabilities": probs,
            "object_contact_features": features,
            "object_contact_vector": features["vector"],
            "observed_object": a["observed_object"],
            "causal_hand_object_state": _decision_state(a),
            "closed_session_lineage": dict(lineage[subject]),
        })
    rows = []
    for feature_row in feature_rows:
        event_id = feature_row["event_id"]
        label = evaluation_labels.get(event_id)
        if label not in CLASSES or smap[event_id].get("true_label") != label:
            raise EvidenceError("evaluation-only labels must match the immutable schedule")
        rows.append({**feature_row, "true_label": label})
    counts = Counter((r["subject"], r["true_label"]) for r in rows)
    if any(counts[(s, c)] != 10 for s in SUBJECTS for c in CLASSES):
        raise EvidenceError("oracle rows must have ten events per subject/class")
    return rows


def _evaluate_rows(rows: list[dict[str, Any]], feature_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    direction_metrics: dict[str, Any] = {}
    for train_subject, held_subject in (("N01", "N02"), ("N02", "N01")):
        train = [r for r in rows if r["subject"] == train_subject]
        test = [r for r in rows if r["subject"] == held_subject]
        train_x = np.asarray([r[feature_key] for r in train], dtype=float)
        test_x = np.asarray([r[feature_key] for r in test], dtype=float)
        logits = _fit_predict(train_x, [r["true_label"] for r in train], test_x)
        pred = [CLASSES[int(i)] for i in logits.argmax(1)]
        for row, scores, label in zip(test, logits.tolist(), pred):
            predictions.append({
                "event_id": row["event_id"], "train_subject": train_subject,
                "held_subject": held_subject, "true_label": row["true_label"],
                "logits": scores, "predicted_label": label,
            })
        direction_metrics[f"{train_subject}_to_{held_subject}"] = _metric(
            [r["true_label"] for r in test], pred
        )
    overall = _metric([p["true_label"] for p in predictions], [p["predicted_label"] for p in predictions])
    return sorted(predictions, key=lambda r: r["event_id"]), {"directions": direction_metrics, **overall}


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _repository_record(path: Path) -> dict[str, str]:
    repository = _repository_root()
    try:
        resolved = Path(path).resolve(strict=True)
    except OSError as exc:
        raise EvidenceError(f"registered model input is missing: {path}") from exc
    if repository not in resolved.parents or not resolved.is_file() or path.is_symlink():
        raise EvidenceError("registered model input must be a regular repository file")
    return {
        "path": resolved.relative_to(repository).as_posix(),
        "sha256": sha256_file(resolved),
    }


def _skeleton_model_paths(
    endpoint_run: Path, temporal_run: Path, contract_data: Path
) -> dict[str, Path]:
    return {
        "endpoint_checkpoint": Path(endpoint_run) / "best.pt",
        "endpoint_config": Path(endpoint_run) / "config.json",
        "temporal_checkpoint": Path(temporal_run) / "best.pt",
        "temporal_config": Path(temporal_run) / "config.json",
        "classes": Path(contract_data) / "classes.json",
        "parents": Path(contract_data) / "parents.json",
    }


def _validate_skeleton_model(paths: Mapping[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    actual = {name: sha256_file(path) for name, path in paths.items()}
    if actual != SKELETON_MODEL_HASHES:
        raise EvidenceError("registered clean Phase32 skeleton model hashes drifted")
    endpoint = _load_json(paths["endpoint_config"])
    temporal = _load_json(paths["temporal_config"])
    classes = _load_json(paths["classes"])
    parents = _load_json(paths["parents"])
    expected_protocol = {
        "protocol_id": "inhard_subject_dev_v2",
        "checkpoint_role": "calibration",
        "selection_used_for_training_or_checkpointing": False,
        "final_used_for_training_or_checkpointing": False,
    }
    for label, protocol in (
        ("endpoint", endpoint.get("protocol")),
        ("temporal", temporal.get("protocol")),
        ("temporal embedding", temporal.get("embedding_config", {}).get("protocol")),
    ):
        if not isinstance(protocol, Mapping) or any(
            protocol.get(key) != value for key, value in expected_protocol.items()
        ):
            raise EvidenceError(f"{label} clean protocol drift")
    embedding = temporal.get("embedding_config", {})
    if endpoint.get("rgb_dim") != 0 or endpoint.get("skeleton_streams") is not None or (
        endpoint.get("duration_feature") is not False
    ) or temporal.get("num_classes") != 14 or temporal.get("input_dim") != 256 or (
        embedding.get("source_checkpoint_sha256") != actual["endpoint_checkpoint"]
    ) or embedding.get("source_config_sha256") != actual["endpoint_config"] or (
        embedding.get("encoder_frozen") is not True
    ) or embedding.get("final_split_cached") is not False:
        raise EvidenceError("registered endpoint/temporal inference chain drift")
    expected_labels = {
        2: "Take screwdriver", 3: "Put down screwdriver",
        8: "Take component", 9: "Put down component",
    }
    if not isinstance(classes, list) or len(classes) != 14 or any(
        classes[class_id].get("id") != class_id
        or classes[class_id].get("label") != label
        for class_id, label in expected_labels.items()
    ):
        raise EvidenceError("registered target-class mapping drift")
    from .prepare_data import BODY_JOINTS

    if parents.get("names") != BODY_JOINTS or len(parents.get("parents", [])) != len(BODY_JOINTS):
        raise EvidenceError("registered skeleton hierarchy drift")
    return endpoint, temporal


def _production_skeleton_logits(
    root: Path,
    annotations: Sequence[Mapping[str, Any]],
    paths: Mapping[str, Path],
) -> dict[str, list[float]]:
    try:
        import torch

        from .causal_seg import CausalTCN
        from .graph import Graph
        from .model import STGCN
        from .prepare_data import BODY_JOINTS, select_body_joints
        from .stream_eval import inhard_windows, load_recording_positions
    except ImportError as exc:
        raise EvidenceError(f"skeleton inference dependency unavailable: {exc}") from exc
    endpoint_config, temporal_config = _validate_skeleton_model(paths)
    parents = _load_json(paths["parents"])
    endpoint = STGCN(
        14,
        Graph(parents["parents"], center=parents.get("center", 0)).A,
        adaptive_graph=endpoint_config.get("adaptive_graph", False),
        spatial_operator=endpoint_config.get("spatial_operator", "stgcn"),
    )
    temporal = CausalTCN(
        num_classes=temporal_config["num_classes"],
        input_dim=temporal_config["input_dim"],
        hidden_dim=temporal_config["hidden_dim"],
        dropout=temporal_config["dropout"],
        dilations=temporal_config["dilations"],
        kernel_size=temporal_config["kernel_size"],
    )
    try:
        endpoint.load_state_dict(
            torch.load(paths["endpoint_checkpoint"], map_location="cpu", weights_only=True),
            strict=True,
        )
        temporal.load_state_dict(
            torch.load(paths["temporal_checkpoint"], map_location="cpu", weights_only=True),
            strict=True,
        )
    except Exception as exc:
        raise EvidenceError(f"registered skeleton checkpoint cannot load strictly: {exc}") from exc
    endpoint.eval()
    temporal.eval()
    result: dict[str, list[float]] = {}
    by_subject = defaultdict(list)
    for row in annotations:
        by_subject[row["subject"]].append(row)
    with torch.inference_mode():
        for subject in SUBJECTS:
            context = _session_context(root, subject)
            capture = context["manifest"]["skeleton_capture"]
            bvh_path = root / f"subjects/{subject}/{SESSION}" / capture["path"]
            from . import bvh

            mocap = bvh.load(str(bvh_path))
            keep, selected_parents = select_body_joints(mocap.joint_names, mocap.parents)
            if [mocap.joint_names[index] for index in keep] != BODY_JOINTS or (
                selected_parents != parents["parents"]
            ):
                raise EvidenceError("capture BVH hierarchy does not match the registered model")
            positions, _, step, _ = load_recording_positions(bvh_path, keep)
            windows, ends = inhard_windows(positions, 45, 15)
            if not len(windows):
                raise EvidenceError("capture BVH is too short for one causal endpoint")
            embeddings = endpoint.extract_features(torch.from_numpy(windows)).numpy()
            logits, _ = temporal(torch.from_numpy(embeddings).unsqueeze(0))
            values = logits[0].numpy()
            skeleton_timestamps = np.asarray(
                context["manifest"]["source_timestamps"]["skeleton"], dtype=float
            )[::step]
            update_timestamps = skeleton_timestamps[ends]
            rgb_timestamps = context["manifest"]["source_timestamps"]["rgb"]
            for row in by_subject[subject]:
                decision_frame = row["frames"]["decision_frame"]
                cutoff = float(rgb_timestamps[decision_frame])
                eligible = np.flatnonzero(update_timestamps <= cutoff + 1e-12)
                if not len(eligible):
                    raise EvidenceError(f"{row['event_id']} precedes the first causal skeleton update")
                result[row["event_id"]] = [
                    float(values[int(eligible[-1]), class_id]) for class_id in CLASSES
                ]
    return result


def _builder_hashes() -> dict[str, str]:
    repository = _repository_root()
    return {path: sha256_file(repository / path) for path in BUILDER_FILES}


def build_skeleton_endpoint(
    root: Path,
    endpoint_run: Path,
    temporal_run: Path,
    contract_data: Path,
    out: Path,
    *,
    argv: Sequence[str],
    _evaluator: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Replay the registered clean Phase32 motion chain on closed pilot BVH."""

    root = Path(root).resolve()
    out = Path(out).resolve()
    if out != (root / "oracle/skeleton_endpoint_predictions.json").resolve():
        raise EvidenceError("skeleton endpoint output must use the registered oracle path")
    out.parent.mkdir(parents=True, exist_ok=True)
    annotations, lineage = closed_session_tree(root, _allow_private_test=_evaluator is not None)
    paths = _skeleton_model_paths(endpoint_run, temporal_run, contract_data)
    endpoint_config, _ = _validate_skeleton_model(paths)
    if _evaluator is None:
        logits_by_id = _production_skeleton_logits(root, annotations, paths)
        mode = "production"
    else:
        logits_by_id = {key: list(value) for key, value in _evaluator(annotations).items()}
        mode = "private_test"
    if set(logits_by_id) != {row["event_id"] for row in annotations}:
        raise EvidenceError("skeleton evaluator did not return the exact closed event set")
    evaluation_labels = _evaluation_labels(
        root, annotations, _allow_private_test=_evaluator is not None
    )
    training_subjects = list(endpoint_config["protocol"]["fit_subjects"])
    rows = []
    for annotation in sorted(annotations, key=lambda row: row["event_id"]):
        logits = [float(value) for value in logits_by_id[annotation["event_id"]]]
        if len(logits) != 4 or not np.isfinite(logits).all():
            raise EvidenceError("skeleton evaluator must return four finite target logits")
        rows.append({
            "event_id": annotation["event_id"],
            "subject": annotation["subject"],
            "session": SESSION,
            "true_label": evaluation_labels[annotation["event_id"]],
            "logits": logits,
            "training_subjects": training_subjects,
            "protected_final_excluded": True,
        })
    receipt_path = out.with_name("skeleton_endpoint_receipt.json")
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "g2a_skeleton_endpoint",
        "model_files": {name: _repository_record(path) for name, path in paths.items()},
        "model_contract": {
            "name": "clean_phase32_stgcn_tcn_target_endpoint_v1",
            "target_class_ids": list(CLASSES),
            "window_frames": 45,
            "update_stride": 15,
            "decision_frame": "observation.frames.decision_frame",
        },
        "inference_receipt": receipt_path.relative_to(root).as_posix(),
        "closed_session_lineage": lineage,
        "subject_roles": {"N01": "held_out_g2a", "N02": "held_out_g2a"},
        "protected_final_excluded": True,
        "legacy_arrays_excluded": True,
        "training_authorized": False,
        "rows": rows,
    }
    _write_once(out, artifact)
    contexts = {
        subject: _session_context(root, subject, _allow_private_test=_evaluator is not None)
        for subject in SUBJECTS
    }
    receipt = {
        **_provenance(
            "g2a_skeleton_inference_receipt",
            [
                _record(root, out),
                *[
                    _record(
                        root,
                        root / f"subjects/{subject}/{SESSION}"
                        / contexts[subject]["manifest"]["skeleton_capture"]["path"],
                    )
                    for subject in SUBJECTS
                ],
            ],
            argv,
        ),
        "execution_mode": mode,
        "artifact_sha256": sha256_file(out),
        "builder_code_sha256": _builder_hashes(),
        "model_files": artifact["model_files"],
        "closed_session_lineage": lineage,
    }
    _write_once(receipt_path, receipt)
    return artifact


def _validate_skeleton_artifact(
    root: Path,
    skeleton_path: Path,
    *,
    _evaluator: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]] | None = None,
) -> tuple[Mapping[str, Any], list[Path]]:
    root = Path(root).resolve()
    artifact = _load_json(skeleton_path)
    expected_fields = {
        "schema_version", "artifact_type", "model_files", "model_contract",
        "inference_receipt", "closed_session_lineage", "subject_roles",
        "protected_final_excluded", "legacy_arrays_excluded",
        "training_authorized", "rows",
    }
    if not isinstance(artifact, Mapping) or set(artifact) != expected_fields:
        raise EvidenceError("skeleton endpoint artifact schema drift")
    if artifact["schema_version"] != SCHEMA_VERSION or artifact["artifact_type"] != "g2a_skeleton_endpoint":
        raise EvidenceError("invalid skeleton endpoint artifact")
    if artifact["subject_roles"] != {
        "N01": "held_out_g2a", "N02": "held_out_g2a"
    } or artifact["protected_final_excluded"] is not True or (
        artifact["legacy_arrays_excluded"] is not True
    ) or artifact["training_authorized"] is not False:
        raise EvidenceError("skeleton endpoint role/exclusion/authorization drift")
    model_files = artifact["model_files"]
    if not isinstance(model_files, Mapping) or set(model_files) != set(SKELETON_MODEL_FIELDS):
        raise EvidenceError("skeleton model-file contract drift")
    paths: dict[str, Path] = {}
    repository = _repository_root()
    for name, record in model_files.items():
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            raise EvidenceError("skeleton model-file record drift")
        path = repository / record["path"]
        if _repository_record(path) != record:
            raise EvidenceError("skeleton model-file hash drift")
        paths[name] = path
    _validate_skeleton_model(paths)
    expected_contract = {
        "name": "clean_phase32_stgcn_tcn_target_endpoint_v1",
        "target_class_ids": list(CLASSES),
        "window_frames": 45,
        "update_stride": 15,
        "decision_frame": "observation.frames.decision_frame",
    }
    if artifact["model_contract"] != expected_contract:
        raise EvidenceError("skeleton inference recipe drift")
    annotations, lineage = closed_session_tree(root, _allow_private_test=_evaluator is not None)
    evaluation_labels = _evaluation_labels(
        root, annotations, _allow_private_test=_evaluator is not None
    )
    if artifact["closed_session_lineage"] != lineage:
        raise EvidenceError("skeleton endpoint closed-session lineage drift")
    receipt_path = root / artifact["inference_receipt"]
    receipt = _load_json(receipt_path)
    mode = "private_test" if _evaluator is not None else "production"
    if not isinstance(receipt, Mapping) or receipt.get("artifact_type") != (
        "g2a_skeleton_inference_receipt"
    ) or receipt.get("execution_mode") != mode or receipt.get("artifact_sha256") != (
        sha256_file(skeleton_path)
    ) or receipt.get("builder_code_sha256") != _builder_hashes() or (
        receipt.get("model_files") != model_files
    ) or receipt.get("closed_session_lineage") != lineage or (
        receipt.get("training_authorized") is not False
    ):
        raise EvidenceError("skeleton inference receipt drift")
    _validate_records(root, receipt.get("source_hashes"))
    expected_logits = (
        {key: list(value) for key, value in _evaluator(annotations).items()}
        if _evaluator is not None
        else _production_skeleton_logits(root, annotations, paths)
    )
    rows = artifact["rows"]
    if not isinstance(rows, list) or len(rows) != 80:
        raise EvidenceError("skeleton endpoint row set is incomplete")
    by_annotation = {row["event_id"]: row for row in annotations}
    if {row.get("event_id") for row in rows if isinstance(row, Mapping)} != set(by_annotation):
        raise EvidenceError("skeleton endpoint event set drift")
    training_subjects = _load_json(paths["endpoint_config"])["protocol"]["fit_subjects"]
    for row in rows:
        source = by_annotation[row["event_id"]]
        expected_row = {
            "event_id": source["event_id"], "subject": source["subject"],
            "session": SESSION, "true_label": evaluation_labels[source["event_id"]],
            "logits": [float(value) for value in expected_logits[source["event_id"]]],
            "training_subjects": training_subjects,
            "protected_final_excluded": True,
        }
        if set(row) != set(expected_row) or any(
            row[key] != value for key, value in expected_row.items() if key != "logits"
        ) or not np.allclose(row["logits"], expected_row["logits"], rtol=0, atol=1e-7):
            raise EvidenceError("skeleton endpoint row does not replay from BVH/model inputs")
        _probabilities(row)
    return artifact, list(paths.values())


def run_two_way_oracle(root: Path, skeleton_path: Path, out: Path,
                       *, argv: Sequence[str],
                       _skeleton_evaluator: Callable[
                           [Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]
                       ] | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if skeleton_path.resolve() != (
        root / "oracle/skeleton_endpoint_predictions.json"
    ).resolve():
        raise EvidenceError("oracle must use the registered skeleton endpoint path")
    annotations, lineage = closed_session_tree(
        root, _allow_private_test=_skeleton_evaluator is not None
    )
    skeleton_artifact, _ = _validate_skeleton_artifact(
        root, skeleton_path, _evaluator=_skeleton_evaluator
    )
    evaluation_labels = _evaluation_labels(
        root,
        annotations,
        _allow_private_test=_skeleton_evaluator is not None,
    )
    rows = _oracle_rows(
        annotations, skeleton_artifact["rows"], lineage, evaluation_labels
    )
    for row in rows:
        row["skeleton_features"] = row["skeleton_probabilities"]
        row["combined_features"] = row["skeleton_probabilities"] + row["object_contact_vector"]
    sk_pred, sk = _evaluate_rows(rows, "skeleton_features")
    oc_pred, oc = _evaluate_rows(rows, "object_contact_vector")
    co_pred, combined = _evaluate_rows(rows, "combined_features")
    gains = {key: combined["directions"][key]["macro_f1"] - sk["directions"][key]["macro_f1"]
             for key in combined["directions"]}
    per_class_gain = {str(cls): combined["per_class_f1"][str(cls)] - sk["per_class_f1"][str(cls)]
                      for cls in CLASSES}
    direction_accuracies = {
        key: value["accuracy"] for key, value in combined["directions"].items()
    }
    gain = combined["macro_f1"] - sk["macro_f1"]
    passed = (
        all(value >= .85 for value in direction_accuracies.values())
        and combined["macro_f1"] >= .80 and gain >= .10
        and all(x > 0 for x in gains.values()) and per_class_gain["8"] >= .15
        and per_class_gain["9"] >= .15
    )
    report = {
        **_provenance("g2a_two_way_oracle", [
            *[_record(root, root / f"subjects/{subject}/{SESSION}/annotations/events.json")
              for subject in SUBJECTS],
            *[_record(root, root / f"receipts/{subject}_{SESSION}.json")
              for subject in SUBJECTS],
            _record(root, skeleton_path)
        ], argv),
        "recipe": RECIPE, "feature_schema": ORACLE_FEATURE_SCHEMA,
        "closed_session_lineage": lineage, "rows": rows,
        "predictions": {"skeleton": sk_pred, "object_contact": oc_pred, "combined": co_pred},
        "metrics": {"skeleton": sk, "object_contact": oc, "combined": combined},
        "direction_event_accuracies": direction_accuracies,
        "event_macro_f1": combined["macro_f1"],
        "macro_f1_gain_over_skeleton": gain,
        "direction_macro_f1_gains": gains,
        "per_class_f1_gains": per_class_gain,
        "passed": passed,
    }
    _write_once(out, report)
    return report


def recompute_oracle(artifact: Mapping[str, Any]) -> dict[str, Any]:
    if artifact.get("artifact_type") != "g2a_two_way_oracle" or artifact.get("recipe") != RECIPE:
        raise EvidenceError("oracle artifact type or recipe drift")
    if artifact.get("feature_schema") != ORACLE_FEATURE_SCHEMA:
        raise EvidenceError("oracle feature schema drift")
    rows = artifact.get("rows")
    predictions = artifact.get("predictions")
    if not isinstance(rows, list) or not isinstance(predictions, Mapping):
        raise EvidenceError("oracle rows/predictions missing")
    by_id = {row["event_id"]: row for row in rows}
    if len(by_id) != 80:
        raise EvidenceError("oracle source rows are incomplete")
    for row in rows:
        structured = row.get("object_contact_features")
        if not isinstance(structured, Mapping) or set(structured) != {
            "object_identity", "causal_hand_object_state", "visibility", "vector"
        }:
            raise EvidenceError("oracle structured feature fields drift")
        expected = [
            *structured["object_identity"],
            *structured["causal_hand_object_state"],
            *structured["visibility"],
        ]
        if structured["vector"] != expected or row.get("object_contact_vector") != expected or (
            len(expected) != ORACLE_FEATURE_LENGTH
        ):
            raise EvidenceError("oracle structured feature vector drift")
        if row.get("combined_features") != row.get("skeleton_probabilities") + expected:
            raise EvidenceError("oracle combined feature lineage drift")
    metrics = {}
    feature_keys = {
        "skeleton": "skeleton_features",
        "object_contact": "object_contact_vector",
        "combined": "combined_features",
    }
    for condition, feature_key in feature_keys.items():
        values = predictions.get(condition)
        if not isinstance(values, list) or len(values) != 80 or len({r["event_id"] for r in values}) != 80:
            raise EvidenceError(f"oracle {condition} predictions are incomplete")
        if set(r["event_id"] for r in values) != set(by_id):
            raise EvidenceError("oracle prediction/source-row drift")
        expected_values, _ = _evaluate_rows(rows, feature_key)
        expected_by_id = {row["event_id"]: row for row in expected_values}
        for value in values:
            expected = expected_by_id[value["event_id"]]
            if value.get("train_subject") != expected["train_subject"] or \
                    value.get("held_subject") != expected["held_subject"] or \
                    value.get("predicted_label") != expected["predicted_label"] or \
                    not np.allclose(value.get("logits"), expected["logits"], rtol=0, atol=1e-12):
                raise EvidenceError(f"oracle {condition} predictions or folds do not recompute")
        directions = {}
        for name, held in (("N01_to_N02", "N02"), ("N02_to_N01", "N01")):
            selected = [r for r in values if r["held_subject"] == held]
            if len(selected) != 40 or any(r["true_label"] != by_id[r["event_id"]]["true_label"] for r in selected):
                raise EvidenceError("oracle fold or true-label drift")
            directions[name] = _metric([r["true_label"] for r in selected], [r["predicted_label"] for r in selected])
        metrics[condition] = {
            **_metric([r["true_label"] for r in values], [r["predicted_label"] for r in values]),
            "directions": directions,
        }
    gains = {key: metrics["combined"]["directions"][key]["macro_f1"] -
             metrics["skeleton"]["directions"][key]["macro_f1"] for key in metrics["combined"]["directions"]}
    class_gains = {str(c): metrics["combined"]["per_class_f1"][str(c)] -
                   metrics["skeleton"]["per_class_f1"][str(c)] for c in CLASSES}
    direction_accuracies = {
        key: value["accuracy"] for key, value in metrics["combined"]["directions"].items()
    }
    gain = metrics["combined"]["macro_f1"] - metrics["skeleton"]["macro_f1"]
    passed = all(value >= .85 for value in direction_accuracies.values()) and (
        metrics["combined"]["macro_f1"] >= .80 and gain >= .10 and all(
        x > 0 for x in gains.values()
    ) and class_gains["8"] >= .15 and class_gains["9"] >= .15)
    return {
        "metrics": metrics, "direction_event_accuracies": direction_accuracies,
        "event_macro_f1": metrics["combined"]["macro_f1"],
        "macro_f1_gain_over_skeleton": gain, "direction_macro_f1_gains": gains,
        "per_class_f1_gains": class_gains, "passed": passed,
    }


def run_negative_controls(root: Path, oracle_path: Path, out: Path,
                          *, argv: Sequence[str],
                          _skeleton_evaluator: Callable[
                              [Sequence[Mapping[str, Any]]],
                              Mapping[str, Sequence[float]],
                          ] | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if oracle_path.resolve() != (root / "oracle/report.json").resolve():
        raise EvidenceError("negative controls must use the registered oracle path")
    oracle = _load_json(oracle_path)
    verified = verify_oracle(
        root, oracle_path, _skeleton_evaluator=_skeleton_evaluator
    )
    rows = oracle["rows"]
    controls: dict[str, Any] = {}
    transformed_by_name: dict[str, list[dict[str, Any]]] = {}
    for name in ("within_session_shuffle", "matched_wrong_object"):
        mappings = _expected_control_mappings(rows, name)
        transformed = _apply_control_mapping(rows, mappings, name)
        transformed_by_name[name] = transformed
        changed_fraction = validate_control_strength(
            name,
            sum(
                row["observed_object"] != row["transformed_object"]
                for row in transformed
            ),
            len(transformed),
        )
        predictions, metrics = _evaluate_control_rows(rows, transformed)
        correct_gain = verified["macro_f1_gain_over_skeleton"]
        control_gain = metrics["macro_f1"] - verified["metrics"]["skeleton"]["macro_f1"]
        removal = (correct_gain - control_gain) / correct_gain if correct_gain > 0 else -math.inf
        controls[name] = {
            "source_mappings": mappings,
            "changed_fraction": changed_fraction,
            "predictions": predictions, "metrics": metrics,
            "gain_over_skeleton": control_gain, "removal_fraction": removal,
            "classification": "pass" if removal >= .50 else "review" if removal >= .35 else "stop",
        }
    shuffle = transformed_by_name["within_session_shuffle"]
    wrong = transformed_by_name["matched_wrong_object"]
    if np.array_equal(
        np.asarray([row["combined_features"] for row in shuffle]),
        np.asarray([row["combined_features"] for row in wrong]),
    ) or controls["within_session_shuffle"]["predictions"] == (
        controls["matched_wrong_object"]["predictions"]
    ):
        raise EvidenceError("negative controls must have distinct features and predictions")
    report = {
        **_provenance("g2a_negative_controls", [_record(root, oracle_path)], argv),
        "oracle_sha256": sha256_file(oracle_path), "recipe": CONTROL_RECIPE,
        "closed_session_lineage": oracle["closed_session_lineage"], "controls": controls,
        "passed": all(v["classification"] == "pass" for v in controls.values()),
    }
    _write_once(out, report)
    return report


def recompute_controls(artifact: Mapping[str, Any], oracle: Mapping[str, Any]) -> dict[str, Any]:
    base = recompute_oracle(oracle)
    if artifact.get("artifact_type") != "g2a_negative_controls" or (
        artifact.get("recipe") != CONTROL_RECIPE
    ):
        raise EvidenceError("negative-control artifact type drift")
    rows = {r["event_id"]: r for r in oracle["rows"]}
    result = {}
    for name in ("within_session_shuffle", "matched_wrong_object"):
        control = artifact.get("controls", {}).get(name)
        mappings = control.get("source_mappings") if isinstance(control, Mapping) else None
        preds = control.get("predictions") if isinstance(control, Mapping) else None
        if not isinstance(mappings, list) or not isinstance(preds, list) or len(mappings) != 80 or len(preds) != 80:
            raise EvidenceError("control mappings/predictions are incomplete")
        if {m["event_id"] for m in mappings} != set(rows):
            raise EvidenceError("control source-row mismatch")
        expected_mapping = _expected_control_mappings(list(rows.values()), name)
        if mappings != expected_mapping:
            raise EvidenceError("control source mapping does not match registered algorithm")
        transformed = _apply_control_mapping(list(rows.values()), mappings, name)
        changed_fraction = validate_control_strength(
            name,
            sum(
                row["observed_object"] != row["transformed_object"]
                for row in transformed
            ),
            len(transformed),
        )
        if not math.isclose(
            changed_fraction, float(control.get("changed_fraction", math.nan)),
            rel_tol=0, abs_tol=1e-12,
        ):
            raise EvidenceError("control changed fraction does not recompute")
        expected_predictions, _ = _evaluate_control_rows(list(rows.values()), transformed)
        expected_by_id = {p["event_id"]: p for p in expected_predictions}
        for prediction in preds:
            expected = expected_by_id.get(prediction.get("event_id"))
            if expected is None or prediction.get("predicted_label") != expected["predicted_label"] or \
                    not np.allclose(prediction.get("logits"), expected["logits"], rtol=0, atol=1e-12):
                raise EvidenceError("control predictions do not recompute from source mappings")
        metric = _metric([p["true_label"] for p in preds], [p["predicted_label"] for p in preds])
        gain = metric["macro_f1"] - base["metrics"]["skeleton"]["macro_f1"]
        removal = (base["macro_f1_gain_over_skeleton"] - gain) / base["macro_f1_gain_over_skeleton"]
        result[name] = {"removal_fraction": removal,
                        "changed_fraction": changed_fraction,
                        "classification": "pass" if removal >= .50 else "review" if removal >= .35 else "stop"}
    transformed = {
        name: _apply_control_mapping(
            list(rows.values()),
            _expected_control_mappings(list(rows.values()), name),
            name,
        )
        for name in ("within_session_shuffle", "matched_wrong_object")
    }
    if np.array_equal(
        np.asarray([row["combined_features"] for row in transformed["within_session_shuffle"]]),
        np.asarray([row["combined_features"] for row in transformed["matched_wrong_object"]]),
    ) or artifact["controls"]["within_session_shuffle"]["predictions"] == (
        artifact["controls"]["matched_wrong_object"]["predictions"]
    ):
        raise EvidenceError("negative controls collapsed to identical evidence")
    return {"controls": result, "passed": all(v["classification"] == "pass" for v in result.values())}


def _evaluate_control_rows(
    original: Sequence[Mapping[str, Any]], transformed: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    transformed_by_id = {row["event_id"]: row for row in transformed}
    predictions = []
    directions = {}
    for train_subject, held_subject in (("N01", "N02"), ("N02", "N01")):
        train = [row for row in original if row["subject"] == train_subject]
        test = [
            transformed_by_id[row["event_id"]]
            for row in original if row["subject"] == held_subject
        ]
        logits = _fit_predict(
            np.asarray([row["combined_features"] for row in train], dtype=float),
            [row["true_label"] for row in train],
            np.asarray([row["combined_features"] for row in test], dtype=float),
        )
        predicted = [CLASSES[int(index)] for index in logits.argmax(1)]
        for row, scores, label in zip(test, logits.tolist(), predicted):
            predictions.append({
                "event_id": row["event_id"], "train_subject": train_subject,
                "held_subject": held_subject, "true_label": row["true_label"],
                "logits": scores, "predicted_label": label,
            })
        directions[f"{train_subject}_to_{held_subject}"] = _metric(
            [row["true_label"] for row in test], predicted
        )
    predictions.sort(key=lambda row: row["event_id"])
    overall = _metric(
        [row["true_label"] for row in predictions],
        [row["predicted_label"] for row in predictions],
    )
    return predictions, {"directions": directions, **overall}


def _expected_control_mappings(
    rows: Sequence[Mapping[str, Any]], name: str
) -> list[dict[str, str]]:
    if name not in {"within_session_shuffle", "matched_wrong_object"}:
        raise EvidenceError("unknown negative control")
    selected = sorted(rows, key=lambda row: row["event_id"])
    if len(selected) != 80 or len({row["event_id"] for row in selected}) != 80:
        raise EvidenceError("negative controls require 80 unique immutable rows")
    if name == "matched_wrong_object":
        return [
            {
                "event_id": row["event_id"],
                "source_event_id": row["event_id"],
                "transformed_object": (
                    "component"
                    if row["observed_object"] == "screwdriver"
                    else "screwdriver"
                ),
            }
            for row in selected
        ]
    by_stratum: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected:
        by_stratum[
            (row["subject"], row["session"], row["causal_hand_object_state"])
        ].append(row)
    result: list[dict[str, str]] = []
    for stratum in sorted(by_stratum):
        targets = sorted(by_stratum[stratum], key=lambda row: row["event_id"])
        donors = list(targets)
        random.Random(_seed(
            f"{CONTROL_RECIPE['seed_namespace']}:{':'.join(stratum)}"
        )).shuffle(donors)
        result.extend(
            {
                "event_id": target["event_id"],
                "source_event_id": donor["event_id"],
                "transformed_object": donor["observed_object"],
            }
            for target, donor in zip(targets, donors)
        )
    result.sort(key=lambda row: row["event_id"])
    changed = sum(
        row["transformed_object"] != next(
            source["observed_object"]
            for source in selected if source["event_id"] == row["event_id"]
        )
        for row in result
    )
    validate_control_strength(name, changed, len(result))
    return result


def validate_control_strength(name: str, changed: int, total: int) -> float:
    """Validate intervention strength before any negative-control metric runs."""

    if (
        isinstance(changed, bool)
        or isinstance(total, bool)
        or not isinstance(changed, int)
        or not isinstance(total, int)
        or total != 80
        or changed < 0
        or changed > total
    ):
        raise EvidenceError("negative-control changed count must be within an 80-row replay")
    fraction = changed / total
    if name == "within_session_shuffle":
        band = CONTROL_RECIPE["within_session_shuffle_changed_fraction"]
        if fraction < band["minimum"] or fraction > band["maximum"]:
            raise EvidenceError(
                "registered shuffle changed fraction must be within "
                f"[{band['minimum']}, {band['maximum']}] before metric evaluation"
            )
    elif name == "matched_wrong_object":
        if fraction != CONTROL_RECIPE["matched_wrong_object_changed_fraction"]:
            raise EvidenceError("matched wrong-object control must change exactly every row")
    else:
        raise EvidenceError("unknown negative control")
    return fraction


def _apply_control_mapping(
    rows: Sequence[Mapping[str, Any]],
    mappings: Sequence[Mapping[str, str]],
    name: str,
) -> list[dict[str, Any]]:
    by_id = {row["event_id"]: row for row in rows}
    transformed = []
    for mapping in mappings:
        target = by_id[mapping["event_id"]]
        donor = by_id[mapping["source_event_id"]]
        transformed_object = mapping["transformed_object"]
        if transformed_object not in {"screwdriver", "component"}:
            raise EvidenceError("control mapping has an invalid observed-object value")
        if name == "within_session_shuffle":
            if donor["subject"] != target["subject"] or donor["session"] != target["session"] or (
                donor["causal_hand_object_state"] != target["causal_hand_object_state"]
            ) or transformed_object != donor["observed_object"]:
                raise EvidenceError("shuffle mapping violates its causal-state stratum")
        elif name == "matched_wrong_object":
            opposite = (
                "component" if target["observed_object"] == "screwdriver"
                else "screwdriver"
            )
            if donor["event_id"] != target["event_id"] or transformed_object != opposite:
                raise EvidenceError("matched wrong-object mapping must be an exact object flip")
        else:
            raise EvidenceError("unknown negative control")
        source = target["object_contact_features"]
        changed = {
            "object_identity": [
                float(transformed_object == value)
                for value in ORACLE_FEATURE_SCHEMA["object_identity"]
            ],
            "causal_hand_object_state": list(source["causal_hand_object_state"]),
            "visibility": list(source["visibility"]),
        }
        changed["vector"] = [
            *changed["object_identity"],
            *changed["causal_hand_object_state"],
            *changed["visibility"],
        ]
        transformed.append({
            **target,
            "object_contact_features": changed,
            "object_contact_vector": changed["vector"],
            "combined_features": target["skeleton_probabilities"] + changed["vector"],
            "source_event_id": donor["event_id"],
            "transformed_object": transformed_object,
        })
    return transformed


def _decode_exact_rgb_frame(path: Path, frame: int, width: int, height: int) -> np.ndarray:
    command = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"select=eq(n\\,{frame})", "-fps_mode", "passthrough",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    try:
        raw = subprocess.run(command, check=True, capture_output=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise EvidenceError(f"exact RGB frame decode failed closed: {exc}") from exc
    expected = width * height * 3
    if len(raw) != expected:
        raise EvidenceError(f"exact RGB frame {frame} decoded {len(raw)} bytes, expected {expected}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)


def _event_feature_mapping(
    root: Path,
    annotation: Mapping[str, Any],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = context["manifest"]
    rgb = manifest["rgb_capture"]
    frame = annotation["frames"]["decision_frame"]
    timestamp = float(manifest["source_timestamps"]["rgb"][frame])
    source = root / f"subjects/{annotation['subject']}/{SESSION}" / rgb["path"]
    return {
        "event_id": annotation["event_id"],
        "subject": annotation["subject"],
        "session": SESSION,
        "source_rgb_path": source.relative_to(root).as_posix(),
        "source_rgb_sha256": sha256_file(source),
        "source_frame": frame,
        "feature_timestamp": timestamp,
        "causal_cutoff_timestamp": timestamp,
        "input_recipe": DINO_INPUT_RECIPE,
    }


def _extract_feature(
    image: Any,
    extractor: Callable[[Sequence[Any]], Any],
) -> list[float]:
    value = extractor([image])
    if isinstance(value, tuple) and len(value) == 2:
        cls, grid = value
        vector = np.concatenate([
            np.asarray(cls, dtype=np.float32).reshape(1, -1)[0],
            np.asarray(grid, dtype=np.float32).reshape(1, -1)[0],
        ])
    else:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (DINO_FEATURE_LENGTH,) or not np.isfinite(vector).all():
        raise EvidenceError("DINO extractor must return one finite 7680-vector")
    return [float(value) for value in vector]


def _expected_feature_rows(
    root: Path,
    *,
    _extractor: Callable[[Sequence[Any]], Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    private = _extractor is not None
    annotations, lineage = closed_session_tree(root, _allow_private_test=private)
    contexts = {
        subject: _session_context(root, subject, _allow_private_test=private)
        for subject in SUBJECTS
    }
    if _extractor is None:
        try:
            import torch
            from PIL import Image

            from .embed import dinov2_spatial_provenance, load_dinov2_spatial_encoder
        except ImportError as exc:
            raise EvidenceError(f"registered DINOv2 runtime unavailable: {exc}") from exc
        provenance = dinov2_spatial_provenance()
        extractor = load_dinov2_spatial_encoder(torch.device("cpu"))
    else:
        from PIL import Image

        provenance = PRIVATE_TEST_ENCODER_PROVENANCE
        extractor = _extractor
    schedules = {
        subject: {
            row["event_id"]: row for row in contexts[subject]["schedule"]["rows"]
        }
        for subject in SUBJECTS
    }
    rows, mappings = [], []
    for annotation in sorted(annotations, key=lambda row: row["event_id"]):
        context = contexts[annotation["subject"]]
        schedule = schedules[annotation["subject"]][annotation["event_id"]]
        mapping = _event_feature_mapping(root, annotation, context)
        rgb = context["manifest"]["rgb_capture"]
        if private:
            image = {
                "source_path": mapping["source_rgb_path"],
                "source_frame": mapping["source_frame"],
                "event_id": mapping["event_id"],
            }
        else:
            frame = _decode_exact_rgb_frame(
                root / mapping["source_rgb_path"],
                mapping["source_frame"],
                rgb["width"],
                rgb["height"],
            )
            image = Image.fromarray(frame)
        features = _extract_feature(image, extractor)
        mappings.append(mapping)
        rows.append({
            **mapping,
            "features": features,
            "model_input_fields": FEATURE_MODEL_INPUT_FIELDS,
            "scene": context["manifest"]["scene_id"],
            "object_location": "|".join(sorted((
                schedule["screwdriver_region"],
                schedule["component_region"],
            ))),
            "balanced_block": schedule["block"],
            "protected_final_excluded": True,
        })
    return rows, mappings, provenance, lineage


def build_dinov2_feature_cache(
    root: Path,
    out: Path,
    *,
    argv: Sequence[str],
    _extractor: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    """Build and receipt the fixed exact-frame DINOv2 cache."""

    root = Path(root).resolve()
    out = Path(out).resolve()
    if out != (root / "probe/dinov2_feature_cache.json").resolve():
        raise EvidenceError("DINO cache output must use the registered probe path")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, mappings, provenance, lineage = _expected_feature_rows(
        root, _extractor=_extractor
    )
    receipt_path = out.with_name("dinov2_feature_cache_receipt.json")
    source_paths = sorted({
        root / row["source_rgb_path"] for row in rows
    })
    cache = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "g2a_feature_cache",
        "encoder": "DINOv2",
        "encoder_provenance": provenance,
        "extraction_receipt": receipt_path.relative_to(root).as_posix(),
        "source_hashes": [_record(root, path) for path in source_paths],
        "frame_timestamp_mappings": mappings,
        "rows": rows,
        "feature_length": DINO_FEATURE_LENGTH,
        "protected_final_excluded": True,
        "legacy_arrays_excluded": True,
        "training_authorized": False,
    }
    _write_once(out, cache)
    receipt = {
        **_provenance(
            "g2a_dinov2_extraction_receipt",
            [_record(root, out), *cache["source_hashes"]],
            argv,
        ),
        "execution_mode": "private_test" if _extractor is not None else "production",
        "cache_sha256": sha256_file(out),
        "mapping_sha256": hashlib.sha256(canonical_json(mappings).encode()).hexdigest(),
        "encoder_provenance": provenance,
        "builder_code_sha256": _builder_hashes(),
        "closed_session_lineage": lineage,
    }
    _write_once(receipt_path, receipt)
    return cache


def validate_feature_cache(
    root: Path,
    cache_path: Path,
    *,
    _extractor: Callable[[Sequence[Any]], Any] | None = None,
) -> tuple[Mapping[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Replay exact media/frame/encoder extraction and compare every cache vector."""

    root = Path(root).resolve()
    cache_path = Path(cache_path)
    cache = _load_json(cache_path)
    if not isinstance(cache, Mapping) or set(cache) != FEATURE_CACHE_FIELDS:
        raise EvidenceError("feature-cache schema has extra or missing fields")
    if cache["schema_version"] != SCHEMA_VERSION or cache["artifact_type"] != "g2a_feature_cache" or (
        cache["encoder"] != "DINOv2"
    ) or cache["feature_length"] != DINO_FEATURE_LENGTH:
        raise EvidenceError("feature-cache identity/length drift")
    if cache["protected_final_excluded"] is not True or cache["legacy_arrays_excluded"] is not True or (
        cache["training_authorized"] is not False
    ):
        raise EvidenceError("feature cache must exclude protected-final and legacy data")
    _validate_records(root, cache["source_hashes"])
    rows, mappings, provenance, closed_lineage = _expected_feature_rows(
        root, _extractor=_extractor
    )
    if cache["encoder_provenance"] != provenance:
        raise EvidenceError("frozen DINOv2 encoder provenance mismatch")
    expected_rows = {row["event_id"]: row for row in rows}
    actual_rows = {
        row.get("event_id"): row for row in cache.get("rows", [])
        if isinstance(row, Mapping)
    }
    if len(actual_rows) != 80 or set(actual_rows) != set(expected_rows) or (
        cache["frame_timestamp_mappings"] != mappings
    ):
        raise EvidenceError("feature-cache event/frame mapping drift")
    for event_id, expected in expected_rows.items():
        actual = actual_rows[event_id]
        if set(actual) != FEATURE_ROW_FIELDS or any(
            actual[key] != value for key, value in expected.items() if key != "features"
        ) or not np.allclose(
            actual.get("features"), expected["features"], rtol=0, atol=1e-6
        ):
            raise EvidenceError(f"feature-cache row/vector does not replay: {event_id}")
    receipt_path = root / cache["extraction_receipt"]
    receipt = _load_json(receipt_path)
    mode = "private_test" if _extractor is not None else "production"
    if not isinstance(receipt, Mapping) or receipt.get("artifact_type") != (
        "g2a_dinov2_extraction_receipt"
    ) or receipt.get("execution_mode") != mode or receipt.get("cache_sha256") != (
        sha256_file(cache_path)
    ) or receipt.get("mapping_sha256") != hashlib.sha256(
        canonical_json(mappings).encode()
    ).hexdigest() or receipt.get("encoder_provenance") != provenance or (
        receipt.get("builder_code_sha256") != _builder_hashes()
    ) or receipt.get("closed_session_lineage") != closed_lineage or (
        receipt.get("training_authorized") is not False
    ):
        raise EvidenceError("DINO extraction receipt drift")
    _validate_records(root, receipt.get("source_hashes"))
    lineage = {
        "cache_sha256": sha256_file(cache_path),
        "extraction_receipt_sha256": sha256_file(receipt_path),
        "closed_session_lineage": closed_lineage,
        "event_ids": sorted(actual_rows),
        "feature_length": DINO_FEATURE_LENGTH,
    }
    return cache, [actual_rows[event] for event in sorted(actual_rows)], lineage


def run_shortcut_probes(root: Path, cache_path: Path, out: Path,
                        *, argv: Sequence[str], permutations: int = 199,
                        _extractor: Callable[[Sequence[Any]], Any] | None = None
                        ) -> dict[str, Any]:
    root = Path(root).resolve()
    if permutations != SHORTCUT_RECIPE["permutations"]:
        raise EvidenceError("shortcut permutation count is registered at 199")
    if cache_path.resolve() != (root / "probe/dinov2_feature_cache.json").resolve():
        raise EvidenceError("shortcut probe must use the registered DINO cache path")
    cache, rows, cache_lineage = validate_feature_cache(
        root, cache_path, _extractor=_extractor
    )
    results: dict[str, Any] = {
        "session": {
            "support": 1, "classification": "pass", "structurally_non_informative": True,
            "reason": "G2-A has only session_01 and session is absent from model inputs.",
        }
    }
    for nuisance in ("subject", "scene", "object_location"):
        labels = [r.get(nuisance) for r in rows]
        levels = sorted(set(labels), key=str)
        if len(levels) < 2 or min(Counter(labels).values()) < 4:
            results[nuisance] = {"support": len(levels), "classification": "review",
                                 "reason": "insufficient nuisance support"}
            continue
        x = np.asarray([r["features"] for r in rows], dtype=float)
        blocks = [int(r["balanced_block"]) for r in rows]
        folds = [(block - 1) % SHORTCUT_RECIPE["folds"] for block in blocks]
        def predict(label_values: Sequence[Any]) -> list[dict[str, Any]]:
            predictions = []
            for fold in range(SHORTCUT_RECIPE["folds"]):
                train = [i for i, value in enumerate(folds) if value != fold]
                test = [i for i, value in enumerate(folds) if value == fold]
                centroids = {}
                for level in levels:
                    indices = [
                        i for i in train if label_values[i] == level
                    ]
                    if indices:
                        centroids[level] = x[indices].mean(0)
                if not centroids:
                    raise EvidenceError("shortcut fold has no nuisance training support")
                for i in test:
                    pred = min(
                        centroids,
                        key=lambda level: float(((x[i] - centroids[level]) ** 2).sum()),
                    )
                    predictions.append({
                        "event_id": rows[i]["event_id"], "fold": fold,
                        "true_nuisance": label_values[i], "predicted_nuisance": pred,
                    })
            return sorted(predictions, key=lambda row: row["event_id"])
        predictions = predict(labels)
        observed = sum(p["true_nuisance"] == p["predicted_nuisance"] for p in predictions) / len(rows)
        chance = max(Counter(labels).values()) / len(labels)
        seed = _seed(f"{SHORTCUT_RECIPE['seed_namespace']}:{nuisance}")
        rng = random.Random(seed)
        permuted = []
        for _ in range(permutations):
            shuffled = list(labels)
            rng.shuffle(shuffled)
            permuted_predictions = predict(shuffled)
            permuted.append(sum(
                prediction["true_nuisance"] == prediction["predicted_nuisance"]
                for prediction in permuted_predictions
            ) / len(rows))
        p_value = (1 + sum(value >= observed for value in permuted)) / (permutations + 1)
        tolerance = .10
        classification = "pass" if observed <= chance + tolerance and p_value >= .05 else "stop"
        results[nuisance] = {
            "support": len(levels), "fold_assignments": folds, "predictions": predictions,
            "observed_accuracy": observed, "chance_baseline": chance,
            "tolerance": tolerance, "permutation_seed": seed,
            "permutation_count": permutations, "permutation_accuracies": permuted,
            "p_value": p_value, "classification": classification,
        }
    report = {
        **_provenance("g2a_shortcut_probes", [_record(root, cache_path)], argv),
        "recipe": {**SHORTCUT_RECIPE, "permutations": permutations},
        "feature_cache_lineage": cache_lineage,
        "results": results,
        "passed": all(v["classification"] == "pass" for v in results.values()),
    }
    _write_once(out, report)
    return report


def recompute_shortcuts(artifact: Mapping[str, Any]) -> dict[str, Any]:
    if artifact.get("artifact_type") != "g2a_shortcut_probes":
        raise EvidenceError("shortcut artifact type drift")
    recipe = artifact.get("recipe")
    if recipe != SHORTCUT_RECIPE:
        raise EvidenceError("shortcut recipe permits target-label leakage")
    results = artifact.get("results")
    if not isinstance(results, Mapping) or set(results) != {"subject", "scene", "object_location", "session"}:
        raise EvidenceError("shortcut nuisance set drift")
    recomputed = {}
    for name, result in results.items():
        if name == "session":
            if result.get("structurally_non_informative") is not True or result.get("support") != 1:
                raise EvidenceError("single-level session proof drift")
            recomputed[name] = "pass"
            continue
        predictions = result.get("predictions")
        if not isinstance(predictions, list):
            if result.get("classification") != "review" or "insufficient" not in result.get("reason", ""):
                raise EvidenceError("unsupported nuisance must enter review")
            recomputed[name] = "review"
            continue
        observed = sum(p["true_nuisance"] == p["predicted_nuisance"] for p in predictions) / len(predictions)
        permuted = result.get("permutation_accuracies")
        if not isinstance(permuted, list) or len(permuted) != result.get("permutation_count"):
            raise EvidenceError("shortcut permutation evidence incomplete")
        chance, tolerance = float(result["chance_baseline"]), float(result["tolerance"])
        p_value = (1 + sum(float(value) >= observed for value in permuted)) / (len(permuted) + 1)
        recomputed[name] = "pass" if observed <= chance + tolerance and p_value >= .05 else "stop"
    return {"classifications": recomputed, "passed": all(value == "pass" for value in recomputed.values())}


def run_frozen_feature_probe(root: Path, cache_path: Path, oracle_path: Path, out: Path,
                             *, argv: Sequence[str],
                             _extractor: Callable[[Sequence[Any]], Any] | None = None,
                             _skeleton_evaluator: Callable[
                                 [Sequence[Mapping[str, Any]]],
                                 Mapping[str, Sequence[float]],
                             ] | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if cache_path.resolve() != (root / "probe/dinov2_feature_cache.json").resolve() or (
        oracle_path.resolve() != (root / "oracle/report.json").resolve()
    ):
        raise EvidenceError("probe must use the registered cache and oracle paths")
    cache, rows, cache_lineage = validate_feature_cache(
        root, cache_path, _extractor=_extractor
    )
    oracle = _load_json(oracle_path)
    oracle_metrics = verify_oracle(
        root, oracle_path, _skeleton_evaluator=_skeleton_evaluator
    )
    oracle_rows = {r["event_id"]: r for r in oracle["rows"]}
    if len(rows) != 80 or len({r.get("event_id") for r in rows}) != 80 or \
            {r.get("event_id") for r in rows} != set(oracle_rows):
        raise EvidenceError("feature cache event set drift")
    prepared = []
    for row in rows:
        event_id = row["event_id"]
        if row.get("protected_final_excluded") is not True:
            raise EvidenceError("feature row did not exclude protected-final")
        features = row.get("features")
        if not isinstance(features, list) or not features or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in features
        ):
            raise EvidenceError("invalid raw feature array")
        source = oracle_rows[event_id]
        prepared.append({**source, "probe_features": features})
    predictions, metrics = _evaluate_rows(prepared, "probe_features")
    mean_accuracy = float(np.mean([x["accuracy"] for x in metrics["directions"].values()]))
    skeleton = oracle_metrics["metrics"]["skeleton"]["macro_f1"]
    oracle_gain = oracle_metrics["macro_f1_gain_over_skeleton"]
    recovery = (metrics["macro_f1"] - skeleton) / oracle_gain if oracle_gain > 0 else -math.inf
    classification = "pass" if mean_accuracy >= .75 and recovery >= .60 else (
        "review" if mean_accuracy >= .70 else "stop"
    )
    report = {
        **_provenance("g2a_frozen_feature_probe", [
            _record(root, cache_path), _record(root, oracle_path)
        ], argv),
        "recipe": RECIPE, "cache_contract": {
            "encoder": cache["encoder"], "encoder_provenance": cache["encoder_provenance"],
            "frame_timestamp_mappings_sha256": hashlib.sha256(
                canonical_json(cache["frame_timestamp_mappings"]).encode()
            ).hexdigest(),
        },
        "feature_cache_lineage": cache_lineage,
        "rows": prepared, "predictions": predictions, "metrics": metrics,
        "mean_per_subject_event_accuracy": mean_accuracy,
        "oracle_improvement_recovery": recovery,
        "classification": classification, "passed": classification == "pass",
    }
    _write_once(out, report)
    return report


def recompute_probe(
    artifact: Mapping[str, Any], oracle: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    if artifact.get("artifact_type") != "g2a_frozen_feature_probe" or artifact.get("recipe") != RECIPE:
        raise EvidenceError("probe artifact/recipe drift")
    predictions = artifact.get("predictions")
    rows = artifact.get("rows")
    if not isinstance(rows, list) or len(rows) != 80:
        raise EvidenceError("probe source rows incomplete")
    if not isinstance(predictions, list) or len(predictions) != 80 or len({r["event_id"] for r in predictions}) != 80:
        raise EvidenceError("probe predictions incomplete")
    expected_predictions, _ = _evaluate_rows(rows, "probe_features")
    expected_by_id = {row["event_id"]: row for row in expected_predictions}
    for prediction in predictions:
        expected = expected_by_id.get(prediction["event_id"])
        if expected is None or prediction.get("train_subject") != expected["train_subject"] or \
                prediction.get("held_subject") != expected["held_subject"] or \
                prediction.get("predicted_label") != expected["predicted_label"] or \
                not np.allclose(prediction.get("logits"), expected["logits"], rtol=0, atol=1e-12):
            raise EvidenceError("probe predictions or folds do not recompute")
    directions = {}
    for name, held in (("N01_to_N02", "N02"), ("N02_to_N01", "N01")):
        selected = [r for r in predictions if r["held_subject"] == held]
        if len(selected) != 40:
            raise EvidenceError("probe fold drift")
        directions[name] = _metric([r["true_label"] for r in selected], [r["predicted_label"] for r in selected])
    mean_accuracy = float(np.mean([m["accuracy"] for m in directions.values()]))
    overall = _metric(
        [r["true_label"] for r in predictions],
        [r["predicted_label"] for r in predictions],
    )
    result = {
        "mean_per_subject_event_accuracy": mean_accuracy,
        "event_macro_f1": overall["macro_f1"],
        "directions": directions,
    }
    if oracle is not None:
        oracle_result = recompute_oracle(oracle)
        skeleton = oracle_result["metrics"]["skeleton"]["macro_f1"]
        gain = oracle_result["macro_f1_gain_over_skeleton"]
        result["oracle_improvement_recovery"] = (
            (overall["macro_f1"] - skeleton) / gain if gain > 0 else -math.inf
        )
        result["passed"] = (
            mean_accuracy >= .75 and result["oracle_improvement_recovery"] >= .60
        )
    return result


def validate_scientific_artifact(root: Path, path: Path) -> Mapping[str, Any]:
    """Validate common provenance and byte hashes for any G2-A runner artifact."""

    artifact = _load_json(path)
    if not isinstance(artifact, Mapping) or artifact.get("schema_version") != SCHEMA_VERSION:
        raise EvidenceError("scientific artifact schema drift")
    if artifact.get("protected_final_excluded") is not True or artifact.get("legacy_arrays_excluded") is not True:
        raise EvidenceError("scientific artifact does not exclude forbidden sources")
    if artifact.get("training_authorized") is not False:
        raise EvidenceError("G2-A scientific artifacts can never authorize training")
    roles = artifact.get("subject_roles")
    if roles != {"N01": "g2a_capture_subject", "N02": "g2a_capture_subject"}:
        raise EvidenceError("scientific artifact subject-role drift")
    if not isinstance(artifact.get("invocation"), Mapping):
        raise EvidenceError("scientific invocation provenance missing")
    _validate_records(root, artifact.get("source_hashes"))
    return artifact


def _compare_replayed_artifact(
    stored: Mapping[str, Any], replayed: Mapping[str, Any], label: str
) -> None:
    """Compare the complete artifact body; argv is audit text, never eligibility."""

    left = {key: value for key, value in stored.items() if key != "invocation"}
    right = {key: value for key, value in replayed.items() if key != "invocation"}
    if left != right:
        raise EvidenceError(f"{label} artifact does not equal a fresh exact-input replay")


def verify_agreement(
    root: Path, path: Path, *, _allow_private_test: bool = False
) -> dict[str, Any]:
    root = Path(root).resolve()
    stored = validate_scientific_artifact(root, path)
    with tempfile.TemporaryDirectory() as temporary:
        replayed = run_agreement(
            root,
            root / "qa/primary_annotations.json",
            root / "qa/secondary_annotations.json",
            Path(temporary) / "agreement.json",
            argv=["v9_internal_replay"],
            _allow_private_test=_allow_private_test,
        )
    _compare_replayed_artifact(stored, replayed, "agreement")
    return recompute_agreement(replayed)


def verify_oracle(
    root: Path,
    path: Path,
    *,
    _skeleton_evaluator: Callable[
        [Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]
    ] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    stored = validate_scientific_artifact(root, path)
    with tempfile.TemporaryDirectory() as temporary:
        replayed = run_two_way_oracle(
            root,
            root / "oracle/skeleton_endpoint_predictions.json",
            Path(temporary) / "oracle.json",
            argv=["v9_internal_replay"],
            _skeleton_evaluator=_skeleton_evaluator,
        )
    _compare_replayed_artifact(stored, replayed, "oracle")
    return recompute_oracle(replayed)


def verify_controls(
    root: Path,
    path: Path,
    *,
    _skeleton_evaluator: Callable[
        [Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]
    ] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    stored = validate_scientific_artifact(root, path)
    verify_oracle(
        root, root / "oracle/report.json",
        _skeleton_evaluator=_skeleton_evaluator,
    )
    oracle = _load_json(root / "oracle/report.json")
    with tempfile.TemporaryDirectory() as temporary:
        replayed = run_negative_controls(
            root,
            root / "oracle/report.json",
            Path(temporary) / "controls.json",
            argv=["v9_internal_replay"],
            _skeleton_evaluator=_skeleton_evaluator,
        )
    _compare_replayed_artifact(stored, replayed, "negative-control")
    return recompute_controls(replayed, oracle)


def verify_shortcuts(
    root: Path,
    path: Path,
    *,
    _extractor: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    stored = validate_scientific_artifact(root, path)
    with tempfile.TemporaryDirectory() as temporary:
        replayed = run_shortcut_probes(
            root,
            root / "probe/dinov2_feature_cache.json",
            Path(temporary) / "shortcuts.json",
            argv=["v9_internal_replay"],
            permutations=SHORTCUT_RECIPE["permutations"],
            _extractor=_extractor,
        )
    _compare_replayed_artifact(stored, replayed, "shortcut")
    return recompute_shortcuts(replayed)


def verify_probe(
    root: Path,
    path: Path,
    *,
    _extractor: Callable[[Sequence[Any]], Any] | None = None,
    _skeleton_evaluator: Callable[
        [Sequence[Mapping[str, Any]]], Mapping[str, Sequence[float]]
    ] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    stored = validate_scientific_artifact(root, path)
    with tempfile.TemporaryDirectory() as temporary:
        replayed = run_frozen_feature_probe(
            root,
            root / "probe/dinov2_feature_cache.json",
            root / "oracle/report.json",
            Path(temporary) / "probe.json",
            argv=["v9_internal_replay"],
            _extractor=_extractor,
            _skeleton_evaluator=_skeleton_evaluator,
        )
    _compare_replayed_artifact(stored, replayed, "frozen-probe")
    oracle = _load_json(root / "oracle/report.json")
    return recompute_probe(replayed, oracle)
