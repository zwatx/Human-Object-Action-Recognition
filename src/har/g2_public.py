"""Immutable, blinded public-InHARD annotation preparation for G2-Public.

This path is deliberately separate from G2-A. Private InHARD labels are used
only to construct a balanced sample and are never emitted into public
assignments, annotation pages, filenames, or learned features.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = 1
CONFIG_SCHEMA_VERSION = 2
SOURCE_CONTRACT_EVIDENCE_PATH = Path(
    "docs/model_recovery/g2_public_source_contract_v2.json"
)
SOURCE_CONTRACT_EVIDENCE_SHA256 = (
    "369172d1dc605877d1c63dc6399934c09e01b5263ec1e35da56cf26469e0d849"
)
PUBLIC_ROW_KEYS = {
    "review_id",
    "media_filename",
    "subject_alias",
    "clip_timing",
}
PUBLIC_TIMING_KEYS = {"start_seconds", "stop_seconds", "duration_seconds"}
EXPECTED_PUBLIC_FILES = {
    "primary_assignment.json",
    "secondary_qa_assignment.json",
    "primary_annotation.html",
    "secondary_qa_annotation.html",
}
SELECTION_ARTIFACT_PATHS = {
    "private/selection.json",
    "private/selection_receipt.json",
    "public/primary_assignment.json",
    "public/secondary_qa_assignment.json",
    "public/primary_annotation.html",
    "public/secondary_qa_annotation.html",
}
SELECTION_COMPLETE_PATH = Path("private/selection_bundle_complete.json")
SOURCE_NAMES = {
    "sequence_index.json": "sequence_index",
    "classes.json": "classes",
    "clean_oof_manifest.json": "clean_oof_manifest",
}
INFLUENCE_FIELDS = (
    "gradient_fit_subjects",
    "checkpoint_selection_subjects",
    "calibration_subjects",
)
RECORDINGS = ("P15_R01", "P15_R02", "P16_R01", "P16_R02")
PUBLIC_OBJECT_ALIASES = {"object_a", "object_b", "unclear"}
PUBLIC_LEAKAGE_TOKENS = (
    b"screwdriver",
    b"component",
    b"take",
    b"put down",
    b"put_down",
    b"p15",
    b"p16",
    b"csv_row",
    b"class_id",
)
PUBLIC_CLASS_VALUE_PATTERNS = (
    re.compile(rb"""value\s*=\s*["'](?:2|3|8|9)["']""", re.IGNORECASE),
    re.compile(
        rb'''"(?:class|label|target)[^"]*"\s*:\s*["']?(?:2|3|8|9)["']?(?:\D|$)''',
        re.IGNORECASE,
    ),
    re.compile(rb'''(?:^|[,{])\s*"(?:2|3|8|9)"\s*:''', re.IGNORECASE),
)


class G2PublicError(RuntimeError):
    """Fail-closed G2-Public validation or runtime error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_once_json(path: Path, value: Any) -> None:
    """Atomically create a JSON claim without replacing existing bytes."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.claim.tmp"
    )
    try:
        with temporary.open("x") as handle:
            handle.write(canonical_json(value))
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise G2PublicError(
                f"one-shot G2-Public artifact already exists: {path}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def _path_lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_staged_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _write_exclusive_file(path: Path, payload: bytes, label: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o444)
    except FileExistsError as exc:
        raise G2PublicError(f"{label} already exists: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # The exclusive path is permanent failed evidence even if its write failed.
        raise


def _publish_file_once(source: Path, destination: Path, label: str) -> None:
    """Publish existing bytes without a check/rename overwrite race."""

    try:
        os.link(source, destination)
    except FileExistsError as exc:
        raise G2PublicError(f"refusing to overwrite {label}: {destination}") from exc
    source.unlink()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _load_json(path: Path) -> Any:
    try:
        if path.is_symlink():
            raise G2PublicError(f"symlink input is not allowed: {path}")
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise G2PublicError(f"invalid JSON input {path}: {exc}") from exc


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise G2PublicError(
            f"{label} key drift: expected {sorted(expected)}, got {sorted(actual)}"
        )


def _hash_binding(
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    repository_root: Path,
) -> dict[str, str]:
    helper_path = _fetch_helper_path(repository_root)
    return {
        "sequence_index.json": sha256_file(sequence_index_path),
        "classes.json": sha256_file(classes_path),
        "clean_oof_manifest.json": sha256_file(oof_manifest_path),
        "fetch_inhard_rgb.py": sha256_file(helper_path),
        "selection_source_code.py": sha256_file(Path(__file__)),
        "selection_config.json": sha256_file(config_path),
    }


def _fetch_helper_path(repository_root: Path) -> Path:
    raw_root = Path(repository_root)
    if raw_root.is_symlink():
        raise G2PublicError(f"repository root symlinks are not allowed: {raw_root}")
    root = raw_root.resolve()
    if not root.is_dir():
        raise G2PublicError(f"repository root is not a safe directory: {root}")
    helper_path = root / "scripts" / "fetch_inhard_rgb.py"
    if not helper_path.is_file() or helper_path.is_symlink():
        raise G2PublicError(f"reviewed sparse fetch helper is missing or unsafe: {helper_path}")
    if helper_path.resolve().parent != (root / "scripts").resolve():
        raise G2PublicError("sparse fetch helper escapes repository scripts directory")
    return helper_path


def assert_no_public_leakage_bytes(name: str, payload: bytes) -> None:
    """Reject private target semantics in a public artifact or export."""

    folded_name = name.encode("utf-8").lower()
    folded_payload = payload.lower()
    for token in PUBLIC_LEAKAGE_TOKENS:
        if token in folded_name or token in folded_payload:
            raise G2PublicError(
                f"private token {token.decode()!r} leaked in public artifact {name}"
            )
    for pattern in PUBLIC_CLASS_VALUE_PATTERNS:
        if pattern.search(folded_name) or pattern.search(folded_payload):
            raise G2PublicError(
                f"private class semantic leaked in public artifact {name}"
            )


def _repository_artifact_path(
    repository_root: Path,
    relative: str,
    label: str,
) -> Path:
    raw_root = Path(repository_root)
    if raw_root.is_symlink():
        raise G2PublicError(f"repository root symlinks are not allowed: {raw_root}")
    root = raw_root.resolve()
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise G2PublicError(f"{label} path must be repository-relative: {relative}")
    path = root / relative_path
    try:
        path.resolve().relative_to(root)
    except ValueError as exc:
        raise G2PublicError(f"{label} path escapes repository root: {relative}") from exc
    if not path.is_file() or path.is_symlink():
        raise G2PublicError(f"{label} is missing or unsafe: {relative}")
    return path


def _replay_hashed_artifacts(
    repository_root: Path,
    artifacts: Any,
    label: str,
) -> None:
    if not isinstance(artifacts, list) or not artifacts:
        raise G2PublicError(f"{label} artifacts are missing")
    seen: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise G2PublicError(f"{label} artifact must be an object")
        _require_exact_keys(artifact, {"path", "sha256"}, f"{label} artifact")
        relative = artifact["path"]
        expected_sha256 = artifact["sha256"]
        if (
            not isinstance(relative, str)
            or relative in seen
            or not isinstance(expected_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        ):
            raise G2PublicError(f"{label} artifact binding is invalid")
        seen.add(relative)
        path = _repository_artifact_path(repository_root, relative, label)
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise G2PublicError(
                f"{label} hash drift for {relative}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )


def _validate_source_contract_evidence(
    repository_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    binding = config.get("source_contract_evidence")
    expected_binding = {
        "path": SOURCE_CONTRACT_EVIDENCE_PATH.as_posix(),
        "sha256": SOURCE_CONTRACT_EVIDENCE_SHA256,
    }
    if binding != expected_binding:
        raise G2PublicError(
            "production source-contract evidence path or SHA-256 drifted"
        )
    evidence_path = _repository_artifact_path(
        repository_root,
        SOURCE_CONTRACT_EVIDENCE_PATH.as_posix(),
        "source-contract evidence",
    )
    actual_evidence_sha256 = sha256_file(evidence_path)
    if actual_evidence_sha256 != SOURCE_CONTRACT_EVIDENCE_SHA256:
        raise G2PublicError(
            "source-contract evidence hash drift: expected "
            f"{SOURCE_CONTRACT_EVIDENCE_SHA256}, got {actual_evidence_sha256}"
        )
    evidence = _load_json(evidence_path)
    if not isinstance(evidence, dict):
        raise G2PublicError("source-contract evidence must be an object")
    _require_exact_keys(
        evidence,
        {
            "schema",
            "schema_version",
            "path_name",
            "derived_official_source_contract",
            "failed_real_probe",
            "receipts",
            "selection_sequence_frame_counts",
            "supersedes",
            "training_authorized",
            "merger_training_justified",
        },
        "source-contract evidence",
    )
    if (
        evidence["schema"] != "har_g2_public_source_contract_evidence"
        or evidence["schema_version"] != 1
        or evidence["path_name"] != "G2-Public"
        or evidence["training_authorized"] is not False
        or evidence["merger_training_justified"] is not False
    ):
        raise G2PublicError("source-contract evidence identity/authorization drifted")
    supersedes = evidence["supersedes"]
    failed_probe = evidence["failed_real_probe"]
    if not isinstance(supersedes, dict) or not isinstance(failed_probe, dict):
        raise G2PublicError("source-contract supersession evidence is invalid")
    _require_exact_keys(supersedes, {"reason", "v1_artifacts"}, "v1 supersession")
    _require_exact_keys(
        failed_probe,
        {"artifacts", "observed_p15_r01"},
        "failed real probe",
    )
    if (
        not isinstance(supersedes["reason"], str)
        or "not the decoded official MP4 frame counts" not in supersedes["reason"]
        or "10414" not in supersedes["reason"]
    ):
        raise G2PublicError("source-contract supersession reason is incomplete")
    _replay_hashed_artifacts(
        repository_root, supersedes["v1_artifacts"], "superseded v1"
    )
    _replay_hashed_artifacts(
        repository_root, failed_probe["artifacts"], "failed real probe"
    )

    receipts = evidence["receipts"]
    if not isinstance(receipts, list) or len(receipts) != len(RECORDINGS):
        raise G2PublicError("source-contract evidence must contain four receipts")
    derived_frames: dict[str, int] = {}
    derived_bytes: dict[str, int] = {}
    derived_sha256: dict[str, str] = {}
    widths: set[int] = set()
    heights: set[int] = set()
    frame_rates: set[float] = set()
    for expected_recording, entry in zip(RECORDINGS, receipts, strict=True):
        if not isinstance(entry, dict):
            raise G2PublicError("source-contract receipt entry must be an object")
        _require_exact_keys(
            entry,
            {"recording", "receipt_path", "receipt_sha256", "official_source"},
            "source-contract receipt entry",
        )
        recording = entry["recording"]
        receipt_path_text = entry["receipt_path"]
        receipt_sha256 = entry["receipt_sha256"]
        source = entry["official_source"]
        if (
            recording != expected_recording
            or not isinstance(receipt_path_text, str)
            or not isinstance(receipt_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", receipt_sha256)
            or not isinstance(source, dict)
        ):
            raise G2PublicError("source-contract receipt binding drifted")
        _require_exact_keys(
            source,
            {
                "source_path",
                "sha256",
                "bytes",
                "width",
                "height",
                "pixel_format",
                "pixel_format_evidence",
                "frames_per_second",
                "r_frame_rate",
                "decoded_frame_count",
            },
            f"{recording} official source evidence",
        )
        receipt_path = _repository_artifact_path(
            repository_root, receipt_path_text, f"{recording} historical receipt"
        )
        if sha256_file(receipt_path) != receipt_sha256:
            raise G2PublicError(f"historical receipt hash drift for {recording}")
        receipt = _load_json(receipt_path)
        video = receipt.get("video") if isinstance(receipt, dict) else None
        ffprobe = video.get("ffprobe") if isinstance(video, dict) else None
        if (
            receipt.get("recording") != recording
            or not isinstance(video, dict)
            or not isinstance(ffprobe, dict)
        ):
            raise G2PublicError(f"historical receipt content drift for {recording}")
        try:
            receipt_frames = int(ffprobe["nb_frames"])
        except (KeyError, TypeError, ValueError) as exc:
            raise G2PublicError(
                f"historical receipt frame count is invalid for {recording}"
            ) from exc
        receipt_source = {
            "source_path": video.get("path"),
            "sha256": video.get("sha256"),
            "bytes": video.get("bytes"),
            "width": ffprobe.get("width"),
            "height": ffprobe.get("height"),
            "frames_per_second": ffprobe.get("fps"),
            "r_frame_rate": ffprobe.get("r_frame_rate"),
            "decoded_frame_count": receipt_frames,
        }
        if any(source[key] != value for key, value in receipt_source.items()):
            raise G2PublicError(
                f"source-contract evidence does not replay receipt for {recording}"
            )
        derived_frames[recording] = receipt_frames
        derived_bytes[recording] = video["bytes"]
        derived_sha256[recording] = video["sha256"]
        widths.add(ffprobe["width"])
        heights.add(ffprobe["height"])
        frame_rates.add(ffprobe["fps"])
    if len(widths) != 1 or len(heights) != 1 or len(frame_rates) != 1:
        raise G2PublicError("historical receipt geometry or FPS is inconsistent")
    derived_contract = {
        "expected_decoded_frames": derived_frames,
        "expected_source_bytes": derived_bytes,
        "expected_source_sha256": derived_sha256,
        "frames_per_second": next(iter(frame_rates)),
        "height": next(iter(heights)),
        "width": next(iter(widths)),
    }
    if evidence["derived_official_source_contract"] != derived_contract:
        raise G2PublicError("receipt-derived official source contract drifted")
    observed = failed_probe["observed_p15_r01"]
    if (
        not isinstance(observed, dict)
        or observed.get("decoded_frame_count") != derived_frames["P15_R01"]
        or observed.get("width") != derived_contract["width"]
        or observed.get("height") != derived_contract["height"]
        or observed.get("frames_per_second") != derived_contract["frames_per_second"]
        or observed.get("pixel_format") != "yuv420p"
    ):
        raise G2PublicError("failed real P15_R01 probe does not replay the receipts")
    return evidence


def _validate_config(
    config: Any,
    repository_root: Path,
) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise G2PublicError("G2-Public config must be an object")
    if (
        config.get("schema") != "har_g2_public_config"
        or config.get("schema_version") != CONFIG_SCHEMA_VERSION
        or config.get("path_name") != "G2-Public"
    ):
        raise G2PublicError(
            "active production config must be the superseding G2-Public v2 contract"
        )
    required = {
        "schema",
        "schema_version",
        "path_name",
        "selection_seed",
        "primary_order_seed",
        "secondary_qa_seed",
        "subjects",
        "recordings",
        "target_classes",
        "private_object_alias_by_class",
        "events_per_subject_class",
        "secondary_qa_per_subject_class",
        "minimum_recording_support_when_multiple_have_candidates",
        "fetch_helper_sha256",
        "selection_sequence_frame_counts",
        "source_contract_evidence",
        "supersedes",
        "official_source_contract",
        "clip_recipe",
        "source_sha256",
    }
    _require_exact_keys(config, required, "config")
    evidence = _validate_source_contract_evidence(repository_root, config)
    if config["subjects"] != {"P15": "A", "P16": "B"}:
        raise G2PublicError("config must use held-out P15/P16 with public aliases A/B")
    if config["recordings"] != [
        *RECORDINGS,
    ]:
        raise G2PublicError("config recording allowlist drifted")
    if config["target_classes"] != {
        "2": "Take screwdriver",
        "3": "Put down screwdriver",
        "8": "Take component",
        "9": "Put down component",
    }:
        raise G2PublicError("config target-class registration drifted")
    if config["private_object_alias_by_class"] != {
        "2": "object_a",
        "3": "object_a",
        "8": "object_b",
        "9": "object_b",
    }:
        raise G2PublicError("private object-alias mapping drifted")
    for field in ("selection_seed", "primary_order_seed", "secondary_qa_seed"):
        if not isinstance(config[field], int) or isinstance(config[field], bool):
            raise G2PublicError(f"{field} must be an integer")
    if config["events_per_subject_class"] != 10:
        raise G2PublicError("G2-Public requires exactly 10 events per subject/class")
    if config["secondary_qa_per_subject_class"] != 4:
        raise G2PublicError("G2-Public requires exactly 4 QA events per subject/class")
    if config["minimum_recording_support_when_multiple_have_candidates"] != 2:
        raise G2PublicError("G2-Public minimum recording support must remain 2")
    if (
        not isinstance(config["fetch_helper_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", config["fetch_helper_sha256"])
    ):
        raise G2PublicError("invalid registered fetch-helper SHA-256")
    contract = config["official_source_contract"]
    expected_contract = {
        "zenodo_record",
        "archive_prefix",
        "video_stream_count",
        "width",
        "height",
        "pixel_format",
        "frames_per_second",
        "frames_per_second_tolerance",
        "decoded_frame_hash_method",
        "expected_decoded_frames",
        "expected_source_sha256",
        "expected_source_bytes",
    }
    if not isinstance(contract, dict):
        raise G2PublicError("official_source_contract must be an object")
    _require_exact_keys(contract, expected_contract, "official_source_contract")
    if (
        contract["zenodo_record"] != 4003541
        or contract["archive_prefix"] != "Online/RGB"
        or contract["video_stream_count"] != 1
        or contract["width"] != 1280
        or contract["height"] != 720
        or contract["pixel_format"] != "yuv420p"
        or contract["frames_per_second"] != 29.97002997002997
        or contract["frames_per_second_tolerance"] != 1e-9
        or contract["decoded_frame_hash_method"]
        != "ffmpeg_framemd5_sha256_ordered_v1"
        or contract["expected_decoded_frames"]
        != evidence["derived_official_source_contract"]["expected_decoded_frames"]
        or contract["expected_source_sha256"]
        != evidence["derived_official_source_contract"]["expected_source_sha256"]
        or contract["expected_source_bytes"]
        != evidence["derived_official_source_contract"]["expected_source_bytes"]
    ):
        raise G2PublicError("official InHARD source contract drifted")
    if (
        config["selection_sequence_frame_counts"]
        != evidence["selection_sequence_frame_counts"]
    ):
        raise G2PublicError("accepted selection sequence frame counts drifted")
    if config["supersedes"] != evidence["supersedes"]:
        raise G2PublicError("v1 supersession binding drifted")
    recipe = config["clip_recipe"]
    expected_recipe = {
        "name",
        "pre_context_frames",
        "post_context_frames",
        "minimum_post_boundary_frames",
        "adjacent_target_policy",
        "frame_selection",
        "geometry",
        "frame_rate",
        "metadata_policy",
        "video_codec",
        "pixel_format",
        "lossless_mode",
        "encoder_preset",
        "encoder_threads",
    }
    if not isinstance(recipe, dict):
        raise G2PublicError("clip_recipe must be an object")
    _require_exact_keys(recipe, expected_recipe, "clip_recipe")
    if (
        recipe["pre_context_frames"] != 45
        or recipe["name"] != "full_official_source_composite_v1"
        or recipe["post_context_frames"] != 30
        or recipe["minimum_post_boundary_frames"] != 5
        or recipe["post_context_frames"] < recipe["minimum_post_boundary_frames"]
        or recipe["adjacent_target_policy"]
        != "exclude_candidates_whose_fixed_context_overlaps_another_target_event"
        or recipe["frame_selection"]
        != "source_frame_indices_start_inclusive_stop_exclusive"
        or recipe["geometry"] != "preserve_official_source_1280x720"
        or recipe["frame_rate"] != "preserve_official_source"
        or recipe["metadata_policy"] != "strip_all_input_metadata_and_chapters"
        or recipe["video_codec"] != "libx264"
        or recipe["pixel_format"] != "yuv420p"
        or recipe["lossless_mode"] != "crf_0"
        or recipe["encoder_preset"] != "medium"
        or recipe["encoder_threads"] != 1
    ):
        raise G2PublicError("registered clip recipe drifted")
    expected_sources = set(SOURCE_NAMES)
    if not isinstance(config["source_sha256"], dict):
        raise G2PublicError("source_sha256 must be an object")
    _require_exact_keys(config["source_sha256"], expected_sources, "source_sha256")
    for name, digest in config["source_sha256"].items():
        if not isinstance(digest, str) or len(digest) != 64:
            raise G2PublicError(f"invalid registered SHA-256 for {name}")
    return config


def _validate_registered_sources(config: Mapping[str, Any], bindings: Mapping[str, str]) -> None:
    for name, expected in config["source_sha256"].items():
        actual = bindings[name]
        if actual != expected:
            raise G2PublicError(
                f"registered source hash drift for {name}: expected {expected}, got {actual}"
            )
    if bindings.get("fetch_inhard_rgb.py") != config["fetch_helper_sha256"]:
        raise G2PublicError(
            "registered fetch-helper hash drift: expected "
            f"{config['fetch_helper_sha256']}, got {bindings.get('fetch_inhard_rgb.py')}"
        )


def _validate_manifest_source_contract(
    private_manifest: Mapping[str, Any],
    repository_root: Path,
) -> None:
    selection_spec = private_manifest.get("selection_spec")
    if not isinstance(selection_spec, dict):
        raise G2PublicError("private selection source contract is missing")
    binding = selection_spec.get("source_contract_evidence")
    evidence = _validate_source_contract_evidence(
        repository_root, {"source_contract_evidence": binding}
    )
    contract = selection_spec.get("official_source_contract")
    derived = evidence["derived_official_source_contract"]
    if (
        not isinstance(contract, dict)
        or contract.get("expected_decoded_frames")
        != derived["expected_decoded_frames"]
        or contract.get("expected_source_sha256")
        != derived["expected_source_sha256"]
        or contract.get("expected_source_bytes") != derived["expected_source_bytes"]
        or selection_spec.get("selection_sequence_frame_counts")
        != evidence["selection_sequence_frame_counts"]
        or selection_spec.get("supersedes") != evidence["supersedes"]
    ):
        raise G2PublicError("private selection source-contract replay failed")


def _validate_classes(classes: Any, config: Mapping[str, Any]) -> None:
    if not isinstance(classes, list):
        raise G2PublicError("classes.json must be a list")
    by_id = {
        str(row.get("id")): row.get("label")
        for row in classes
        if isinstance(row, dict)
    }
    for class_id, label in config["target_classes"].items():
        if by_id.get(class_id) != label:
            raise G2PublicError(
                f"classes.json mismatch for class {class_id}: expected {label!r}"
            )


def _validate_oof_exclusion(manifest: Any, subjects: Sequence[str]) -> None:
    if not isinstance(manifest, dict):
        raise G2PublicError("clean OOF manifest must be an object")
    if manifest.get("scientific_provenance_eligible") is not True:
        raise G2PublicError("clean OOF manifest is not scientific-provenance eligible")
    if manifest.get("merger_training_justified") is not False:
        raise G2PublicError("clean OOF manifest must not justify merger training")
    if manifest.get("protected_final_included") is not False:
        raise G2PublicError("clean OOF manifest includes protected-final data")
    folds = manifest.get("expert_influence_subjects_by_fold")
    if not isinstance(folds, dict):
        raise G2PublicError("clean OOF manifest lacks per-fold influence provenance")
    for subject in subjects:
        fold_name = f"held_{subject}"
        fold = folds.get(fold_name)
        if not isinstance(fold, dict) or not fold:
            raise G2PublicError(f"clean OOF manifest lacks {fold_name}")
        expected_experts = {"skeleton", "object"}
        if set(fold) != expected_experts:
            raise G2PublicError(
                f"clean OOF manifest expert set drift for {fold_name}: "
                f"expected {sorted(expected_experts)}, got {sorted(fold)}"
            )
        for expert, influence in fold.items():
            if not isinstance(influence, dict):
                raise G2PublicError(f"invalid influence entry for {fold_name}/{expert}")
            for field in INFLUENCE_FIELDS:
                values = influence.get(field)
                if not isinstance(values, list) or any(
                    not isinstance(value, str) for value in values
                ):
                    raise G2PublicError(
                        f"invalid {field} for {fold_name}/{expert}"
                    )
                if subject in values:
                    raise G2PublicError(
                        f"{subject} appears in {field} for its held-out fold "
                        f"{fold_name}/{expert}"
                    )


def _recording_entries(
    sequence_index: Any,
    recordings: set[str],
    expected_frames: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    if not isinstance(sequence_index, dict):
        raise G2PublicError("sequence_index.json must be an object")
    splits = sequence_index.get("splits")
    if not isinstance(splits, dict):
        raise G2PublicError("sequence index lacks splits")
    found: dict[str, dict[str, Any]] = {}
    for rows in splits.values():
        if not isinstance(rows, list):
            raise G2PublicError("sequence-index split must be a list")
        for row in rows:
            if isinstance(row, dict) and row.get("recording") in recordings:
                recording = row["recording"]
                if recording in found:
                    raise G2PublicError(f"duplicate recording in sequence index: {recording}")
                found[recording] = row
    missing = recordings - set(found)
    extra = set(found) - recordings
    if missing or extra:
        raise G2PublicError(
            f"recording allowlist mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    for recording, expected in expected_frames.items():
        actual = found[recording].get("frames")
        if actual != expected:
            raise G2PublicError(
                f"bound sequence frame-count drift for {recording}: "
                f"expected {expected}, got {actual}"
            )
    return found


def _overlaps(left_start: int, left_stop: int, right_start: int, right_stop: int) -> bool:
    return max(left_start, right_start) < min(left_stop, right_stop)


def _eligible_candidates(
    recording_entry: Mapping[str, Any],
    target_ids: set[int],
    recipe: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], Counter[int]]:
    frames = recording_entry.get("frames")
    segments = recording_entry.get("segments")
    recording = recording_entry.get("recording")
    if not isinstance(frames, int) or frames <= 0 or not isinstance(segments, list):
        raise G2PublicError(f"invalid sequence-index recording entry: {recording}")
    target_segments = [
        segment
        for segment in segments
        if isinstance(segment, dict) and segment.get("class_id") in target_ids
    ]
    raw_counts = Counter(segment["class_id"] for segment in target_segments)
    eligible: list[dict[str, Any]] = []
    for segment in target_segments:
        required = {
            "class_id",
            "start",
            "end",
            "duration_frames",
            "label",
            "csv_row",
            "bvh_start",
            "bvh_end",
        }
        if not required <= set(segment):
            raise G2PublicError(f"segment fields missing in {recording}")
        start = segment["start"]
        end = segment["end"]
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end < start
            or end >= frames
        ):
            raise G2PublicError(f"invalid target segment bounds in {recording}")
        clip_start = max(0, start - recipe["pre_context_frames"])
        clip_stop = min(frames, end + 1 + recipe["post_context_frames"])
        if start - clip_start < recipe["pre_context_frames"]:
            continue
        if clip_stop - (end + 1) < recipe["post_context_frames"]:
            continue
        leaks = any(
            other is not segment
            and _overlaps(
                clip_start,
                clip_stop,
                other["start"],
                other["end"] + 1,
            )
            for other in target_segments
        )
        if leaks:
            continue
        eligible.append(
            {
                **segment,
                "recording": recording,
                "recording_frames": frames,
                "clip_start_frame": clip_start,
                "clip_stop_frame": clip_stop,
            }
        )
    return eligible, raw_counts


def _opaque_review_id(seed: int, recording: str, csv_row: int) -> str:
    digest = hashlib.sha256(
        f"G2-Public-v1|{seed}|{recording}|{csv_row}".encode()
    ).hexdigest()
    return digest[:16].upper()


def _sample_rows(
    sequence_index: Any,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    target_ids = {int(value) for value in config["target_classes"]}
    recordings = set(config["recordings"])
    entries = _recording_entries(
        sequence_index,
        recordings,
        config["selection_sequence_frame_counts"],
    )
    eligible_by_stratum: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    raw_recordings_by_stratum: dict[tuple[str, int], set[str]] = defaultdict(set)
    for recording in config["recordings"]:
        subject = recording.split("_", 1)[0]
        eligible, raw_counts = _eligible_candidates(
            entries[recording],
            target_ids,
            config["clip_recipe"],
        )
        for class_id, count in raw_counts.items():
            if count:
                raw_recordings_by_stratum[(subject, class_id)].add(recording)
        for row in eligible:
            eligible_by_stratum[(subject, row["class_id"])].append(row)

    rng = random.Random(config["selection_seed"])
    selected: list[dict[str, Any]] = []
    per_stratum = config["events_per_subject_class"]
    min_support = config["minimum_recording_support_when_multiple_have_candidates"]
    for subject in config["subjects"]:
        for class_id_text, expected_label in config["target_classes"].items():
            class_id = int(class_id_text)
            stratum = (subject, class_id)
            pool = sorted(
                eligible_by_stratum[stratum],
                key=lambda row: (row["recording"], row["csv_row"]),
            )
            raw_support = raw_recordings_by_stratum[stratum]
            if len(pool) < per_stratum:
                raise G2PublicError(
                    f"insufficient leakage-free context candidates for {subject}/"
                    f"class {class_id}: need {per_stratum}, found {len(pool)}"
                )
            reserved: list[dict[str, Any]] = []
            if len(raw_support) >= min_support:
                for recording in sorted(raw_support):
                    recording_pool = [
                        row for row in pool if row["recording"] == recording
                    ]
                    if not recording_pool:
                        raise G2PublicError(
                            f"recording-support rule cannot be met for {subject}/"
                            f"class {class_id}: {recording} has raw candidates but no "
                            "leakage-free fixed-context candidate"
                        )
                    reserved.append(rng.choice(recording_pool))
            if len(reserved) > per_stratum:
                raise G2PublicError(f"recording-support reservation overflow for {stratum}")
            remaining = [row for row in pool if row not in reserved]
            chosen = reserved + rng.sample(remaining, per_stratum - len(reserved))
            for row in chosen:
                if row["label"] != expected_label:
                    raise G2PublicError(
                        f"sequence label mismatch for class {class_id}: {row['label']!r}"
                    )
                selected.append(row)
    if len(selected) != 80:
        raise G2PublicError(f"G2-Public selection must contain 80 rows, got {len(selected)}")
    return selected


def _private_rows(
    selected: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    contract = config["official_source_contract"]
    fps = contract["frames_per_second"]
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for selected_row in selected:
        recording = selected_row["recording"]
        subject = recording.split("_", 1)[0]
        review_id = _opaque_review_id(
            config["selection_seed"], recording, selected_row["csv_row"]
        )
        if review_id in seen_ids:
            raise G2PublicError("opaque review-ID collision")
        seen_ids.add(review_id)
        clip_start = selected_row["clip_start_frame"]
        clip_stop = selected_row["clip_stop_frame"]
        rows.append(
            {
                "review_id": review_id,
                "media_filename": f"clip_{review_id}.mp4",
                "subject": subject,
                "subject_alias": config["subjects"][subject],
                "recording": recording,
                "official_archive_target": (
                    f"{contract['archive_prefix']}/{recording}.mp4"
                ),
                "class_id": selected_row["class_id"],
                "label": selected_row["label"],
                "object_alias": config["private_object_alias_by_class"][
                    str(selected_row["class_id"])
                ],
                "source_csv_row": selected_row["csv_row"],
                "segment_frames": {
                    "start": selected_row["start"],
                    "end_inclusive": selected_row["end"],
                    "duration": selected_row["duration_frames"],
                    "bvh_start": selected_row["bvh_start"],
                    "bvh_end": selected_row["bvh_end"],
                },
                "segment_times_seconds": {
                    "start": selected_row["start"] / fps,
                    "stop": (selected_row["end"] + 1) / fps,
                },
                "clip_source_frames": {
                    "start": clip_start,
                    "stop_exclusive": clip_stop,
                },
                "clip_source_times_seconds": {
                    "start": clip_start / fps,
                    "stop": clip_stop / fps,
                },
                "clip_timing": {
                    "start_seconds": 0.0,
                    "stop_seconds": (clip_stop - clip_start) / fps,
                    "duration_seconds": (clip_stop - clip_start) / fps,
                },
            }
        )
    return rows


def _public_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "review_id": row["review_id"],
        "media_filename": row["media_filename"],
        "subject_alias": row["subject_alias"],
        "clip_timing": row["clip_timing"],
    }


def _assignment(
    rows: Sequence[Mapping[str, Any]],
    *,
    role: str,
) -> dict[str, Any]:
    if role == "primary":
        instruction = (
            "One primary annotator must complete all 80 clips. Record observations "
            "only; do not infer a hidden action label."
        )
    else:
        instruction = (
            "A genuinely independent second annotator must complete all 32 QA clips "
            "without consulting the primary annotations. A second pass by the same "
            "person is not independent."
        )
    return {
        "schema": "har_g2_public_blinded_assignment",
        "schema_version": SCHEMA_VERSION,
        "path_name": "G2-Public",
        "assignment_role": role,
        "instructions": instruction,
        "rows": [_public_row(row) for row in rows],
    }


def _annotation_html(assignment: Mapping[str, Any]) -> str:
    embedded = json.dumps(assignment, sort_keys=True).replace("<", "\\u003c")
    title = (
        "G2-Public primary annotation"
        if assignment["assignment_role"] == "primary"
        else "G2-Public independent QA annotation"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light; font: 16px/1.45 system-ui, sans-serif; }}
body {{ margin: 0 auto; max-width: 1080px; padding: 24px; color: #18202a; }}
h1 {{ margin-bottom: 6px; }}
.notice {{ background: #eef4f8; border-left: 4px solid #38677d; padding: 12px; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 18px 0; }}
button {{ cursor: pointer; padding: 8px 13px; }}
video {{ background: #111; max-height: 66vh; width: 100%; }}
fieldset {{ border: 1px solid #ccd3d8; margin: 16px 0; padding: 14px; }}
label {{ display: block; margin: 9px 0; }}
select, input {{ box-sizing: border-box; max-width: 420px; padding: 6px; width: 100%; }}
.nav {{ display: flex; justify-content: space-between; margin-top: 18px; }}
.muted {{ color: #59636c; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p class="notice" id="instructions"></p>
<p><strong id="counter"></strong> <span class="muted" id="identity"></span></p>
<video id="media" controls preload="metadata"></video>
<form id="form">
<fieldset>
<legend>Clip usability and observed object</legend>
<label>Usability
<select name="usable" required>
<option value="">Choose…</option><option value="usable">Usable</option>
<option value="unusable">Unusable</option>
</select></label>
<label>Observed object
<select name="object_alias" required>
<option value="">Choose…</option><option value="object_a">Object A</option>
<option value="object_b">Object B</option><option value="unclear">Unclear</option>
</select></label>
</fieldset>
<fieldset>
<legend>Observed contact and boundaries</legend>
<label>Contact state
<select name="contact_state" required>
<option value="">Choose…</option><option value="no_contact">No contact</option>
<option value="contact">Contact</option><option value="grasped">Grasped</option>
<option value="released">Released</option><option value="unclear">Unclear</option>
</select></label>
<label>First contact time in clip (seconds; blank if unobserved)
<input name="contact_time_seconds" type="number" min="0" step="0.001"></label>
<label>Grasp boundary in clip (seconds; blank if unobserved)
<input name="grasp_boundary_seconds" type="number" min="0" step="0.001"></label>
<label>Release boundary in clip (seconds; blank if unobserved)
<input name="release_boundary_seconds" type="number" min="0" step="0.001"></label>
</fieldset>
<fieldset>
<legend>Visibility and missingness</legend>
<label>Object visibility
<select name="object_visibility" required>
<option value="">Choose…</option><option value="visible">Visible</option>
<option value="partly_visible">Partly visible</option>
<option value="not_visible">Not visible</option><option value="unclear">Unclear</option>
</select></label>
<label>Contact visibility
<select name="contact_visibility" required>
<option value="">Choose…</option><option value="visible">Visible</option>
<option value="partly_visible">Partly visible</option>
<option value="not_visible">Not visible</option><option value="unclear">Unclear</option>
</select></label>
<label>Boundary visibility
<select name="boundary_visibility" required>
<option value="">Choose…</option><option value="visible">Visible</option>
<option value="partly_visible">Partly visible</option>
<option value="not_visible">Not visible</option><option value="unclear">Unclear</option>
</select></label>
<label>Missingness reason
<select name="missingness_reason" required>
<option value="">Choose…</option><option value="none">None</option>
<option value="blur">Blur</option><option value="hand_occlusion">Hand occlusion</option>
<option value="object_occlusion">Object occlusion</option>
<option value="out_of_frame">Out of frame</option>
<option value="other">Other</option>
</select></label>
</fieldset>
<label>Annotator ID
<input name="annotator_id" autocomplete="off" required></label>
</form>
<div class="toolbar">
<button id="save" type="button">Save locally</button>
<button id="download" type="button">Download JSON</button>
<span id="status" class="muted"></span>
</div>
<div class="nav"><button id="previous" type="button">Previous</button>
<button id="next" type="button">Next</button></div>
<script>
"use strict";
const assignment = {embedded};
const storageKey = "g2_public_" + assignment.assignment_role + "_v1";
const form = document.getElementById("form");
let index = 0;
let answers = {{}};
const numberFields = new Set([
  "contact_time_seconds", "grasp_boundary_seconds", "release_boundary_seconds"
]);
function collect() {{
  const row = assignment.rows[index];
  const values = {{}};
  for (const element of form.elements) {{
    if (!element.name) continue;
    values[element.name] = numberFields.has(element.name)
      ? (element.value === "" ? null : Number(element.value))
      : element.value;
  }}
  answers[row.review_id] = {{
    review_id: row.review_id,
    annotator_id: values.annotator_id,
    usable: values.usable,
    object_alias: values.object_alias,
    contact_observation: {{
      state: values.contact_state,
      first_contact_time_seconds: values.contact_time_seconds,
      grasp_boundary_seconds: values.grasp_boundary_seconds,
      release_boundary_seconds: values.release_boundary_seconds
    }},
    visibility: {{
      object: values.object_visibility,
      contact: values.contact_visibility,
      boundary: values.boundary_visibility,
      missingness_reason: values.missingness_reason
    }}
  }};
}}
function show() {{
  const row = assignment.rows[index];
  document.getElementById("instructions").textContent = assignment.instructions;
  document.getElementById("counter").textContent =
    `Clip ${{index + 1}} of ${{assignment.rows.length}}`;
  document.getElementById("identity").textContent =
    `Review ${{row.review_id}} · Subject ${{row.subject_alias}} · ` +
    `${{row.clip_timing.duration_seconds.toFixed(3)}} seconds`;
  document.getElementById("media").src = "../clips/" + row.media_filename;
  form.reset();
  const saved = answers[row.review_id];
  if (saved) {{
    const flat = {{
      annotator_id: saved.annotator_id, usable: saved.usable,
      object_alias: saved.object_alias,
      contact_state: saved.contact_observation.state,
      contact_time_seconds: saved.contact_observation.first_contact_time_seconds,
      grasp_boundary_seconds: saved.contact_observation.grasp_boundary_seconds,
      release_boundary_seconds: saved.contact_observation.release_boundary_seconds,
      object_visibility: saved.visibility.object,
      contact_visibility: saved.visibility.contact,
      boundary_visibility: saved.visibility.boundary,
      missingness_reason: saved.visibility.missingness_reason
    }};
    for (const [name, value] of Object.entries(flat)) {{
      if (form.elements[name] && value !== null) form.elements[name].value = value;
    }}
  }}
}}
function payload() {{
  collect();
  return {{
    schema: "har_g2_public_observations",
    schema_version: 1,
    assignment_role: assignment.assignment_role,
    training_authorized: false,
    merger_training_justified: false,
    annotations: assignment.rows
      .filter(row => answers[row.review_id])
      .map(row => answers[row.review_id])
  }};
}}
document.getElementById("save").onclick = () => {{
  localStorage.setItem(storageKey, JSON.stringify(payload()));
  document.getElementById("status").textContent = "Saved in this browser.";
}};
document.getElementById("download").onclick = () => {{
  const blob = new Blob([JSON.stringify(payload(), null, 2) + "\\n"],
    {{type: "application/json"}});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = assignment.assignment_role + "_observations.json";
  link.click();
  URL.revokeObjectURL(link.href);
}};
document.getElementById("previous").onclick = () => {{
  collect(); index = Math.max(0, index - 1); show();
}};
document.getElementById("next").onclick = () => {{
  collect(); index = Math.min(assignment.rows.length - 1, index + 1); show();
}};
const restored = localStorage.getItem(storageKey);
if (restored) {{
  try {{
    for (const row of JSON.parse(restored).annotations || []) answers[row.review_id] = row;
  }} catch (_) {{}}
}}
show();
</script>
</body>
</html>
"""


def _selection_claim_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.selection-claim.json")


def _selection_artifacts(root: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for relative in sorted(SELECTION_ARTIFACT_PATHS):
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise G2PublicError(f"staged selection artifact is missing or unsafe: {relative}")
        artifacts.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return artifacts


def _selection_bundle_sha256(artifacts: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_json(list(artifacts)).encode()).hexdigest()


def _acquire_selection_claim(claim_path: Path, claim: Mapping[str, Any]) -> bytes:
    claim_bytes = canonical_json(claim).encode()
    _write_exclusive_file(claim_path, claim_bytes, "G2-Public selection claim")
    _fsync_directory(claim_path.parent)
    return claim_bytes


def _publish_selection_artifact(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except FileExistsError as exc:
        raise G2PublicError(
            f"refusing to overwrite selection artifact: {destination}"
        ) from exc
    _fsync_directory(destination.parent)


def _write_selection_tree(
    output: Path,
    *,
    private_manifest: Mapping[str, Any],
    primary: Mapping[str, Any],
    secondary: Mapping[str, Any],
) -> None:
    output = Path(os.path.abspath(os.fspath(output)))
    claim_path = _selection_claim_path(output)
    if _path_lexists(output) or _path_lexists(claim_path):
        raise G2PublicError(
            f"refusing to overwrite existing G2-Public output or claim: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=output.parent)
    )
    try:
        private_dir = staging / "private"
        public_dir = staging / "public"
        private_dir.mkdir()
        public_dir.mkdir()
        _write_staged_file(
            private_dir / "selection.json",
            canonical_json(private_manifest).encode(),
        )
        _write_staged_file(
            public_dir / "primary_assignment.json",
            canonical_json(primary).encode(),
        )
        _write_staged_file(
            public_dir / "secondary_qa_assignment.json",
            canonical_json(secondary).encode(),
        )
        _write_staged_file(
            public_dir / "primary_annotation.html",
            _annotation_html(primary).encode(),
        )
        _write_staged_file(
            public_dir / "secondary_qa_annotation.html",
            _annotation_html(secondary).encode(),
        )
        receipt_paths = [
            private_dir / "selection.json",
            public_dir / "primary_assignment.json",
            public_dir / "secondary_qa_assignment.json",
            public_dir / "primary_annotation.html",
            public_dir / "secondary_qa_annotation.html",
        ]
        receipt = {
            "schema": "har_g2_public_selection_receipt",
            "schema_version": SCHEMA_VERSION,
            "artifacts": [
                {
                    "path": path.relative_to(staging).as_posix(),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in receipt_paths
            ],
            "training_authorized": False,
            "merger_training_justified": False,
        }
        _write_staged_file(
            private_dir / "selection_receipt.json",
            canonical_json(receipt).encode(),
        )
        _fsync_directory(private_dir)
        _fsync_directory(public_dir)
        _fsync_directory(staging)

        artifacts = _selection_artifacts(staging)
        bundle_sha256 = _selection_bundle_sha256(artifacts)
        claim = {
            "schema": "har_g2_public_selection_claim",
            "schema_version": SCHEMA_VERSION,
            "output_path": str(output),
            "bundle_sha256": bundle_sha256,
            "artifacts": artifacts,
            "bindings": dict(private_manifest["bindings"]),
            "training_authorized": False,
            "merger_training_justified": False,
        }
        claim_bytes = _acquire_selection_claim(claim_path, claim)

        output.mkdir(exist_ok=False)
        _fsync_directory(output.parent)
        (output / "private").mkdir(exist_ok=False)
        (output / "public").mkdir(exist_ok=False)
        _fsync_directory(output)
        for artifact in artifacts:
            relative = artifact["path"]
            _publish_selection_artifact(staging / relative, output / relative)

        complete = {
            "schema": "har_g2_public_selection_bundle_complete",
            "schema_version": SCHEMA_VERSION,
            "claim_sha256": hashlib.sha256(claim_bytes).hexdigest(),
            "bundle_sha256": bundle_sha256,
            "training_authorized": False,
            "merger_training_justified": False,
        }
        complete_path = output / SELECTION_COMPLETE_PATH
        _write_exclusive_file(
            complete_path,
            canonical_json(complete).encode(),
            "G2-Public selection complete marker",
        )
        _fsync_directory(complete_path.parent)
        _fsync_directory(output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def generate_selection(
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    output: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parents[2]
    )
    config = _validate_config(_load_json(config_path), root)
    bindings = _hash_binding(
        sequence_index_path,
        classes_path,
        oof_manifest_path,
        config_path,
        root,
    )
    _validate_registered_sources(config, bindings)
    classes = _load_json(classes_path)
    oof_manifest = _load_json(oof_manifest_path)
    sequence_index = _load_json(sequence_index_path)
    _validate_classes(classes, config)
    _validate_oof_exclusion(oof_manifest, list(config["subjects"]))
    private_manifest, primary, secondary = _build_selection_documents(
        sequence_index, config, bindings
    )
    _validate_selection_documents(private_manifest, primary, secondary)
    _write_selection_tree(
        output,
        private_manifest=private_manifest,
        primary=primary,
        secondary=secondary,
    )
    return private_manifest


def _build_selection_documents(
    sequence_index: Any,
    config: Mapping[str, Any],
    bindings: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    selected = _sample_rows(sequence_index, config)
    private_rows = _private_rows(selected, config)

    primary_rows = list(private_rows)
    random.Random(config["primary_order_seed"]).shuffle(primary_rows)
    qa_rng = random.Random(config["secondary_qa_seed"])
    qa_rows: list[dict[str, Any]] = []
    for subject in config["subjects"]:
        for class_id_text in config["target_classes"]:
            stratum = [
                row
                for row in private_rows
                if row["subject"] == subject
                and row["class_id"] == int(class_id_text)
            ]
            qa_rows.extend(
                qa_rng.sample(
                    stratum, config["secondary_qa_per_subject_class"]
                )
            )
    qa_rng.shuffle(qa_rows)
    private_manifest = {
        "schema": "har_g2_public_private_selection",
        "schema_version": SCHEMA_VERSION,
        "path_name": "G2-Public",
        "bindings": bindings,
        "selection_spec": {
            "selection_seed": config["selection_seed"],
            "primary_order_seed": config["primary_order_seed"],
            "secondary_qa_seed": config["secondary_qa_seed"],
            "events_per_subject_class": config["events_per_subject_class"],
            "secondary_qa_per_subject_class": config[
                "secondary_qa_per_subject_class"
            ],
            "minimum_recording_support_when_multiple_have_candidates": config[
                "minimum_recording_support_when_multiple_have_candidates"
            ],
            "private_object_alias_by_class": config[
                "private_object_alias_by_class"
            ],
            "clip_recipe": config["clip_recipe"],
            "official_source_contract": config["official_source_contract"],
            "selection_sequence_frame_counts": config[
                "selection_sequence_frame_counts"
            ],
            "source_contract_evidence": config["source_contract_evidence"],
            "supersedes": config["supersedes"],
        },
        "oof_exclusion_verified": True,
        "private_ground_truth_use": "balanced_sampling_and_later_evaluation_only",
        "protected_final_accessed": False,
        "rows": private_rows,
        "primary_review_ids": [row["review_id"] for row in primary_rows],
        "secondary_qa_review_ids": [row["review_id"] for row in qa_rows],
        "training_authorized": False,
        "merger_training_justified": False,
    }
    primary = _assignment(primary_rows, role="primary")
    secondary = _assignment(qa_rows, role="secondary_qa")
    return private_manifest, primary, secondary


def _validate_public_assignment(
    assignment: Any,
    *,
    expected_role: str,
    expected_count: int,
) -> None:
    if not isinstance(assignment, dict):
        raise G2PublicError("public assignment must be an object")
    expected_keys = {
        "schema",
        "schema_version",
        "path_name",
        "assignment_role",
        "instructions",
        "rows",
    }
    _require_exact_keys(assignment, expected_keys, f"{expected_role} assignment")
    if (
        assignment["schema"] != "har_g2_public_blinded_assignment"
        or assignment["schema_version"] != SCHEMA_VERSION
        or assignment["path_name"] != "G2-Public"
        or assignment["assignment_role"] != expected_role
    ):
        raise G2PublicError(f"{expected_role} public-assignment identity drift")
    rows = assignment["rows"]
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise G2PublicError(
            f"{expected_role} assignment must have {expected_count} rows"
        )
    ids: set[str] = set()
    filenames: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise G2PublicError("public assignment row must be an object")
        _require_exact_keys(row, PUBLIC_ROW_KEYS, "public assignment row")
        review_id = row["review_id"]
        filename = row["media_filename"]
        if (
            not isinstance(review_id, str)
            or len(review_id) != 16
            or any(character not in "0123456789ABCDEF" for character in review_id)
        ):
            raise G2PublicError("public review ID is not opaque")
        if filename != f"clip_{review_id}.mp4":
            raise G2PublicError("public media filename is not review-ID opaque")
        if row["subject_alias"] not in {"A", "B"}:
            raise G2PublicError("public subject alias must be A or B")
        timing = row["clip_timing"]
        if not isinstance(timing, dict):
            raise G2PublicError("public clip timing must be an object")
        _require_exact_keys(timing, PUBLIC_TIMING_KEYS, "public clip timing")
        if (
            timing["start_seconds"] != 0.0
            or not isinstance(timing["stop_seconds"], (int, float))
            or timing["duration_seconds"] != timing["stop_seconds"]
            or timing["duration_seconds"] <= 0
        ):
            raise G2PublicError("invalid public clip-relative timing")
        if review_id in ids or filename in filenames:
            raise G2PublicError("duplicate public review ID or media filename")
        ids.add(review_id)
        filenames.add(filename)


def _validate_selection_documents(
    private_manifest: Any,
    primary: Any,
    secondary: Any,
) -> None:
    if not isinstance(private_manifest, dict):
        raise G2PublicError("private selection manifest must be an object")
    rows = private_manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != 80:
        raise G2PublicError("private selection must contain exactly 80 rows")
    _validate_public_assignment(primary, expected_role="primary", expected_count=80)
    _validate_public_assignment(
        secondary, expected_role="secondary_qa", expected_count=32
    )
    ids = [row.get("review_id") for row in rows if isinstance(row, dict)]
    if len(ids) != 80 or len(set(ids)) != 80:
        raise G2PublicError("private selection IDs are missing or duplicated")
    primary_ids = [row["review_id"] for row in primary["rows"]]
    secondary_ids = [row["review_id"] for row in secondary["rows"]]
    if set(primary_ids) != set(ids):
        raise G2PublicError("primary assignment does not cover all private rows")
    if not set(secondary_ids) <= set(ids):
        raise G2PublicError("secondary QA assignment contains an unknown row")
    if private_manifest.get("primary_review_ids") != primary_ids:
        raise G2PublicError("private primary order does not match public assignment")
    if private_manifest.get("secondary_qa_review_ids") != secondary_ids:
        raise G2PublicError("private QA order does not match public assignment")
    private_by_id = {row["review_id"]: row for row in rows}
    for assignment_name, assignment_rows in (
        ("primary", primary["rows"]),
        ("secondary QA", secondary["rows"]),
    ):
        for public_row in assignment_rows:
            expected_public = _public_row(private_by_id[public_row["review_id"]])
            if public_row != expected_public:
                raise G2PublicError(
                    f"{assignment_name} public/private mapping drift: "
                    f"{public_row['review_id']}"
                )
    if primary_ids[:32] == secondary_ids:
        raise G2PublicError("secondary QA order was not independently shuffled")
    counts = Counter((row["subject"], row["class_id"]) for row in rows)
    expected = {
        (subject, class_id): 10
        for subject in ("P15", "P16")
        for class_id in (2, 3, 8, 9)
    }
    if counts != expected:
        raise G2PublicError(f"private selection balance drifted: {dict(counts)}")
    alias_mapping = private_manifest.get("selection_spec", {}).get(
        "private_object_alias_by_class"
    )
    if alias_mapping != {
        "2": "object_a",
        "3": "object_a",
        "8": "object_b",
        "9": "object_b",
    }:
        raise G2PublicError("private object-alias registration drifted")
    for row in rows:
        if row.get("object_alias") != alias_mapping[str(row["class_id"])]:
            raise G2PublicError(
                f"private object-alias mapping drift: {row.get('review_id')}"
            )
    qa_by_id = {row["review_id"]: row for row in rows}
    qa_counts = Counter(
        (qa_by_id[review_id]["subject"], qa_by_id[review_id]["class_id"])
        for review_id in secondary_ids
    )
    if qa_counts != {key: 4 for key in expected}:
        raise G2PublicError(f"secondary QA stratification drifted: {dict(qa_counts)}")
    for key in expected:
        recordings = {
            row["recording"]
            for row in rows
            if (row["subject"], row["class_id"]) == key
        }
        if len(recordings) < 2:
            raise G2PublicError(f"minimum recording support failed for {key}")
    if private_manifest.get("training_authorized") is not False:
        raise G2PublicError("G2-Public selection must never authorize training")
    if private_manifest.get("merger_training_justified") is not False:
        raise G2PublicError("G2-Public selection must not justify merger training")


def _validate_receipt_artifacts(
    bundle: Path,
    receipt: Any,
    *,
    expected_schema: str,
    expected_paths: set[str],
) -> None:
    if not isinstance(receipt, dict):
        raise G2PublicError("receipt must be an object")
    expected_keys = {
        "schema",
        "schema_version",
        "artifacts",
        "training_authorized",
        "merger_training_justified",
    }
    _require_exact_keys(receipt, expected_keys, f"{expected_schema} receipt")
    if (
        receipt.get("schema") != expected_schema
        or receipt.get("schema_version") != SCHEMA_VERSION
    ):
        raise G2PublicError(f"{expected_schema} receipt identity drifted")
    if (
        receipt.get("training_authorized") is not False
        or receipt.get("merger_training_justified") is not False
    ):
        raise G2PublicError("receipt authorization boundary drifted")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise G2PublicError("receipt artifacts are missing")
    artifact_paths = [
        artifact.get("path") if isinstance(artifact, dict) else None
        for artifact in artifacts
    ]
    if any(not isinstance(path, str) for path in artifact_paths):
        raise G2PublicError(f"{expected_schema} receipt contains an invalid path")
    if (
        len(artifact_paths) != len(expected_paths)
        or set(artifact_paths) != expected_paths
    ):
        raise G2PublicError(
            f"{expected_schema} receipt artifact set drift; "
            f"expected={sorted(expected_paths)}, got={sorted(str(path) for path in artifact_paths)}"
        )
    seen: set[Path] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise G2PublicError("receipt artifact entry must be an object")
        _require_exact_keys(
            artifact, {"path", "sha256", "bytes"}, "receipt artifact"
        )
        relative = artifact.get("path")
        if not isinstance(relative, str):
            raise G2PublicError("receipt artifact path is invalid")
        path = (bundle / relative).resolve()
        try:
            path.relative_to(bundle.resolve())
        except ValueError as exc:
            raise G2PublicError("receipt path escapes bundle") from exc
        if path in seen or not path.is_file() or path.is_symlink():
            raise G2PublicError(f"receipt artifact missing, duplicate, or unsafe: {relative}")
        seen.add(path)
        actual = sha256_file(path)
        if actual != artifact.get("sha256") or path.stat().st_size != artifact.get("bytes"):
            raise G2PublicError(f"selection receipt replay failed for {relative}")


def _validate_public_leakage(
    bundle: Path,
    private_manifest: Mapping[str, Any],
) -> None:
    public_dir = bundle / "public"
    actual_files = {path.name for path in public_dir.iterdir() if path.is_file()}
    if actual_files != EXPECTED_PUBLIC_FILES:
        raise G2PublicError(
            f"public file set drift; expected {sorted(EXPECTED_PUBLIC_FILES)}, "
            f"got {sorted(actual_files)}"
        )
    for path in public_dir.iterdir():
        if path.is_symlink() or not path.is_file():
            raise G2PublicError(f"unsafe public bundle entry: {path.name}")
        assert_no_public_leakage_bytes(path.name, path.read_bytes())


def _validate_selection_publication(
    bundle: Path,
    *,
    verify_artifacts: bool = True,
) -> None:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    if bundle.is_symlink() or not bundle.is_dir():
        raise G2PublicError(f"selection bundle is missing or unsafe: {bundle}")
    complete_path = bundle / SELECTION_COMPLETE_PATH
    if not complete_path.is_file() or complete_path.is_symlink():
        raise G2PublicError("selection bundle is incomplete: complete marker is missing")
    claim_path = _selection_claim_path(bundle)
    if not claim_path.is_file() or claim_path.is_symlink():
        raise G2PublicError("selection bundle claim is missing or unsafe")
    try:
        claim_bytes = claim_path.read_bytes()
        claim = json.loads(claim_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise G2PublicError(f"selection bundle claim is invalid: {exc}") from exc
    complete = _load_json(complete_path)
    if not isinstance(claim, dict) or not isinstance(complete, dict):
        raise G2PublicError("selection claim and complete marker must be objects")
    _require_exact_keys(
        claim,
        {
            "schema",
            "schema_version",
            "output_path",
            "bundle_sha256",
            "artifacts",
            "bindings",
            "training_authorized",
            "merger_training_justified",
        },
        "selection claim",
    )
    _require_exact_keys(
        complete,
        {
            "schema",
            "schema_version",
            "claim_sha256",
            "bundle_sha256",
            "training_authorized",
            "merger_training_justified",
        },
        "selection complete marker",
    )
    if (
        claim["schema"] != "har_g2_public_selection_claim"
        or claim["schema_version"] != SCHEMA_VERSION
        or claim["output_path"] != str(bundle)
        or claim["training_authorized"] is not False
        or claim["merger_training_justified"] is not False
        or complete["schema"] != "har_g2_public_selection_bundle_complete"
        or complete["schema_version"] != SCHEMA_VERSION
        or complete["claim_sha256"] != hashlib.sha256(claim_bytes).hexdigest()
        or complete["bundle_sha256"] != claim["bundle_sha256"]
        or complete["training_authorized"] is not False
        or complete["merger_training_justified"] is not False
    ):
        raise G2PublicError("selection claim or complete-marker replay failed")
    artifacts = claim["artifacts"]
    if (
        not isinstance(artifacts, list)
        or {
            artifact.get("path") if isinstance(artifact, dict) else None
            for artifact in artifacts
        }
        != SELECTION_ARTIFACT_PATHS
    ):
        raise G2PublicError("selection claim artifact set drifted")
    private_manifest = _load_json(bundle / "private" / "selection.json")
    if (
        not isinstance(private_manifest, dict)
        or not isinstance(claim["bindings"], dict)
        or claim["bindings"] != private_manifest.get("bindings")
    ):
        raise G2PublicError("selection claim source/config binding replay failed")
    if verify_artifacts:
        expected_artifacts = _selection_artifacts(bundle)
        if artifacts != expected_artifacts:
            raise G2PublicError("selection claim artifact replay failed")
        if claim["bundle_sha256"] != _selection_bundle_sha256(expected_artifacts):
            raise G2PublicError("selection bundle digest replay failed")


def validate_selection_bundle(
    bundle: Path,
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    _validate_selection_publication(bundle, verify_artifacts=False)
    private_manifest = _load_json(bundle / "private" / "selection.json")
    primary = _load_json(bundle / "public" / "primary_assignment.json")
    secondary = _load_json(bundle / "public" / "secondary_qa_assignment.json")
    receipt = _load_json(bundle / "private" / "selection_receipt.json")
    root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parents[2]
    )
    bindings = _hash_binding(
        sequence_index_path,
        classes_path,
        oof_manifest_path,
        config_path,
        root,
    )
    config = _validate_config(_load_json(config_path), root)
    _validate_registered_sources(config, bindings)
    _validate_classes(_load_json(classes_path), config)
    _validate_oof_exclusion(_load_json(oof_manifest_path), list(config["subjects"]))
    expected_private, expected_primary, expected_secondary = _build_selection_documents(
        _load_json(sequence_index_path), config, bindings
    )
    if private_manifest != expected_private:
        raise G2PublicError("private selection failed deterministic source replay")
    if primary != expected_primary:
        raise G2PublicError("primary assignment failed deterministic source replay")
    if secondary != expected_secondary:
        raise G2PublicError("secondary QA assignment failed deterministic source replay")
    if (
        (bundle / "public" / "primary_annotation.html").read_text()
        != _annotation_html(expected_primary)
        or (bundle / "public" / "secondary_qa_annotation.html").read_text()
        != _annotation_html(expected_secondary)
    ):
        raise G2PublicError("static annotation page failed deterministic replay")
    _validate_selection_documents(private_manifest, primary, secondary)
    _validate_receipt_artifacts(
        bundle,
        receipt,
        expected_schema="har_g2_public_selection_receipt",
        expected_paths={
            "private/selection.json",
            "public/primary_assignment.json",
            "public/secondary_qa_assignment.json",
            "public/primary_annotation.html",
            "public/secondary_qa_annotation.html",
        },
    )
    _validate_public_leakage(bundle, private_manifest)
    _validate_selection_publication(bundle)
    return private_manifest


def _validate_ffmpeg_executable(candidate: Path) -> str:
    candidate = candidate.resolve()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise G2PublicError(f"ffmpeg is not an executable file: {candidate}")
    try:
        completed = subprocess.run(
            [str(candidate), "-version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise G2PublicError(f"ffmpeg runtime check failed: {candidate}") from exc
    if not completed.stdout.lower().startswith("ffmpeg version "):
        raise G2PublicError(f"executable does not identify as ffmpeg: {candidate}")
    return str(candidate)


def discover_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        return _validate_ffmpeg_executable(Path(explicit))
    on_path = shutil.which("ffmpeg")
    if on_path:
        return _validate_ffmpeg_executable(Path(on_path))
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        candidate = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError) as exc:
        raise G2PublicError(
            "ffmpeg unavailable: pass --ffmpeg, add ffmpeg to PATH, or install "
            "imageio_ffmpeg in the workspace-local runtime"
        ) from exc
    return _validate_ffmpeg_executable(candidate)


def _discover_fetch_runtime(explicit_seven_zip: str | None = None) -> dict[str, str | None]:
    if not shutil.which("curl"):
        raise G2PublicError(
            "curl is unavailable; sparse official Zenodo range fetching cannot run"
        )
    missing = [
        name
        for name in ("py7zr", "multivolumefile")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise G2PublicError(
            "sparse InHARD fetching requires workspace-local Python modules: "
            + ", ".join(missing)
        )
    if explicit_seven_zip:
        candidate = Path(explicit_seven_zip)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise G2PublicError(
                f"--seven-zip is not an executable file: {candidate}"
            )
        seven_zip: str | None = str(candidate.resolve())
    else:
        discovered = shutil.which("7zz")
        seven_zip = str(Path(discovered).resolve()) if discovered else None
    return {
        "curl": str(Path(shutil.which("curl") or "").resolve()),
        "seven_zip": seven_zip,
        "extraction": "7zz" if seven_zip else "py7zr_multivolumefile",
    }


def check_runtime(
    *,
    ffmpeg: str | None = None,
    seven_zip: str | None = None,
) -> dict[str, Any]:
    return {
        "ffmpeg": discover_ffmpeg(ffmpeg),
        **_discover_fetch_runtime(seven_zip),
    }


def _load_fetch_helper(repository_root: Path, expected_sha256: str):
    helper_path = _fetch_helper_path(repository_root)
    actual_sha256 = sha256_file(helper_path)
    if actual_sha256 != expected_sha256:
        raise G2PublicError(
            "reviewed sparse fetch-helper hash drift: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    spec = importlib.util.spec_from_file_location("_g2_public_fetch_inhard_rgb", helper_path)
    if spec is None or spec.loader is None:
        raise G2PublicError(f"cannot load sparse fetch helper: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        raise G2PublicError(
            "sparse fetch helper could not import py7zr/multivolumefile from "
            "the workspace-local runtime"
        ) from exc
    if getattr(module, "RECORD", None) != (
        "https://zenodo.org/records/4003541/files"
    ):
        raise G2PublicError("sparse fetch helper Zenodo record drifted")
    archive_dir = repository_root / "data" / "_archives"
    module.ARCHIVE_DIR = archive_dir
    module.ARCHIVE_MARKER = archive_dir / "sparse_archive_owner.json"
    module.RANGE_DIR = archive_dir / "_ranges"
    return module


def _extract_python(
    helper: Any,
    target: str,
    staging: Path,
) -> Path:
    import multivolumefile  # type: ignore[import-not-found]
    from py7zr.py7zr import SevenZipFile  # type: ignore[import-not-found]

    with multivolumefile.open(
        str(helper.ARCHIVE_DIR / helper.STEM), mode="rb"
    ) as multi_volume:
        with SevenZipFile(multi_volume, "r") as archive:
            archive.extract(path=staging, targets=[target])
    extracted = staging / target
    if not extracted.is_file():
        raise G2PublicError(f"py7zr did not extract the requested member: {target}")
    return extracted


def _extract_7zz(
    helper: Any,
    target: str,
    staging: Path,
    seven_zip: str,
    runner: Callable[..., subprocess.CompletedProcess[Any]],
) -> Path:
    runner(
        [
            seven_zip,
            "e",
            str(helper.ARCHIVE_DIR / helper.vol_name(1)),
            f"-o{staging}",
            "-aos",
            target,
        ],
        check=True,
    )
    extracted = staging / Path(target).name
    if not extracted.is_file():
        raise G2PublicError(f"7zz did not extract the requested member: {target}")
    return extracted


MEDIA_PROBE_KEYS = {
    "method",
    "video_stream_count",
    "width",
    "height",
    "pixel_format",
    "frames_per_second",
    "decoded_frame_count",
    "time_base",
    "frame_duration_ticks",
    "ordered_frame_sha256",
    "frame_sha256s",
}
RECEIPT_MEDIA_PROBE_KEYS = MEDIA_PROBE_KEYS - {"frame_sha256s"}
ORDERED_FRAME_DIGEST_DOMAIN = b"har-g2-public-ordered-decoded-frames-v1\0"
SOURCE_IDENTITY_KEYS = {"sha256", "bytes"}


def _ordered_frame_sha256(frame_sha256s: Sequence[str]) -> str:
    """Bind decoded frame hashes and their order with an unambiguous SHA-256."""

    digest = hashlib.sha256()
    digest.update(ORDERED_FRAME_DIGEST_DOMAIN)
    digest.update(len(frame_sha256s).to_bytes(8, "big"))
    for index, frame_sha256 in enumerate(frame_sha256s):
        if not isinstance(frame_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", frame_sha256
        ):
            raise G2PublicError(f"invalid decoded frame SHA-256 at index {index}")
        digest.update(index.to_bytes(8, "big"))
        digest.update(bytes.fromhex(frame_sha256))
    return digest.hexdigest()


def _probe_receipt_binding(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Drop per-frame hashes while retaining their ordered sequence commitment."""

    return {key: probe[key] for key in sorted(RECEIPT_MEDIA_PROBE_KEYS)}


def _source_file_identity(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise G2PublicError(f"official source is missing or unsafe: {path}")
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _validate_source_identity(
    path: Path,
    recording: str,
    contract: Mapping[str, Any],
    source_identity: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    identity = source_identity(Path(path))
    if not isinstance(identity, dict):
        raise G2PublicError(f"source identity must be an object: {recording}")
    _require_exact_keys(identity, SOURCE_IDENTITY_KEYS, "source identity")
    expected = {
        "sha256": contract["expected_source_sha256"][recording],
        "bytes": contract["expected_source_bytes"][recording],
    }
    if identity != expected:
        raise G2PublicError(
            f"official source identity mismatch for {recording}: "
            f"expected {expected}, got {identity}"
        )
    return dict(identity)


def _pixel_format_from_ffmpeg(stderr: str) -> str | None:
    formats = {
        match.group(1)
        for line in stderr.splitlines()
        if "Stream #" in line and "Video:" in line
        for match in [
            re.search(
                r"Video:.*,\s*([a-zA-Z0-9_]+)"
                r"(?:\([^)]*\))?,\s*\d+x\d+",
                line,
            )
        ]
        if match is not None
    }
    return next(iter(formats)) if len(formats) == 1 else None


def _probe_media_ffmpeg(path: Path, ffmpeg: str) -> dict[str, Any]:
    """Decode every frame and retain ordered SHA-256s from the framemd5 variant."""

    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise G2PublicError(f"media probe input is missing, empty, or unsafe: {path}")
    command = [
        ffmpeg,
        "-v",
        "verbose",
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:v",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "framemd5",
        "-hash",
        "sha256",
        "-format_version",
        "1",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or "").strip()[-500:]
        raise G2PublicError(
            f"ffmpeg frame-decode probe failed for {path.name}"
            + (f": {detail}" if detail else "")
        ) from exc
    media_types: dict[int, str] = {}
    dimensions: dict[int, tuple[int, int]] = {}
    time_bases: dict[int, Fraction] = {}
    frame_counts: Counter[int] = Counter()
    durations: dict[int, set[int]] = defaultdict(set)
    frame_sha256s_by_stream: dict[int, list[str]] = defaultdict(list)
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        match = re.fullmatch(r"#media_type\s+(\d+):\s+(\S+)", line)
        if match:
            media_types[int(match.group(1))] = match.group(2)
            continue
        match = re.fullmatch(r"#dimensions\s+(\d+):\s+(\d+)x(\d+)", line)
        if match:
            dimensions[int(match.group(1))] = (
                int(match.group(2)),
                int(match.group(3)),
            )
            continue
        match = re.fullmatch(r"#tb\s+(\d+):\s+(\d+)/(\d+)", line)
        if match:
            time_bases[int(match.group(1))] = Fraction(
                int(match.group(2)), int(match.group(3))
            )
            continue
        if not line or line.startswith("#"):
            continue
        columns = [column.strip() for column in line.split(",", 5)]
        if len(columns) != 6:
            raise G2PublicError(
                f"unrecognized ffmpeg framehash row for {path.name}: {line[:120]}"
            )
        try:
            stream_index = int(columns[0])
            duration = int(columns[3])
        except ValueError as exc:
            raise G2PublicError(
                f"invalid ffmpeg framehash row for {path.name}: {line[:120]}"
            ) from exc
        frame_sha256 = columns[5]
        if not re.fullmatch(r"[0-9a-f]{64}", frame_sha256):
            raise G2PublicError(
                f"invalid ffmpeg decoded-frame SHA-256 for {path.name}"
            )
        frame_counts[stream_index] += 1
        durations[stream_index].add(duration)
        frame_sha256s_by_stream[stream_index].append(frame_sha256)
    video_streams = sorted(
        index for index, media_type in media_types.items() if media_type == "video"
    )
    if len(video_streams) != 1:
        return {
            "method": "ffmpeg_framemd5_sha256_v2",
            "video_stream_count": len(video_streams),
            "width": None,
            "height": None,
            "pixel_format": None,
            "frames_per_second": None,
            "decoded_frame_count": sum(frame_counts.values()),
            "time_base": None,
            "frame_duration_ticks": None,
            "ordered_frame_sha256": None,
            "frame_sha256s": [],
        }
    stream = video_streams[0]
    if (
        stream not in dimensions
        or stream not in time_bases
        or len(durations[stream]) != 1
        or frame_counts[stream] <= 0
    ):
        raise G2PublicError(f"incomplete ffmpeg framehash metadata for {path.name}")
    frame_duration = next(iter(durations[stream]))
    if frame_duration <= 0:
        raise G2PublicError(f"invalid frame duration for {path.name}")
    time_base = time_bases[stream]
    fps = float(Fraction(1, 1) / (time_base * frame_duration))
    width, height = dimensions[stream]
    frame_sha256s = frame_sha256s_by_stream[stream]
    return {
        "method": "ffmpeg_framemd5_sha256_v2",
        "video_stream_count": 1,
        "width": width,
        "height": height,
        "pixel_format": _pixel_format_from_ffmpeg(completed.stderr),
        "frames_per_second": fps,
        "decoded_frame_count": frame_counts[stream],
        "time_base": f"{time_base.numerator}/{time_base.denominator}",
        "frame_duration_ticks": frame_duration,
        "ordered_frame_sha256": _ordered_frame_sha256(frame_sha256s),
        "frame_sha256s": frame_sha256s,
    }


def _validate_media_probe(
    probe: Any,
    contract: Mapping[str, Any],
    expected_frames: int,
    label: str,
) -> dict[str, Any]:
    if not isinstance(probe, dict):
        raise G2PublicError(f"{label} media probe must be an object")
    _require_exact_keys(probe, MEDIA_PROBE_KEYS, f"{label} media probe")
    fps = probe["frames_per_second"]
    frame_sha256s = probe["frame_sha256s"]
    if (
        probe["method"]
        not in {"ffmpeg_framemd5_sha256_v2", "synthetic_test_probe_v2"}
        or probe["video_stream_count"] != contract["video_stream_count"]
        or probe["width"] != contract["width"]
        or probe["height"] != contract["height"]
        or probe["pixel_format"] != contract["pixel_format"]
        or not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or abs(fps - contract["frames_per_second"])
        > contract["frames_per_second_tolerance"]
        or probe["decoded_frame_count"] != expected_frames
        or not isinstance(probe["time_base"], str)
        or not isinstance(probe["frame_duration_ticks"], int)
        or isinstance(probe["frame_duration_ticks"], bool)
        or probe["frame_duration_ticks"] <= 0
        or not isinstance(frame_sha256s, list)
        or len(frame_sha256s) != expected_frames
        or probe["ordered_frame_sha256"]
        != _ordered_frame_sha256(frame_sha256s)
    ):
        compact_probe = _probe_receipt_binding(probe)
        raise G2PublicError(
            f"{label} violates the registered media contract: {compact_probe}"
        )
    return dict(probe)


def _source_receipt_path(bundle: Path, recording: str) -> Path:
    return bundle / "private" / "receipts" / "sources" / f"{recording}.json"


def _clip_receipt_path(bundle: Path, review_id: str) -> Path:
    return bundle / "private" / "receipts" / "clips" / f"{review_id}.json"


def _validate_source_receipt(
    receipt_path: Path,
    source_path: Path,
    recording: str,
    target: str,
    contract: Mapping[str, Any],
    fetch_helper_sha256: str,
    ffmpeg: str,
    probe_media: Callable[[Path, str], dict[str, Any]],
    source_identity: Callable[[Path], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt = _load_json(receipt_path)
    if not isinstance(receipt, dict):
        raise G2PublicError(f"source receipt must be an object: {recording}")
    _require_exact_keys(
        receipt,
        {
            "schema",
            "schema_version",
            "recording",
            "official_archive_target",
            "zenodo_record",
            "source_path",
            "expected_source_sha256",
            "expected_source_bytes",
            "source_sha256",
            "source_bytes",
            "extraction_method",
            "fetch_helper_sha256",
            "registered_contract",
            "probe",
            "training_authorized",
            "merger_training_justified",
        },
        "source receipt",
    )
    current_identity = _validate_source_identity(
        source_path, recording, contract, source_identity
    )
    expected_frames = contract["expected_decoded_frames"][recording]
    current_probe = _validate_media_probe(
        probe_media(source_path, ffmpeg),
        contract,
        expected_frames,
        f"source {recording}",
    )
    if (
        receipt.get("schema") != "har_g2_public_source_receipt"
        or receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("recording") != recording
        or receipt.get("official_archive_target") != target
        or receipt.get("zenodo_record") != contract["zenodo_record"]
        or receipt.get("source_path") != str(source_path.resolve())
        or receipt.get("expected_source_sha256")
        != contract["expected_source_sha256"][recording]
        or receipt.get("expected_source_bytes")
        != contract["expected_source_bytes"][recording]
        or receipt.get("source_sha256") != current_identity["sha256"]
        or receipt.get("source_bytes") != current_identity["bytes"]
        or receipt.get("extraction_method")
        not in {"7zz", "py7zr_multivolumefile"}
        or receipt.get("fetch_helper_sha256") != fetch_helper_sha256
        or receipt.get("registered_contract") != contract
        or receipt.get("probe") != _probe_receipt_binding(current_probe)
        or receipt.get("training_authorized") is not False
        or receipt.get("merger_training_justified") is not False
    ):
        raise G2PublicError(f"source receipt replay failed for {recording}")
    return receipt, current_probe, current_identity


def _fetch_official_sources_impl(
    bundle: Path,
    source_dir: Path,
    repository_root: Path,
    ffmpeg: str,
    *,
    seven_zip: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    probe_media: Callable[[Path, str], dict[str, Any]],
    source_identity: Callable[[Path], dict[str, Any]] = _source_file_identity,
) -> list[dict[str, Any]]:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    _validate_selection_publication(bundle)
    private_manifest = _load_json(bundle / "private" / "selection.json")
    _validate_manifest_source_contract(private_manifest, repository_root.resolve())
    contract = private_manifest["selection_spec"]["official_source_contract"]
    fetch_helper_sha256 = private_manifest["bindings"]["fetch_inhard_rgb.py"]
    config_recordings = list(RECORDINGS)
    targets = {
        row["recording"]: row["official_archive_target"]
        for row in private_manifest["rows"]
    }
    if set(targets) != set(config_recordings):
        raise G2PublicError("private selection source allowlist drifted")
    runtime = _discover_fetch_runtime(seven_zip)
    helper = _load_fetch_helper(repository_root.resolve(), fetch_helper_sha256)
    source_dir.mkdir(parents=True, exist_ok=True)
    receipts: list[dict[str, Any]] = []
    for recording in config_recordings:
        target = targets[recording]
        expected_target = f"Online/RGB/{recording}.mp4"
        if target != expected_target:
            raise G2PublicError(f"official archive target drifted: {target}")
        source_path = source_dir / f"{recording}.mp4"
        receipt_path = _source_receipt_path(bundle, recording)
        if source_path.exists() or receipt_path.exists():
            if not source_path.is_file() or not receipt_path.is_file():
                raise G2PublicError(
                    f"incomplete immutable source/receipt pair for {recording}"
                )
            receipt, _, _ = _validate_source_receipt(
                receipt_path,
                source_path,
                recording,
                target,
                contract,
                fetch_helper_sha256,
                ffmpeg,
                probe_media,
                source_identity,
            )
            receipts.append(receipt)
            continue
        helper.ensure_skeleton()
        pack_start, pack_length = helper.locate_target(target)
        helper.fetch_pack_range(pack_start, pack_length)
        with tempfile.TemporaryDirectory(
            prefix=f".{recording}.extract.", dir=source_dir
        ) as temporary:
            staging = Path(temporary)
            if runtime["seven_zip"]:
                extracted = _extract_7zz(
                    helper,
                    target,
                    staging,
                    str(runtime["seven_zip"]),
                    runner,
                )
            else:
                extracted = _extract_python(helper, target, staging)
            _validate_source_identity(
                extracted, recording, contract, source_identity
            )
            source_probe = _validate_media_probe(
                probe_media(extracted, ffmpeg),
                contract,
                contract["expected_decoded_frames"][recording],
                f"source {recording}",
            )
            if source_path.exists():
                raise G2PublicError(f"refusing to overwrite source video: {source_path}")
            _publish_file_once(extracted, source_path, "source video")
        current_identity = _validate_source_identity(
            source_path, recording, contract, source_identity
        )
        receipt = {
            "schema": "har_g2_public_source_receipt",
            "schema_version": SCHEMA_VERSION,
            "recording": recording,
            "official_archive_target": target,
            "zenodo_record": contract["zenodo_record"],
            "source_path": str(source_path.resolve()),
            "expected_source_sha256": contract["expected_source_sha256"][recording],
            "expected_source_bytes": contract["expected_source_bytes"][recording],
            "source_sha256": current_identity["sha256"],
            "source_bytes": current_identity["bytes"],
            "extraction_method": runtime["extraction"],
            "fetch_helper_sha256": fetch_helper_sha256,
            "registered_contract": contract,
            "probe": _probe_receipt_binding(source_probe),
            "training_authorized": False,
            "merger_training_justified": False,
        }
        try:
            write_once_json(receipt_path, receipt)
        except G2PublicError as exc:
            raise G2PublicError(str(exc)) from exc
        receipts.append(receipt)
    return receipts


def fetch_official_sources(
    bundle: Path,
    source_dir: Path,
    repository_root: Path,
    ffmpeg: str,
    *,
    seven_zip: str | None = None,
) -> list[dict[str, Any]]:
    """Production sparse fetch path; private probe/runner hooks are not accepted."""

    return _fetch_official_sources_impl(
        bundle,
        source_dir,
        repository_root,
        ffmpeg,
        seven_zip=seven_zip,
        probe_media=_probe_media_ffmpeg,
    )


def _render_one(
    ffmpeg: str,
    source: Path,
    destination: Path,
    start_frame: int,
    stop_frame: int,
    recipe: Mapping[str, Any],
    contract: Mapping[str, Any],
    expected_ordered_frame_sha256: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    probe_media: Callable[[Path, str], dict[str, Any]],
) -> dict[str, Any]:
    if destination.exists():
        raise G2PublicError(f"refusing to overwrite rendered clip: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.rendering.mp4"
    )
    if temporary.exists():
        raise G2PublicError(f"stale render temporary exists: {temporary}")
    video_filter = (
        f"trim=start_frame={start_frame}:end_frame={stop_frame},"
        "setpts=PTS-STARTPTS,fps=30000/1001"
    )
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        video_filter,
        "-an",
        "-map_metadata",
        "-1",
        "-map_metadata:s:v",
        "-1",
        "-map_chapters",
        "-1",
        "-c:v",
        recipe["video_codec"],
        "-crf",
        "0",
        "-preset",
        recipe["encoder_preset"],
        "-threads",
        str(recipe["encoder_threads"]),
        "-pix_fmt",
        recipe["pixel_format"],
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
        "-n",
        str(temporary),
    ]
    try:
        runner(command, check=True)
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise G2PublicError(f"ffmpeg produced no clip bytes: {destination.name}")
        output_probe = _validate_media_probe(
            probe_media(temporary, ffmpeg),
            contract,
            stop_frame - start_frame,
            f"rendered clip {destination.name}",
        )
        if (
            output_probe["ordered_frame_sha256"]
            != expected_ordered_frame_sha256
        ):
            raise G2PublicError(
                f"rendered clip content mismatch: {destination.name}"
            )
        _publish_file_once(temporary, destination, "rendered clip")
        return output_probe
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_clip_receipt(
    bundle: Path,
    row: Mapping[str, Any],
    clip_path: Path,
    contract: Mapping[str, Any],
    recipe: Mapping[str, Any],
    source_probe: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    ffmpeg: str,
    probe_media: Callable[[Path, str], dict[str, Any]],
) -> dict[str, Any]:
    receipt = _load_json(_clip_receipt_path(bundle, row["review_id"]))
    expected_frames = row["clip_source_frames"]
    expected_decoded_frames = (
        expected_frames["stop_exclusive"] - expected_frames["start"]
    )
    if not isinstance(receipt, dict):
        raise G2PublicError(f"clip receipt must be an object: {row['review_id']}")
    _require_exact_keys(
        receipt,
        {
            "schema",
            "schema_version",
            "review_id",
            "media_filename",
            "recording",
            "source_sha256",
            "clip_sha256",
            "clip_bytes",
            "clip_source_frames",
            "clip_source_times_seconds",
            "clip_recipe",
            "registered_contract",
            "probe",
            "expected_source_interval_sha256",
            "actual_output_ordered_frame_sha256",
            "renderer_sha256",
            "training_authorized",
            "merger_training_justified",
        },
        "clip receipt",
    )
    current_probe = _validate_media_probe(
        probe_media(clip_path, ffmpeg),
        contract,
        expected_decoded_frames,
        f"rendered clip {row['review_id']}",
    )
    expected_interval_sha256 = _ordered_frame_sha256(
        source_probe["frame_sha256s"][
            expected_frames["start"] : expected_frames["stop_exclusive"]
        ]
    )
    expected_renderer_sha256 = _renderer_sha256(ffmpeg)
    if (
        receipt.get("schema") != "har_g2_public_clip_receipt"
        or receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("review_id") != row["review_id"]
        or receipt.get("media_filename") != row["media_filename"]
        or receipt.get("recording") != row["recording"]
        or receipt.get("source_sha256") != source_identity["sha256"]
        or receipt.get("clip_sha256") != sha256_file(clip_path)
        or receipt.get("clip_bytes") != clip_path.stat().st_size
        or receipt.get("clip_source_frames") != expected_frames
        or receipt.get("clip_source_times_seconds")
        != row["clip_source_times_seconds"]
        or receipt.get("clip_recipe") != recipe
        or receipt.get("registered_contract") != contract
        or receipt.get("probe") != _probe_receipt_binding(current_probe)
        or receipt.get("expected_source_interval_sha256")
        != expected_interval_sha256
        or receipt.get("actual_output_ordered_frame_sha256")
        != current_probe["ordered_frame_sha256"]
        or current_probe["ordered_frame_sha256"] != expected_interval_sha256
        or receipt.get("renderer_sha256") != expected_renderer_sha256
        or not re.fullmatch(r"[0-9a-f]{64}", receipt["renderer_sha256"])
        or receipt.get("training_authorized") is not False
        or receipt.get("merger_training_justified") is not False
    ):
        raise G2PublicError(f"clip receipt replay failed: {row['review_id']}")
    return receipt


def _renderer_sha256(ffmpeg: str) -> str:
    candidate = Path(ffmpeg)
    if candidate.is_file():
        return sha256_file(candidate)
    return hashlib.sha256(
        f"private-synthetic-renderer|{ffmpeg}".encode()
    ).hexdigest()


def _render_selected_clips_impl(
    bundle: Path,
    source_dir: Path,
    ffmpeg: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    probe_media: Callable[[Path, str], dict[str, Any]],
    source_identity: Callable[[Path], dict[str, Any]] = _source_file_identity,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    _validate_selection_publication(bundle)
    private_manifest = _load_json(bundle / "private" / "selection.json")
    root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parents[2]
    )
    _validate_manifest_source_contract(private_manifest, root)
    rows = private_manifest["rows"]
    recipe = private_manifest["selection_spec"]["clip_recipe"]
    contract = private_manifest["selection_spec"]["official_source_contract"]
    fetch_helper_sha256 = private_manifest["bindings"]["fetch_inhard_rgb.py"]
    clips_dir = bundle / "clips"
    clips_dir.mkdir(exist_ok=True)
    source_entries: dict[str, dict[str, Any]] = {}
    source_probes: dict[str, dict[str, Any]] = {}
    source_identities: dict[str, dict[str, Any]] = {}
    media_rows: list[dict[str, Any]] = []
    for recording in RECORDINGS:
        source = (source_dir / f"{recording}.mp4").resolve()
        receipt, source_probe, current_identity = _validate_source_receipt(
            _source_receipt_path(bundle, recording),
            source,
            recording,
            f"Online/RGB/{recording}.mp4",
            contract,
            fetch_helper_sha256,
            ffmpeg,
            probe_media,
            source_identity,
        )
        source_probes[recording] = source_probe
        source_identities[recording] = current_identity
        source_entries[recording] = {
            "recording": recording,
            "path": str(source),
            "expected_sha256": contract["expected_source_sha256"][recording],
            "expected_bytes": contract["expected_source_bytes"][recording],
            "sha256": receipt["source_sha256"],
            "bytes": receipt["source_bytes"],
            "official_archive_target": receipt["official_archive_target"],
            "registered_contract": receipt["registered_contract"],
            "probe": receipt["probe"],
        }
    for row in rows:
        source_path = Path(source_entries[row["recording"]]["path"])
        clip_path = clips_dir / row["media_filename"]
        receipt_path = _clip_receipt_path(bundle, row["review_id"])
        if clip_path.exists() or receipt_path.exists():
            if not clip_path.is_file() or not receipt_path.is_file():
                raise G2PublicError(
                    f"incomplete immutable clip/receipt pair: {row['review_id']}"
                )
            clip_receipt = _validate_clip_receipt(
                bundle,
                row,
                clip_path,
                contract,
                recipe,
                source_probes[row["recording"]],
                source_identities[row["recording"]],
                ffmpeg,
                probe_media,
            )
        else:
            frames = row["clip_source_frames"]
            expected_interval_sha256 = _ordered_frame_sha256(
                source_probes[row["recording"]]["frame_sha256s"][
                    frames["start"] : frames["stop_exclusive"]
                ]
            )
            output_probe = _render_one(
                ffmpeg,
                source_path,
                clip_path,
                frames["start"],
                frames["stop_exclusive"],
                recipe,
                contract,
                expected_interval_sha256,
                runner=runner,
                probe_media=probe_media,
            )
            clip_receipt = {
                "schema": "har_g2_public_clip_receipt",
                "schema_version": SCHEMA_VERSION,
                "review_id": row["review_id"],
                "media_filename": row["media_filename"],
                "recording": row["recording"],
                "source_sha256": source_identities[row["recording"]]["sha256"],
                "clip_sha256": sha256_file(clip_path),
                "clip_bytes": clip_path.stat().st_size,
                "clip_source_frames": row["clip_source_frames"],
                "clip_source_times_seconds": row["clip_source_times_seconds"],
                "clip_recipe": recipe,
                "registered_contract": contract,
                "probe": _probe_receipt_binding(output_probe),
                "expected_source_interval_sha256": expected_interval_sha256,
                "actual_output_ordered_frame_sha256": output_probe[
                    "ordered_frame_sha256"
                ],
                "renderer_sha256": _renderer_sha256(ffmpeg),
                "training_authorized": False,
                "merger_training_justified": False,
            }
            try:
                write_once_json(receipt_path, clip_receipt)
            except G2PublicError as exc:
                raise G2PublicError(str(exc)) from exc
        media_rows.append(
            {
                **row,
                "source_sha256": source_entries[row["recording"]]["sha256"],
                "clip_sha256": clip_receipt["clip_sha256"],
                "clip_bytes": clip_receipt["clip_bytes"],
                "probe": clip_receipt["probe"],
            }
        )
    media_manifest_path = bundle / "private" / "media_manifest.json"
    media_manifest = {
        "schema": "har_g2_public_private_media_manifest",
        "schema_version": SCHEMA_VERSION,
        "sources": [source_entries[name] for name in sorted(source_entries)],
        "rows": media_rows,
        "clip_recipe": recipe,
        "training_authorized": False,
        "merger_training_justified": False,
    }
    if media_manifest_path.exists():
        if _load_json(media_manifest_path) != media_manifest:
            raise G2PublicError("immutable private media manifest drifted")
    else:
        try:
            write_once_json(media_manifest_path, media_manifest)
        except G2PublicError as exc:
            raise G2PublicError(str(exc)) from exc
    bundle_receipt_path = bundle / "private" / "receipts" / "media_bundle.json"
    artifact_paths = [
        media_manifest_path,
        *[_source_receipt_path(bundle, name) for name in sorted(source_entries)],
        *[
            _clip_receipt_path(bundle, row["review_id"])
            for row in sorted(rows, key=lambda value: value["review_id"])
        ],
        *[
            clips_dir / row["media_filename"]
            for row in sorted(rows, key=lambda value: value["review_id"])
        ],
    ]
    bundle_receipt = {
        "schema": "har_g2_public_media_bundle_receipt",
        "schema_version": SCHEMA_VERSION,
        "artifacts": [
            {
                "path": path.relative_to(bundle).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in artifact_paths
        ],
        "training_authorized": False,
        "merger_training_justified": False,
    }
    if bundle_receipt_path.exists():
        if _load_json(bundle_receipt_path) != bundle_receipt:
            raise G2PublicError("immutable media bundle receipt drifted")
    else:
        try:
            write_once_json(bundle_receipt_path, bundle_receipt)
        except G2PublicError as exc:
            raise G2PublicError(str(exc)) from exc
    return media_manifest


def render_selected_clips(
    bundle: Path,
    source_dir: Path,
    ffmpeg: str,
) -> dict[str, Any]:
    """Production renderer; synthetic runner/probe hooks are intentionally private."""

    candidate = Path(ffmpeg)
    validated_ffmpeg = _validate_ffmpeg_executable(candidate)
    return _render_selected_clips_impl(
        bundle,
        source_dir,
        validated_ffmpeg,
        probe_media=_probe_media_ffmpeg,
    )


def _validate_media_bundle(
    bundle: Path,
    private_manifest: Mapping[str, Any],
    repository_root: Path,
    ffmpeg: str,
    probe_media: Callable[[Path, str], dict[str, Any]],
    source_identity: Callable[[Path], dict[str, Any]] = _source_file_identity,
) -> None:
    media_manifest_path = bundle / "private" / "media_manifest.json"
    bundle_receipt_path = bundle / "private" / "receipts" / "media_bundle.json"
    media_manifest = _load_json(media_manifest_path)
    bundle_receipt = _load_json(bundle_receipt_path)
    recipe = private_manifest["selection_spec"]["clip_recipe"]
    contract = private_manifest["selection_spec"]["official_source_contract"]
    fetch_helper_sha256 = private_manifest["bindings"]["fetch_inhard_rgb.py"]
    actual_helper_sha256 = sha256_file(_fetch_helper_path(repository_root))
    if actual_helper_sha256 != fetch_helper_sha256:
        raise G2PublicError(
            "reviewed sparse fetch-helper hash drift before media authorization"
        )
    if (
        not isinstance(media_manifest, dict)
        or media_manifest.get("schema")
        != "har_g2_public_private_media_manifest"
        or media_manifest.get("schema_version") != SCHEMA_VERSION
        or media_manifest.get("clip_recipe") != recipe
        or media_manifest.get("training_authorized") is not False
        or media_manifest.get("merger_training_justified") is not False
    ):
        raise G2PublicError("private media manifest identity/authorization drift")
    if (
        not isinstance(bundle_receipt, dict)
        or bundle_receipt.get("schema")
        != "har_g2_public_media_bundle_receipt"
        or bundle_receipt.get("schema_version") != SCHEMA_VERSION
        or bundle_receipt.get("training_authorized") is not False
        or bundle_receipt.get("merger_training_justified") is not False
    ):
        raise G2PublicError("media bundle receipt identity/authorization drift")
    rows = media_manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != 80:
        raise G2PublicError("private media manifest must contain exactly 80 rows")
    selected_by_id = {
        row["review_id"]: row for row in private_manifest["rows"]
    }
    if {row.get("review_id") for row in rows if isinstance(row, dict)} != set(
        selected_by_id
    ):
        raise G2PublicError("media manifest review-ID set drifted")
    expected_filenames = {
        row["media_filename"] for row in private_manifest["rows"]
    }
    clips_dir = bundle / "clips"
    clip_entries = list(clips_dir.iterdir()) if clips_dir.is_dir() else []
    actual_names = {path.name for path in clip_entries}
    if actual_names != expected_filenames:
        missing = sorted(expected_filenames - actual_names)
        wrong = sorted(actual_names - expected_filenames)
        raise G2PublicError(f"clip file set drift; missing={missing}, wrong={wrong}")
    unsafe_clips = sorted(
        path.name
        for path in clip_entries
        if path.is_symlink() or not path.is_file()
    )
    if unsafe_clips:
        raise G2PublicError(f"unsafe rendered clip entries: {unsafe_clips}")
    sources = media_manifest.get("sources")
    if not isinstance(sources, list) or len(sources) != 4:
        raise G2PublicError("media manifest must bind exactly four source MP4s")
    source_by_recording = {
        source.get("recording"): source
        for source in sources
        if isinstance(source, dict)
    }
    if set(source_by_recording) != set(RECORDINGS):
        raise G2PublicError("media source allowlist drifted")
    source_receipts_dir = bundle / "private" / "receipts" / "sources"
    expected_source_receipts = {
        f"{recording}.json" for recording in source_by_recording
    }
    source_receipt_entries = (
        list(source_receipts_dir.iterdir()) if source_receipts_dir.is_dir() else []
    )
    if (
        {path.name for path in source_receipt_entries} != expected_source_receipts
        or any(path.is_symlink() or not path.is_file() for path in source_receipt_entries)
    ):
        raise G2PublicError("source receipt file set drifted")
    clip_receipts_dir = bundle / "private" / "receipts" / "clips"
    expected_clip_receipts = {
        f"{review_id}.json" for review_id in selected_by_id
    }
    clip_receipt_entries = (
        list(clip_receipts_dir.iterdir()) if clip_receipts_dir.is_dir() else []
    )
    if (
        {path.name for path in clip_receipt_entries} != expected_clip_receipts
        or any(path.is_symlink() or not path.is_file() for path in clip_receipt_entries)
    ):
        raise G2PublicError("clip receipt file set drifted")
    source_probes: dict[str, dict[str, Any]] = {}
    source_identities: dict[str, dict[str, Any]] = {}
    for recording, source in source_by_recording.items():
        source_path = Path(source["path"])
        receipt, source_probe, current_identity = _validate_source_receipt(
            _source_receipt_path(bundle, recording),
            source_path,
            recording,
            f"Online/RGB/{recording}.mp4",
            contract,
            fetch_helper_sha256,
            ffmpeg,
            probe_media,
            source_identity,
        )
        source_probes[recording] = source_probe
        source_identities[recording] = current_identity
        if (
            source.get("expected_sha256")
            != contract["expected_source_sha256"][recording]
            or source.get("expected_bytes")
            != contract["expected_source_bytes"][recording]
            or source.get("sha256") != current_identity["sha256"]
            or source.get("bytes") != current_identity["bytes"]
        ):
            raise G2PublicError(f"source identity binding drift: {recording}")
        if source.get("probe") != receipt["probe"]:
            raise G2PublicError(f"source probe binding drift: {recording}")
    media_by_id = {row["review_id"]: row for row in rows}
    seen_hashes: set[str] = set()
    for review_id, selected in selected_by_id.items():
        media = media_by_id[review_id]
        for key, value in selected.items():
            if media.get(key) != value:
                raise G2PublicError(
                    f"private media mapping drift for {review_id}/{key}"
                )
        clip_path = clips_dir / selected["media_filename"]
        receipt = _validate_clip_receipt(
            bundle,
            selected,
            clip_path,
            contract,
            recipe,
            source_probes[selected["recording"]],
            source_identities[selected["recording"]],
            ffmpeg,
            probe_media,
        )
        if media.get("clip_sha256") != receipt["clip_sha256"]:
            raise G2PublicError(f"media clip hash drift: {review_id}")
        if media.get("probe") != receipt["probe"]:
            raise G2PublicError(f"media clip probe drift: {review_id}")
        if receipt["clip_sha256"] in seen_hashes:
            raise G2PublicError(
                f"duplicate rendered clip content detected: {review_id}"
            )
        seen_hashes.add(receipt["clip_sha256"])
    _validate_receipt_artifacts(
        bundle,
        bundle_receipt,
        expected_schema="har_g2_public_media_bundle_receipt",
        expected_paths={
            "private/media_manifest.json",
            *{
                _source_receipt_path(bundle, recording)
                .relative_to(bundle)
                .as_posix()
                for recording in source_by_recording
            },
            *{
                _clip_receipt_path(bundle, review_id)
                .relative_to(bundle)
                .as_posix()
                for review_id in selected_by_id
            },
            *{
                (clips_dir / row["media_filename"]).relative_to(bundle).as_posix()
                for row in private_manifest["rows"]
            },
        },
    )


def _build_readiness_report_impl(
    bundle: Path,
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    repository_root: Path,
    ffmpeg: str | None,
    probe_media: Callable[[Path, str], dict[str, Any]],
    *,
    runtime_error: str | None = None,
    source_identity: Callable[[Path], dict[str, Any]] = _source_file_identity,
) -> dict[str, Any]:
    errors: list[str] = []
    private_manifest: dict[str, Any] | None = None
    try:
        private_manifest = validate_selection_bundle(
            bundle,
            sequence_index_path,
            classes_path,
            oof_manifest_path,
            config_path,
            repository_root=repository_root,
        )
    except (G2PublicError, OSError) as exc:
        errors.append(str(exc))
    if private_manifest is not None:
        if runtime_error is not None or ffmpeg is None:
            errors.append(runtime_error or "ffmpeg runtime unavailable")
        else:
            try:
                _validate_media_bundle(
                    bundle.resolve(),
                    private_manifest,
                    repository_root,
                    ffmpeg,
                    probe_media,
                    source_identity,
                )
            except (G2PublicError, OSError) as exc:
                errors.append(str(exc))
    annotation_authorized = not errors
    return {
        "schema": "har_g2_public_annotation_readiness",
        "schema_version": SCHEMA_VERSION,
        "path_name": "G2-Public",
        "annotation_collection_authorized": annotation_authorized,
        "training_authorized": False,
        "merger_training_justified": False,
        "protected_final_accessed": False,
        "checks": {
            "selection_replay_and_hashes": private_manifest is not None,
            "exact_80_rendered_clips_and_receipts": annotation_authorized,
            "public_blinding": private_manifest is not None,
            "independent_annotation_complete": False,
            "agreement_complete": False,
            "feature_replay_complete": False,
        },
        "validation_errors": errors,
        "remaining_training_blockers": [
            "completed observations from one primary annotator for all 80 clips",
            "completed observations from a genuinely independent second annotator "
            "for the 32 QA clips",
            "agreement analysis",
            "feature replay proving private ground truth is excluded from learned inputs",
            "a separate downstream training authorization decision",
        ],
    }


def build_readiness_report(
    bundle: Path,
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Production readiness replay; authorization always uses a real ffmpeg probe."""

    root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parents[2]
    )
    try:
        ffmpeg = discover_ffmpeg()
        runtime_error = None
    except G2PublicError as exc:
        ffmpeg = None
        runtime_error = str(exc)
    return _build_readiness_report_impl(
        bundle,
        sequence_index_path,
        classes_path,
        oof_manifest_path,
        config_path,
        root,
        ffmpeg,
        _probe_media_ffmpeg,
        runtime_error=runtime_error,
    )


def verify_bundle(
    bundle: Path,
    sequence_index_path: Path,
    classes_path: Path,
    oof_manifest_path: Path,
    config_path: Path,
    *,
    report_path: Path | None = None,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    report = build_readiness_report(
        bundle,
        sequence_index_path,
        classes_path,
        oof_manifest_path,
        config_path,
        repository_root=repository_root,
    )
    if report_path is not None:
        try:
            report_path.resolve().relative_to((bundle / "public").resolve())
        except ValueError:
            pass
        else:
            raise G2PublicError(
                "readiness reports are private and cannot be written under public/"
            )
        try:
            write_once_json(report_path, report)
        except G2PublicError as exc:
            raise G2PublicError(str(exc)) from exc
    return report


OBSERVATION_KEYS = {
    "review_id",
    "annotator_id",
    "usable",
    "object_alias",
    "contact_observation",
    "visibility",
}
CONTACT_KEYS = {
    "state",
    "first_contact_time_seconds",
    "grasp_boundary_seconds",
    "release_boundary_seconds",
}
VISIBILITY_KEYS = {
    "object",
    "contact",
    "boundary",
    "missingness_reason",
}


def _optional_boundary(value: Any, duration: float, label: str) -> float | None:
    if value is None:
        return None
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or value > duration
    ):
        raise G2PublicError(f"{label} must be null or within the clip duration")
    return float(value)


def validate_completed_observations(
    bundle: Path,
    observations_path: Path,
    expected_role: str,
) -> dict[str, Any]:
    """Validate a complete public export without authorizing any training use."""

    observations_path = Path(observations_path)
    try:
        if observations_path.is_symlink():
            raise G2PublicError(
                f"symlink input is not allowed: {observations_path}"
            )
        raw = observations_path.read_bytes()
    except OSError as exc:
        raise G2PublicError(
            f"cannot read completed observations {observations_path}: {exc}"
        ) from exc
    assert_no_public_leakage_bytes(observations_path.name, raw)
    try:
        observations = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise G2PublicError(
            f"invalid JSON input {observations_path}: {exc}"
        ) from exc
    return _validate_completed_observations_object(
        bundle, observations, expected_role
    )


def _validate_completed_observations_object(
    bundle: Path,
    observations: Any,
    expected_role: str,
) -> dict[str, Any]:
    """Validate an already parsed complete public observation export."""

    if expected_role not in {"primary", "secondary_qa"}:
        raise G2PublicError("observation role must be primary or secondary_qa")
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    _validate_selection_publication(bundle)
    if not isinstance(observations, dict):
        raise G2PublicError("completed observations must be an object")
    assert_no_public_leakage_bytes(
        f"{expected_role}_observations.json",
        canonical_json(observations).encode(),
    )
    _require_exact_keys(
        observations,
        {
            "schema",
            "schema_version",
            "assignment_role",
            "training_authorized",
            "merger_training_justified",
            "annotations",
        },
        "completed observations",
    )
    if (
        observations["schema"] != "har_g2_public_observations"
        or observations["schema_version"] != SCHEMA_VERSION
        or observations["assignment_role"] != expected_role
        or observations["training_authorized"] is not False
        or observations["merger_training_justified"] is not False
    ):
        raise G2PublicError("completed-observation identity/authorization drift")
    assignment_name = (
        "primary_assignment.json"
        if expected_role == "primary"
        else "secondary_qa_assignment.json"
    )
    assignment_path = bundle / "public" / assignment_name
    _validate_receipt_artifacts(
        bundle,
        _load_json(bundle / "private" / "selection_receipt.json"),
        expected_schema="har_g2_public_selection_receipt",
        expected_paths={
            "private/selection.json",
            "public/primary_assignment.json",
            "public/secondary_qa_assignment.json",
            "public/primary_annotation.html",
            "public/secondary_qa_annotation.html",
        },
    )
    assignment = _load_json(assignment_path)
    _validate_public_assignment(
        assignment,
        expected_role=expected_role,
        expected_count=80 if expected_role == "primary" else 32,
    )
    expected_rows = assignment["rows"]
    annotations = observations["annotations"]
    if not isinstance(annotations, list) or len(annotations) != len(expected_rows):
        raise G2PublicError("completed observations do not cover the full assignment")
    expected_ids = [row["review_id"] for row in expected_rows]
    actual_ids = [
        row.get("review_id") if isinstance(row, dict) else None
        for row in annotations
    ]
    if actual_ids != expected_ids or len(set(actual_ids)) != len(expected_ids):
        raise G2PublicError("completed-observation ID order/set drifted")
    annotator_ids: set[str] = set()
    visibility_values = {"visible", "partly_visible", "not_visible", "unclear"}
    missingness_values = {
        "none",
        "blur",
        "hand_occlusion",
        "object_occlusion",
        "out_of_frame",
        "other",
    }
    for annotation, assigned in zip(annotations, expected_rows):
        if not isinstance(annotation, dict):
            raise G2PublicError("annotation row must be an object")
        _require_exact_keys(annotation, OBSERVATION_KEYS, "annotation row")
        annotator_id = annotation["annotator_id"]
        if (
            not isinstance(annotator_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_.@-]{1,64}", annotator_id)
        ):
            raise G2PublicError("annotator ID is missing or unsafe")
        annotator_ids.add(annotator_id)
        if annotation["usable"] not in {"usable", "unusable"}:
            raise G2PublicError("annotation usability is invalid")
        if annotation["object_alias"] not in PUBLIC_OBJECT_ALIASES:
            raise G2PublicError("annotation object alias is invalid")
        contact = annotation["contact_observation"]
        visibility = annotation["visibility"]
        if not isinstance(contact, dict) or not isinstance(visibility, dict):
            raise G2PublicError("contact and visibility observations must be objects")
        _require_exact_keys(contact, CONTACT_KEYS, "contact observation")
        _require_exact_keys(visibility, VISIBILITY_KEYS, "visibility observation")
        state = contact["state"]
        if state not in {"no_contact", "contact", "grasped", "released", "unclear"}:
            raise G2PublicError("contact state is invalid")
        duration = assigned["clip_timing"]["duration_seconds"]
        first = _optional_boundary(
            contact["first_contact_time_seconds"], duration, "first contact"
        )
        grasp = _optional_boundary(
            contact["grasp_boundary_seconds"], duration, "grasp boundary"
        )
        release = _optional_boundary(
            contact["release_boundary_seconds"], duration, "release boundary"
        )
        required_presence = {
            "no_contact": (False, False, False),
            "contact": (True, False, False),
            "grasped": (True, True, False),
            "released": (True, True, True),
        }
        if state in required_presence:
            actual_presence = (
                first is not None,
                grasp is not None,
                release is not None,
            )
            if actual_presence != required_presence[state]:
                raise G2PublicError(
                    f"boundary presence is inconsistent with contact state {state}"
                )
        ordered = [value for value in (first, grasp, release) if value is not None]
        if ordered != sorted(ordered):
            raise G2PublicError("contact boundaries are not chronologically ordered")
        for field in ("object", "contact", "boundary"):
            if visibility[field] not in visibility_values:
                raise G2PublicError(f"{field} visibility is invalid")
        missingness = visibility["missingness_reason"]
        if missingness not in missingness_values:
            raise G2PublicError("missingness reason is invalid")
        has_missing_visibility = any(
            visibility[field] in {"not_visible", "unclear"}
            for field in ("object", "contact", "boundary")
        )
        if (missingness == "none") == has_missing_visibility:
            raise G2PublicError("visibility and missingness reason are inconsistent")
        if annotation["usable"] == "unusable" and missingness == "none":
            raise G2PublicError("unusable clips require a missingness reason")
        if visibility["object"] == "not_visible" and annotation["object_alias"] != "unclear":
            raise G2PublicError("an invisible object must use the unclear alias")
        if visibility["contact"] == "not_visible" and first is not None:
            raise G2PublicError("invisible contact cannot have a contact boundary")
        if visibility["boundary"] == "not_visible" and (
            grasp is not None or release is not None
        ):
            raise G2PublicError("invisible boundaries must be null")
    if len(annotator_ids) != 1:
        raise G2PublicError("one stable annotator ID is required for each assignment")
    return observations


@contextlib.contextmanager
def _observation_registry_lock(bundle: Path):
    registry_dir = bundle / "private" / "completed_observations"
    registry_dir.mkdir(exist_ok=True)
    lock_path = registry_dir / ".registration.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(lock_path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise G2PublicError("completed-observation registry lock is unsafe")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _fsync_directory(registry_dir)
        yield registry_dir
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _require_independent_annotators(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> None:
    left_id = left["annotations"][0]["annotator_id"]
    right_id = right["annotations"][0]["annotator_id"]
    if left_id == right_id:
        raise G2PublicError(
            "primary and secondary-QA observations require different annotator IDs"
        )


def register_completed_observations(
    bundle: Path,
    observations_path: Path,
    expected_role: str,
) -> Path:
    """Atomically register a validated observation export as one write-once claim."""

    bundle = Path(os.path.abspath(os.fspath(bundle)))
    observations = validate_completed_observations(
        bundle, observations_path, expected_role
    )
    observations_bytes = canonical_json(observations).encode()
    assignment_name = (
        "primary_assignment.json"
        if expected_role == "primary"
        else "secondary_qa_assignment.json"
    )
    assignment_path = bundle / "public" / assignment_name
    receipt = {
        "schema": "har_g2_public_completed_observations_receipt",
        "schema_version": SCHEMA_VERSION,
        "assignment_role": expected_role,
        "annotator_id": observations["annotations"][0]["annotator_id"],
        "assignment_sha256": sha256_file(assignment_path),
        "observations_sha256": hashlib.sha256(observations_bytes).hexdigest(),
        "observations_bytes": len(observations_bytes),
        "training_authorized": False,
        "merger_training_justified": False,
    }
    with _observation_registry_lock(bundle) as registry_dir:
        destination = registry_dir / f"{expected_role}.json"
        if _path_lexists(destination):
            raise G2PublicError(
                f"completed observations are already registered for {expected_role}"
            )
        other_role = "secondary_qa" if expected_role == "primary" else "primary"
        other_path = registry_dir / f"{other_role}.json"
        if _path_lexists(other_path):
            other = _validate_registered_completed_observations_role(
                bundle, other_role
            )
            _require_independent_annotators(observations, other)
        try:
            write_once_json(
                destination,
                {
                    "schema": "har_g2_public_registered_observations",
                    "schema_version": SCHEMA_VERSION,
                    "observations": observations,
                    "receipt": receipt,
                },
            )
        except G2PublicError as exc:
            raise G2PublicError(
                f"completed observations are already registered for {expected_role}"
            ) from exc
    return destination


def _validate_registered_completed_observations_role(
    bundle: Path,
    expected_role: str,
) -> dict[str, Any]:
    bundle = Path(os.path.abspath(os.fspath(bundle)))
    if expected_role not in {"primary", "secondary_qa"}:
        raise G2PublicError("observation role must be primary or secondary_qa")
    registry_dir = bundle / "private" / "completed_observations"
    registered_path = registry_dir / f"{expected_role}.json"
    if not registered_path.is_file() or registered_path.is_symlink():
        raise G2PublicError(
            f"registered completed observations are missing or unsafe for {expected_role}"
        )
    registered = _load_json(registered_path)
    if not isinstance(registered, dict):
        raise G2PublicError("registered completed observations must be an object")
    _require_exact_keys(
        registered,
        {"schema", "schema_version", "observations", "receipt"},
        "registered completed observations",
    )
    if (
        registered["schema"] != "har_g2_public_registered_observations"
        or registered["schema_version"] != SCHEMA_VERSION
    ):
        raise G2PublicError("registered completed-observation identity drifted")
    observations = registered["observations"]
    receipt = registered["receipt"]
    if not isinstance(receipt, dict) or not isinstance(observations, dict):
        raise G2PublicError("completed-observations receipt must be an object")
    _require_exact_keys(
        receipt,
        {
            "schema",
            "schema_version",
            "assignment_role",
            "annotator_id",
            "assignment_sha256",
            "observations_sha256",
            "observations_bytes",
            "training_authorized",
            "merger_training_justified",
        },
        "completed-observations receipt",
    )
    observations_bytes = canonical_json(observations).encode()
    assignment_name = (
        "primary_assignment.json"
        if expected_role == "primary"
        else "secondary_qa_assignment.json"
    )
    assignment_path = bundle / "public" / assignment_name
    if (
        receipt["schema"] != "har_g2_public_completed_observations_receipt"
        or receipt["schema_version"] != SCHEMA_VERSION
        or receipt["assignment_role"] != expected_role
        or receipt["assignment_sha256"] != sha256_file(assignment_path)
        or receipt["observations_sha256"]
        != hashlib.sha256(observations_bytes).hexdigest()
        or receipt["observations_bytes"] != len(observations_bytes)
        or receipt["training_authorized"] is not False
        or receipt["merger_training_justified"] is not False
    ):
        raise G2PublicError(
            f"completed-observations receipt replay failed for {expected_role}"
        )
    observations = _validate_completed_observations_object(
        bundle, observations, expected_role
    )
    if receipt["annotator_id"] != observations["annotations"][0]["annotator_id"]:
        raise G2PublicError("completed-observations annotator binding drifted")
    return observations


def validate_registered_completed_observations(
    bundle: Path,
    expected_role: str,
) -> dict[str, Any]:
    """Replay registered observations and enforce cross-role independence."""

    bundle = Path(os.path.abspath(os.fspath(bundle)))
    observations = _validate_registered_completed_observations_role(
        bundle, expected_role
    )
    other_role = "secondary_qa" if expected_role == "primary" else "primary"
    other_path = (
        bundle / "private" / "completed_observations" / f"{other_role}.json"
    )
    if _path_lexists(other_path):
        other = _validate_registered_completed_observations_role(
            bundle, other_role
        )
        _require_independent_annotators(observations, other)
    return observations


STRICT_OOF_MANIFEST_KEYS = {
    "schema",
    "schema_version",
    "rows",
    "continuous_rows",
    "class_names",
    "source_hashes",
    "checkpoint_hashes",
    "checkpoint_config_hashes",
    "temperatures",
    "timing",
    "object_quality",
    "endpoint_checkpoint_sha256",
    "expert_influence_subjects_by_fold",
    "expert_protocol_evidence_by_fold",
    "scientific_provenance_eligible",
    "merger_training_justified",
    "protected_final_included",
    "npz_sha256",
    "manifest_sha256",
}
BOUNDARY_FIELDS = (
    "first_contact_time_seconds",
    "grasp_boundary_seconds",
    "release_boundary_seconds",
)
STRICT_OOF_MANIFEST_FILE_SHA256 = (
    "f745ff5fa26bdd4cbb441349c84e88b1afc1573fc9594e56dfd1efb4d10ac321"
)
STRICT_OOF_MANIFEST_CANONICAL_SHA256 = (
    "006761beb67a3e1205e399276eace0b41befb8a2ed92f5cd3a4d34442223a200"
)
STRICT_OOF_NPZ_SHA256 = (
    "63193e6bc2ccd54c4f872d1f912522f4469c3429157dd9c99dd0e5ecc4324427"
)
G2_PUBLIC_V3_PRIMARY_ASSIGNMENT_SHA256 = (
    "2834b56f9b2418fa08189204d1d3a307e836429bd08f620d4f2b6e7a06e415bf"
)
G2_PUBLIC_V3_REGISTERED_PRIMARY_SHA256 = (
    "293758b8f82c37b9821b65e5b0bc9100b09f1a12a5f85ba212a0d7e675cfaca5"
)


def _strict_oof_provenance(
    oof_manifest_path: Path,
    *,
    expected_file_sha256: str = STRICT_OOF_MANIFEST_FILE_SHA256,
    expected_canonical_sha256: str = STRICT_OOF_MANIFEST_CANONICAL_SHA256,
    expected_npz_sha256: str = STRICT_OOF_NPZ_SHA256,
) -> dict[str, Any]:
    manifest = _load_json(oof_manifest_path)
    if not isinstance(manifest, dict):
        raise G2PublicError("strict OOF manifest must be an object")
    _require_exact_keys(manifest, STRICT_OOF_MANIFEST_KEYS, "strict OOF manifest")
    canonical_sha256 = manifest["manifest_sha256"]
    folds = manifest.get("expert_influence_subjects_by_fold")
    protocol = manifest.get("expert_protocol_evidence_by_fold")
    file_sha256 = sha256_file(oof_manifest_path)
    if (
        manifest.get("schema") != "har_expert_prediction_cache"
        or manifest.get("schema_version") != 2
        or manifest.get("rows") != 3357
        or manifest.get("scientific_provenance_eligible") is not True
        or manifest.get("merger_training_justified") is not False
        or manifest.get("protected_final_included") is not False
        or not isinstance(folds, dict)
        or set(folds) != {"held_P15", "held_P16"}
        or not isinstance(protocol, dict)
        or set(protocol) != {"held_P15", "held_P16"}
        or file_sha256 != expected_file_sha256
        or canonical_sha256 != expected_canonical_sha256
        or manifest.get("npz_sha256") != expected_npz_sha256
        or not isinstance(manifest.get("npz_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["npz_sha256"])
    ):
        raise G2PublicError("strict OOF provenance replay failed")
    for fold_name, experts in folds.items():
        if not isinstance(experts, dict) or set(experts) != {"skeleton", "object"}:
            raise G2PublicError(f"strict OOF influence set drifted for {fold_name}")
        for expert, influence in experts.items():
            if not isinstance(influence, dict) or set(influence) != set(
                INFLUENCE_FIELDS
            ):
                raise G2PublicError(
                    f"strict OOF influence fields drifted for {fold_name}/{expert}"
                )
            for field in INFLUENCE_FIELDS:
                subjects = influence[field]
                if (
                    not isinstance(subjects, list)
                    or any(not isinstance(subject, str) for subject in subjects)
                    or len(subjects) != len(set(subjects))
                ):
                    raise G2PublicError(
                        f"strict OOF influence subjects drifted for "
                        f"{fold_name}/{expert}/{field}"
                    )
                if fold_name.removeprefix("held_") in subjects:
                    raise G2PublicError(
                        f"held subject influences {fold_name}/{expert}/{field}"
                    )
        protocol_experts = protocol[fold_name]
        if (
            not isinstance(protocol_experts, dict)
            or set(protocol_experts) != {"skeleton", "object"}
        ):
            raise G2PublicError(
                f"strict OOF protocol evidence drifted for {fold_name}"
            )
        for expert, evidence in protocol_experts.items():
            if (
                not isinstance(evidence, dict)
                or evidence.get("protected_final_used") is not False
                or evidence.get("selection_used_for_training_or_checkpointing")
                is not False
            ):
                raise G2PublicError(
                    f"strict OOF protocol flags drifted for {fold_name}/{expert}"
                )
    return {
        "status": "provenance_ready",
        "meaning": "Provenance readiness only; this does not permit merger training.",
        "manifest_path": str(Path(oof_manifest_path)),
        "manifest_file_sha256": file_sha256,
        "canonical_manifest_sha256": canonical_sha256,
        "declared_npz_sha256": manifest["npz_sha256"],
        "rows": manifest["rows"],
        "held_folds": sorted(folds),
        "scientific_provenance_eligible": True,
        "merger_training_justified": False,
        "protected_final_included": False,
        "npz_opened": False,
    }


def _proportions(values: Sequence[Any]) -> dict[str, dict[str, int | float]]:
    denominator = len(values)
    return {
        str(value): {
            "numerator": count,
            "denominator": denominator,
            "proportion": count / denominator,
        }
        for value, count in sorted(Counter(values).items(), key=lambda item: str(item[0]))
    }


def _describe_annotations(
    annotations: Sequence[Mapping[str, Any]],
    private_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    def field_values(rows: Sequence[Mapping[str, Any]], field: str) -> list[Any]:
        if field.startswith("visibility."):
            key = field.split(".", 1)[1]
            return [row["visibility"][key] for row in rows]
        if field == "contact_state":
            return [row["contact_observation"]["state"] for row in rows]
        return [row[field] for row in rows]

    fields = (
        "usable",
        "object_alias",
        "contact_state",
        "visibility.object",
        "visibility.contact",
        "visibility.boundary",
        "visibility.missingness_reason",
    )

    def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            **{field: _proportions(field_values(rows, field)) for field in fields},
        }

    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        "subject_alias": defaultdict(list),
        "private_class_id": defaultdict(list),
    }
    for annotation in annotations:
        private = private_by_id[annotation["review_id"]]
        grouped["subject_alias"][str(private["subject_alias"])].append(annotation)
        grouped["private_class_id"][str(private["class_id"])].append(annotation)
    return {
        "claim_scope": (
            "Deterministic descriptive counts and proportions only; no inferential "
            "or predictive claim is made."
        ),
        "overall": summary(annotations),
        "by_subject_alias": {
            key: summary(rows)
            for key, rows in sorted(grouped["subject_alias"].items())
        },
        "by_private_class_id": {
            key: summary(rows)
            for key, rows in sorted(grouped["private_class_id"].items())
        },
    }


def _cohen_kappa(left: Sequence[Any], right: Sequence[Any]) -> dict[str, Any]:
    if len(left) != len(right) or not left:
        raise G2PublicError("kappa inputs must be paired and non-empty")
    count = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / count
    categories = set(left) | set(right)
    expected = sum(
        left.count(category) * right.count(category) for category in categories
    ) / (count * count)
    value = None if expected == 1.0 else (observed - expected) / (1.0 - expected)
    return {
        "matched_rows": count,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "kappa": value,
        "degenerate": value is None,
    }


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _agreement(
    primary: Sequence[Mapping[str, Any]],
    secondary: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if [row["review_id"] for row in primary] != [
        row["review_id"] for row in secondary
    ]:
        raise G2PublicError("primary QA subset reconstruction order drifted")
    kappas = {
        "object_alias": _cohen_kappa(
            [row["object_alias"] for row in primary],
            [row["object_alias"] for row in secondary],
        ),
        "contact_state": _cohen_kappa(
            [row["contact_observation"]["state"] for row in primary],
            [row["contact_observation"]["state"] for row in secondary],
        ),
        "visibility_object": _cohen_kappa(
            [row["visibility"]["object"] for row in primary],
            [row["visibility"]["object"] for row in secondary],
        ),
        "visibility_contact": _cohen_kappa(
            [row["visibility"]["contact"] for row in primary],
            [row["visibility"]["contact"] for row in secondary],
        ),
        "visibility_boundary": _cohen_kappa(
            [row["visibility"]["boundary"] for row in primary],
            [row["visibility"]["boundary"] for row in secondary],
        ),
    }
    all_differences: list[float] = []
    mismatch_count = 0
    boundaries: dict[str, Any] = {}
    for field in BOUNDARY_FIELDS:
        differences: list[float] = []
        mismatches = 0
        for left, right in zip(primary, secondary, strict=True):
            left_value = left["contact_observation"][field]
            right_value = right["contact_observation"][field]
            if (left_value is None) != (right_value is None):
                mismatches += 1
            elif left_value is not None:
                differences.append(abs(float(left_value) - float(right_value)))
        mismatch_count += mismatches
        all_differences.extend(differences)
        boundaries[field] = {
            "matched_count": len(differences),
            "missing_or_presence_mismatch_count": mismatches,
            "median_absolute_difference_seconds": _median(differences),
        }
    object_kappa = kappas["object_alias"]["kappa"]
    contact_kappa = kappas["contact_state"]["kappa"]
    overall_median = _median(all_differences)
    if (
        object_kappa is not None
        and contact_kappa is not None
        and object_kappa >= 0.85
        and contact_kappa >= 0.85
        and overall_median is not None
        and overall_median <= 0.20
        and mismatch_count == 0
    ):
        status = "pass"
    elif (
        object_kappa is not None
        and contact_kappa is not None
        and object_kappa >= 0.75
        and contact_kappa >= 0.75
        and overall_median is not None
        and overall_median <= 0.30
    ):
        status = "review"
    else:
        status = "stop"
    return {
        "agreement_status": status,
        "comparison": "pre_adjudication",
        "qa_rows": len(primary),
        "kappas": kappas,
        "visibility_threshold_note": (
            "Visibility kappas are descriptive and are not used in the "
            "preregistered status thresholds."
        ),
        "boundaries": boundaries,
        "overall_matched_boundary_count": len(all_differences),
        "overall_boundary_presence_mismatch_count": mismatch_count,
        "overall_median_absolute_difference_seconds": overall_median,
    }


def analyze_observations(
    bundle: Path,
    oof_manifest_path: Path,
    *,
    report_path: Path | None = None,
    _expected_oof_file_sha256: str = STRICT_OOF_MANIFEST_FILE_SHA256,
    _expected_oof_canonical_sha256: str = STRICT_OOF_MANIFEST_CANONICAL_SHA256,
    _expected_oof_npz_sha256: str = STRICT_OOF_NPZ_SHA256,
    _expected_primary_assignment_sha256: str = (
        G2_PUBLIC_V3_PRIMARY_ASSIGNMENT_SHA256
    ),
    _expected_registered_primary_sha256: str = (
        G2_PUBLIC_V3_REGISTERED_PRIMARY_SHA256
    ),
) -> dict[str, Any]:
    """Replay immutable observations and report evidence without training authority."""

    bundle = Path(os.path.abspath(os.fspath(bundle)))
    _validate_selection_publication(bundle)
    selection_path = bundle / "private" / "selection.json"
    selection_receipt_path = bundle / "private" / "selection_receipt.json"
    primary_assignment_path = bundle / "public" / "primary_assignment.json"
    secondary_assignment_path = bundle / "public" / "secondary_qa_assignment.json"
    selection_claim_path = _selection_claim_path(bundle)
    selection_complete_path = bundle / SELECTION_COMPLETE_PATH
    primary_registered_path = (
        bundle / "private" / "completed_observations" / "primary.json"
    )
    if (
        sha256_file(primary_assignment_path)
        != _expected_primary_assignment_sha256
        or sha256_file(primary_registered_path)
        != _expected_registered_primary_sha256
    ):
        raise G2PublicError("accepted G2-Public primary evidence identity drifted")
    _validate_receipt_artifacts(
        bundle,
        _load_json(selection_receipt_path),
        expected_schema="har_g2_public_selection_receipt",
        expected_paths={
            "private/selection.json",
            "public/primary_assignment.json",
            "public/secondary_qa_assignment.json",
            "public/primary_annotation.html",
            "public/secondary_qa_annotation.html",
        },
    )
    selection = _load_json(selection_path)
    primary = validate_registered_completed_observations(bundle, "primary")
    private_by_id = {row["review_id"]: row for row in selection["rows"]}
    primary_annotations = primary["annotations"]
    secondary_registered_path = (
        bundle / "private" / "completed_observations" / "secondary_qa.json"
    )
    bindings = {
        "selection": {
            "path": str(selection_path),
            "sha256": sha256_file(selection_path),
        },
        "selection_receipt": {
            "path": str(selection_receipt_path),
            "sha256": sha256_file(selection_receipt_path),
        },
        "selection_claim": {
            "path": str(selection_claim_path),
            "sha256": sha256_file(selection_claim_path),
        },
        "selection_complete_marker": {
            "path": str(selection_complete_path),
            "sha256": sha256_file(selection_complete_path),
        },
        "primary_assignment": {
            "path": str(primary_assignment_path),
            "sha256": sha256_file(primary_assignment_path),
        },
        "secondary_qa_assignment": {
            "path": str(secondary_assignment_path),
            "sha256": sha256_file(secondary_assignment_path),
        },
        "primary_registered_observations": {
            "path": str(primary_registered_path),
            "sha256": sha256_file(primary_registered_path),
        },
    }
    if _path_lexists(secondary_registered_path):
        secondary = validate_registered_completed_observations(
            bundle, "secondary_qa"
        )
        secondary_ids = selection.get("secondary_qa_review_ids")
        if (
            not isinstance(secondary_ids, list)
            or len(secondary_ids) != 32
            or len(set(secondary_ids)) != 32
        ):
            raise G2PublicError("registered secondary QA subset identity drifted")
        primary_by_id = {
            row["review_id"]: row for row in primary_annotations
        }
        try:
            primary_subset = [primary_by_id[review_id] for review_id in secondary_ids]
        except KeyError as exc:
            raise G2PublicError("secondary QA references missing primary row") from exc
        secondary_annotations = secondary["annotations"]
        if [row["review_id"] for row in secondary_annotations] != secondary_ids:
            raise G2PublicError("secondary QA assignment order drifted")
        agreement = _agreement(primary_subset, secondary_annotations)
        bindings["secondary_registered_observations"] = {
            "path": str(secondary_registered_path),
            "sha256": sha256_file(secondary_registered_path),
        }
        blockers = ["a separate downstream training authorization decision"]
        if agreement["agreement_status"] == "review":
            blockers.insert(0, "independent review of preregistered agreement results")
        elif agreement["agreement_status"] == "stop":
            blockers.insert(0, "agreement stop decision prohibits downstream use")
        original_annotations = {
            "primary_subset": primary_subset,
            "secondary_qa": secondary_annotations,
        }
    else:
        agreement = {
            "agreement_status": "pending",
            "comparison": "pre_adjudication",
            "reason": "registered independent secondary QA is absent",
        }
        blockers = [
            "registered independent secondary QA observations for the exact 32-row assignment",
            "pre-adjudication agreement analysis",
            "a separate downstream training authorization decision",
        ]
        original_annotations = None
    report = {
        "schema": "har_g2_public_observation_evidence",
        "schema_version": 1,
        "path_name": "G2-Public",
        "immutable_source_bindings": bindings,
        "primary_descriptive_analysis": _describe_annotations(
            primary_annotations, private_by_id
        ),
        "agreement": agreement,
        "original_pre_adjudication_annotations": original_annotations,
        "annotator_independence_statement": (
            "Annotator string inequality is only a machine-verifiable guard; "
            "genuine independence is a procedural requirement established "
            "outside this file."
        ),
        "strict_cache_provenance_replay": _strict_oof_provenance(
            oof_manifest_path,
            expected_file_sha256=_expected_oof_file_sha256,
            expected_canonical_sha256=_expected_oof_canonical_sha256,
            expected_npz_sha256=_expected_oof_npz_sha256,
        ),
        "explicit_blockers": blockers,
        "protected_final_accessed": False,
        "training_authorized": False,
        "merger_training_justified": False,
        "training_command_emitted": False,
        "training_statement": "No training command is emitted by this evidence stage.",
    }
    if report_path is not None:
        report_path = Path(os.path.abspath(os.fspath(report_path)))
        private_dir = (bundle / "private").resolve()
        try:
            report_path.resolve(strict=False).relative_to(private_dir)
        except ValueError as exc:
            raise G2PublicError(
                "observation evidence report must be inside bundle/private"
            ) from exc
        if report_path.parent.is_symlink() or not report_path.parent.is_dir():
            raise G2PublicError("observation evidence report parent is missing or unsafe")
        _write_exclusive_file(
            report_path,
            canonical_json(report).encode(),
            "observation evidence report",
        )
        _fsync_directory(report_path.parent)
    return report


def _common_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sequence-index", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--oof-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    select = subparsers.add_parser("select", help="write the immutable selection")
    _common_source_arguments(select)
    select.add_argument("--output", type=Path, required=True)

    runtime = subparsers.add_parser(
        "check-runtime", help="fail closed unless media dependencies are discoverable"
    )
    runtime.add_argument("--ffmpeg")
    runtime.add_argument("--seven-zip")

    media = subparsers.add_parser(
        "fetch-render", help="fetch four official sources and render 80 clips"
    )
    _common_source_arguments(media)
    media.add_argument("--bundle", type=Path, required=True)
    media.add_argument("--source-dir", type=Path, required=True)
    media.add_argument("--ffmpeg")
    media.add_argument("--seven-zip")

    verify = subparsers.add_parser(
        "verify", help="replay all selection/media hashes and report readiness"
    )
    _common_source_arguments(verify)
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--report", type=Path)
    observations = subparsers.add_parser(
        "register-observations",
        help="validate and atomically register one completed public export",
    )
    observations.add_argument("--bundle", type=Path, required=True)
    observations.add_argument("--input", type=Path, required=True)
    observations.add_argument(
        "--role", choices=("primary", "secondary_qa"), required=True
    )
    analysis = subparsers.add_parser(
        "analyze-observations",
        help="replay registered observations and report descriptive agreement evidence",
    )
    analysis.add_argument("--bundle", type=Path, required=True)
    analysis.add_argument("--oof-manifest", type=Path, required=True)
    analysis.add_argument("--report", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.command == "select":
            result = generate_selection(
                args.sequence_index,
                args.classes,
                args.oof_manifest,
                args.config,
                args.output,
                repository_root=args.repository_root,
            )
            summary = {
                "output": str(args.output.resolve()),
                "rows": len(result["rows"]),
                "training_authorized": False,
                "merger_training_justified": False,
            }
        elif args.command == "check-runtime":
            summary = check_runtime(
                ffmpeg=args.ffmpeg, seven_zip=args.seven_zip
            )
        elif args.command == "fetch-render":
            validate_selection_bundle(
                args.bundle,
                args.sequence_index,
                args.classes,
                args.oof_manifest,
                args.config,
                repository_root=args.repository_root,
            )
            ffmpeg = discover_ffmpeg(args.ffmpeg)
            fetch_official_sources(
                args.bundle,
                args.source_dir,
                args.repository_root,
                ffmpeg,
                seven_zip=args.seven_zip,
            )
            result = render_selected_clips(
                args.bundle, args.source_dir, ffmpeg
            )
            summary = {
                "bundle": str(args.bundle.resolve()),
                "source_mp4s": len(result["sources"]),
                "rendered_clips": len(result["rows"]),
                "training_authorized": False,
                "merger_training_justified": False,
            }
        elif args.command == "verify":
            summary = verify_bundle(
                args.bundle,
                args.sequence_index,
                args.classes,
                args.oof_manifest,
                args.config,
                report_path=args.report,
                repository_root=args.repository_root,
            )
        elif args.command == "register-observations":
            role_dir = register_completed_observations(
                args.bundle, args.input, args.role
            )
            summary = {
                "registered": str(role_dir),
                "assignment_role": args.role,
                "training_authorized": False,
                "merger_training_justified": False,
            }
        else:
            summary = analyze_observations(
                args.bundle,
                args.oof_manifest,
                report_path=args.report,
            )
        print(canonical_json(summary), end="")
        if args.command == "verify" and not summary[
            "annotation_collection_authorized"
        ]:
            raise SystemExit(2)
    except G2PublicError as exc:
        raise SystemExit(f"G2-Public stopped: {exc}") from exc


if __name__ == "__main__":
    main()
