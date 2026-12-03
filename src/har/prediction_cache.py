"""Immutable, replayable prediction caches for post-hoc expert mergers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np


SCHEMA_NAME = "har_expert_prediction_cache"
SCHEMA_VERSION = 2

ROW_FIELDS = {
    "subject",
    "recording",
    "causal_update_ordinal",
    "window_position",
    "split",
    "fold",
    "sequence_id",
    "sequence_start",
    "sequence_stop",
    "label",
    "skeleton_raw_logits",
    "skeleton_calibrated_logits",
    "object_raw_logits",
    "object_calibrated_logits",
    "object_available",
    "object_fresh",
    "object_quality",
}

INFLUENCE_ROLES = {
    "gradient_fit_subjects",
    "checkpoint_selection_subjects",
    "calibration_subjects",
}


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prediction_cache(arrays: dict[str, np.ndarray], manifest: dict) -> None:
    """Fail closed unless all replay and out-of-subject provenance is present."""

    version = manifest.get("schema_version")
    if manifest.get("schema") != SCHEMA_NAME or version not in (1, SCHEMA_VERSION):
        raise ValueError("prediction cache schema identity is unsupported")
    required_fields = set(ROW_FIELDS)
    if version == 1:
        required_fields.remove("causal_update_ordinal")
        required_fields.add("timestamp")
        missing = required_fields - set(arrays)
        if missing:
            raise ValueError(f"prediction cache is missing fields: {sorted(missing)}")
    else:
        missing = required_fields - set(arrays)
        if missing:
            raise ValueError(f"prediction cache is missing fields: {sorted(missing)}")
    classes = manifest.get("class_names")
    training = manifest.get("expert_training_subjects_by_fold")
    influences = manifest.get("expert_influence_subjects_by_fold")
    sources = manifest.get("source_hashes")
    checkpoints = manifest.get("checkpoint_hashes")
    checkpoint_configs = manifest.get("checkpoint_config_hashes")
    protocol_evidence = manifest.get("expert_protocol_evidence_by_fold")
    if (
        not isinstance(classes, list)
        or not classes
        or (
            version == 1
            and (not isinstance(training, dict) or not training)
        )
        or (
            version == SCHEMA_VERSION
            and (not isinstance(influences, dict) or not influences)
        )
        or not isinstance(sources, dict)
        or not sources
        or not isinstance(checkpoints, dict)
        or set(checkpoints) != {"skeleton", "object"}
        or (
            version == SCHEMA_VERSION
            and (
                not isinstance(checkpoint_configs, dict)
                or set(checkpoint_configs)
                != {"skeleton_endpoint", "skeleton_temporal", "object"}
                or not isinstance(protocol_evidence, dict)
                or not protocol_evidence
            )
        )
    ):
        raise ValueError("prediction cache manifest lacks classes, provenance, or hashes")
    for group in (
        sources,
        checkpoints,
        *(() if version == 1 else (checkpoint_configs,)),
    ):
        if any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in group.values()
        ):
            raise ValueError("source and checkpoint hashes must be lowercase SHA-256")
    lengths = {name: len(np.asarray(value)) for name, value in arrays.items()}
    if len(set(lengths.values())) != 1 or not lengths:
        raise ValueError("prediction cache row fields do not align")
    count = next(iter(lengths.values()))
    for name in ("subject", "recording", "split", "fold"):
        values = np.asarray(arrays[name])
        if any(not str(value).strip() for value in values):
            raise ValueError(f"{name} identifiers must be nonblank")
    sequence_ids = np.asarray(arrays["sequence_id"])
    if any(not str(value).strip() for value in sequence_ids):
        raise ValueError("sequence identifiers must be nonblank")
    ordinal_name = "timestamp" if version == 1 else "causal_update_ordinal"
    for name in (
        "label",
        "window_position",
        "sequence_start",
        "sequence_stop",
        *(() if version == 1 else (ordinal_name,)),
    ):
        if not np.issubdtype(np.asarray(arrays[name]).dtype, np.integer):
            raise ValueError(f"{name} must contain integers")
    for name in ("object_available", "object_fresh"):
        if np.asarray(arrays[name]).dtype != np.dtype(bool):
            raise ValueError(f"{name} must contain booleans")
    for name in ("skeleton_raw_logits", "skeleton_calibrated_logits",
                 "object_raw_logits", "object_calibrated_logits"):
        value = np.asarray(arrays[name])
        if value.shape != (count, len(classes)) or not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite with shape (N,C)")
    for name in ((ordinal_name, "object_quality") if version == 1 else ("object_quality",)):
        if not np.isfinite(np.asarray(arrays[name])).all():
            raise ValueError(f"{name} must be finite")
    if np.any(np.asarray(arrays["object_quality"]) < 0) or np.any(
        np.asarray(arrays["object_quality"]) > 1
    ):
        raise ValueError("object quality must be in [0,1]")
    if np.any(np.asarray(arrays["label"]) < 0) or np.any(
        np.asarray(arrays["label"]) >= len(classes)
    ):
        raise ValueError("labels are outside the class map")
    starts, stops = np.asarray(arrays["sequence_start"]), np.asarray(arrays["sequence_stop"])
    positions = np.asarray(arrays["window_position"])
    if np.any(starts < 0) or np.any(stops <= starts) or np.any(
        (positions < starts) | (positions >= stops)
    ):
        raise ValueError("sequence boundaries or window positions are inconsistent")
    subjects = np.asarray(arrays["subject"]).astype(str)
    recordings = np.asarray(arrays["recording"]).astype(str)
    folds = np.asarray(arrays["fold"]).astype(str)
    ordinals = np.asarray(arrays[ordinal_name])
    for sequence_id in np.unique(sequence_ids):
        selected = sequence_ids == sequence_id
        if len(set(subjects[selected])) != 1 or len(set(recordings[selected])) != 1:
            raise ValueError("one sequence cannot span subjects or recordings")
        if np.any(np.diff(ordinals[selected]) <= 0):
            raise ValueError(f"{ordinal_name} must increase inside each sequence")
        if np.any(np.diff(positions[selected]) < 0):
            raise ValueError("window positions must be monotonic inside each sequence")
        if version == SCHEMA_VERSION:
            sequence_positions = positions[selected]
            sequence_ordinals = ordinals[selected]
            if not np.array_equal(
                sequence_positions,
                np.arange(sequence_positions[0], sequence_positions[0] + selected.sum()),
            ) or not np.array_equal(sequence_ordinals, np.arange(selected.sum())):
                raise ValueError("continuous rows or causal update ordinals are incomplete")
    for subject, fold in zip(subjects, folds):
        if version == SCHEMA_VERSION and fold != f"held_{subject}":
            raise ValueError("schema-v2 fold must name its held row subject")
        provenance = training.get(fold) if version == 1 else influences.get(fold)
        if not isinstance(provenance, dict) or set(provenance) != {"skeleton", "object"}:
            raise ValueError(f"fold {fold!r} has no expert influence provenance")
        for expert, expert_provenance in provenance.items():
            roles = (
                {"gradient_fit_subjects": expert_provenance}
                if version == 1
                else expert_provenance
            )
            if not isinstance(roles, dict) or set(roles) != (
                {"gradient_fit_subjects"} if version == 1 else INFLUENCE_ROLES
            ):
                raise ValueError(f"fold {fold!r} lacks complete {expert} influence roles")
            for role, influence_subjects in roles.items():
                if (
                    not isinstance(influence_subjects, list)
                    or any(not isinstance(value, str) or not value.strip()
                           for value in influence_subjects)
                    or len(set(influence_subjects)) != len(influence_subjects)
                ):
                    raise ValueError(
                        f"fold {fold!r} has blank or duplicate {expert} {role}"
                    )
                if role == "gradient_fit_subjects" and not influence_subjects:
                    raise ValueError(f"fold {fold!r} lacks {expert} gradient-fit subjects")
                if subject in influence_subjects:
                    raise ValueError(
                        f"within-subject leakage: subject {subject} appears in "
                        f"fold {fold} {expert} {role}"
                    )
        if version == SCHEMA_VERSION:
            evidence = protocol_evidence.get(fold)
            if (
                not isinstance(evidence, dict)
                or set(evidence) != {"skeleton", "object"}
            ):
                raise ValueError(f"fold {fold!r} lacks expert protocol evidence")
            for expert, expected_configs in (
                ("skeleton", {"endpoint", "temporal"}),
                ("object", {"rgb"}),
            ):
                item = evidence[expert]
                if (
                    not isinstance(item, dict)
                    or item.get("protocol_id")
                    != (
                        "inhard_subject_dev_v2"
                        if expert == "skeleton"
                        else None
                    )
                    or item.get("checkpoint_role") != "calibration"
                    or item.get("selection_used_for_training_or_checkpointing")
                    is not False
                    or item.get("protected_final_used") is not False
                    or set(item.get("config_evidence", {})) != expected_configs
                    or item.get("protocol_evidence_kind")
                    != (
                        "declared_clean_protocol"
                        if expert == "skeleton"
                        else "declared_subject_partition_and_exclusion_fields"
                    )
                ):
                    raise ValueError(
                        f"fold {fold!r} has incomplete {expert} protocol evidence"
                    )
                for config_name, config_hash in item["config_evidence"].items():
                    key = (
                        f"skeleton_{config_name}"
                        if expert == "skeleton"
                        else "object"
                    )
                    if checkpoint_configs.get(key) != config_hash:
                        raise ValueError(
                            f"fold {fold!r} {expert} config evidence hash drifted"
                        )
    if version == SCHEMA_VERSION:
        if (
            manifest.get("scientific_provenance_eligible") is not True
            or manifest.get("merger_training_justified") is not False
            or "scientific_training_eligible" in manifest
        ):
            raise ValueError(
                "schema-v2 requires scientific provenance eligibility and "
                "explicitly blocked merger training"
            )
        timing = manifest.get("timing")
        quality = manifest.get("object_quality")
        if timing != {
            "field": "causal_update_ordinal",
            "unit": "update",
            "derivation": "zero_based_position_within_complete_recording",
        }:
            raise ValueError("cache lacks the exact causal-update ordinal derivation")
        if quality != {
            "field": "object_quality",
            "derivation": "binary_conjunction_of_object_available_and_object_fresh",
            "independent_detector_score": False,
        }:
            raise ValueError("cache lacks the explicit deterministic quality derivation")
        expected_quality = (
            np.asarray(arrays["object_available"])
            & np.asarray(arrays["object_fresh"])
        ).astype(np.asarray(arrays["object_quality"]).dtype)
        if not np.array_equal(np.asarray(arrays["object_quality"]), expected_quality):
            raise ValueError("object quality does not match its manifested derivation")
    if manifest.get("protected_final_included") is not False:
        raise ValueError("protected-final caches are unavailable in the M0 contract")


def save_prediction_cache(path: Path, arrays: dict[str, np.ndarray], manifest: dict) -> dict:
    """Atomically save once; existing cache files are immutable."""

    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    if path.exists() or manifest_path.exists():
        raise FileExistsError("prediction caches are immutable; choose a new path")
    validate_prediction_cache(arrays, manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(arrays):
                payload = BytesIO()
                np.lib.format.write_array(
                    payload, np.asarray(arrays[name]), allow_pickle=False
                )
                info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                archive.writestr(info, payload.getvalue())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    complete = dict(manifest)
    complete["rows"] = len(next(iter(arrays.values())))
    complete["npz_sha256"] = sha256_file(path)
    complete["manifest_sha256"] = hashlib.sha256(_canonical_json(complete)).hexdigest()
    manifest_path.write_bytes(_canonical_json(complete))
    return complete


def load_prediction_cache(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if sha256_file(path) != manifest.get("npz_sha256"):
        raise ValueError("prediction cache payload hash mismatch")
    expected = manifest.get("manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != expected:
        raise ValueError("prediction cache manifest hash mismatch")
    with np.load(path, allow_pickle=False) as values:
        arrays = {name: np.asarray(values[name]) for name in values.files}
    validate_prediction_cache(arrays, manifest)
    if manifest.get("rows") != len(next(iter(arrays.values()))):
        raise ValueError("prediction cache row count mismatch")
    return arrays, manifest


def diagnose_legacy_cache(root: Path) -> dict:
    """Describe, without filling in, why a Phase16 cache is not an OOF cache."""

    root = Path(root)
    required = ("train.npz", "fusion_config.json", "sequence_index.json", "classes.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"legacy cache is missing {missing}")
    with np.load(root / "train.npz", allow_pickle=False) as values:
        fields = sorted(values.files)
        rows = len(values["y"])
    absent = sorted(ROW_FIELDS - set(fields))
    return {
        "adapter_version": 1,
        "source_format": "phase16_fusion_cache_v1",
        "status": "diagnostic_only",
        "rows": rows,
        "available_fields": fields,
        "absent_contract_fields": absent,
        "verified": {
            "payload_sha256": sha256_file(root / "train.npz"),
            "sequence_index_sha256": sha256_file(root / "sequence_index.json"),
            "class_map_sha256": sha256_file(root / "classes.json"),
        },
        "limitations": [
            "object expert logits are absent; rgb_features are embeddings, not predictions",
            "row-level fold and expert-training-subject provenance are absent",
            "raw versus calibrated expert logits are not both cached",
        ],
        "learned_training_eligible": False,
        "out_of_fold_claim_permitted": False,
    }
