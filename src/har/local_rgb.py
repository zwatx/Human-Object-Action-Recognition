"""Contracts for causal, spatially localized InHARD RGB caches."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

from .protocol import FINAL_SUBJECTS, protocol_contract, protocol_partitions


ARTIFACT_VERSION = 1
SOURCE_KIND = "causal_hand_adjacent_patch_grid"
SAMPLING_KIND = "ffmpeg_fps6_two_prior_slots_v1"
PATCH_SHAPE = (2, 3, 3, 768)
CLS_SHAPE = (2, 768)


def development_entries(sequence_index: dict) -> list[dict]:
    """Return train recordings in source order with their frozen protocol role."""

    partitions = protocol_partitions(sequence_index)
    role_by_recording = {
        sequence["recording"]: role
        for role in ("fit", "calibration", "selection")
        for sequence in partitions[role]["sequences"]
    }
    entries = []
    for sequence in sequence_index["splits"]["train"]:
        recording = sequence["recording"]
        role = role_by_recording.get(recording)
        if role is None or recording[:3] in FINAL_SUBJECTS:
            raise ValueError("train sequence is outside the development protocol")
        entries.append({**sequence, "role": role})
    if len(entries) != 29 or sum(int(row["stop"]) - int(row["start"]) for row in entries) != 23603:
        raise ValueError("development RGB contract requires 29 recordings / 23,603 updates")
    return entries


def select_entries(entries, requested=None):
    lookup = {row["recording"]: row for row in entries}
    if requested is None:
        return list(entries)
    if len(requested) != len(set(requested)):
        raise ValueError("requested recordings contain duplicates")
    forbidden = [name for name in requested if name[:3] in FINAL_SUBJECTS]
    unknown = [name for name in requested if name not in lookup]
    if forbidden or unknown:
        raise ValueError(
            f"requested recordings violate development scope: "
            f"final={sorted(forbidden)} unknown={sorted(unknown)}"
        )
    return [lookup[name] for name in requested]


def canonical_array_digest(value) -> str:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise ValueError("object arrays cannot be canonically hashed")
    dtype = array.dtype
    if dtype.byteorder == ">" or (dtype.byteorder == "=" and not np.little_endian):
        dtype = dtype.newbyteorder("<")
        array = array.astype(dtype, copy=False)
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(b"har-array-v1\0")
    digest.update(array.dtype.str.encode("ascii") + b"\0")
    digest.update(struct.pack("<I", array.ndim))
    digest.update(struct.pack(f"<{array.ndim}Q", *array.shape))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def array_manifest(arrays: dict[str, np.ndarray]) -> dict:
    digests = {name: canonical_array_digest(value) for name, value in sorted(arrays.items())}
    encoded = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
    return {"arrays": digests, "sha256": hashlib.sha256(encoded).hexdigest()}


def validate_arrays(arrays: dict, updates: int):
    expected = {
        "ends": ((updates,), np.dtype("int64")),
        "update_rgb_times": ((updates,), np.dtype("float64")),
        "frame_slot_times": ((updates, 2), np.dtype("float64")),
        "frame_time_upper_bounds": ((updates, 2), np.dtype("float64")),
        "frame_indices": ((updates, 2), np.dtype("int64")),
        "frame_cls": ((updates, *CLS_SHAPE), np.dtype("float16")),
        "patch_grid": ((updates, *PATCH_SHAPE), np.dtype("float16")),
        "crop_center_norm": ((updates, 2, 2), np.dtype("float32")),
        "crop_center_delta_norm": ((updates, 2, 2), np.dtype("float32")),
        "crop_source": ((updates, 2), np.dtype("uint8")),
        "localization_valid": ((updates, 2), np.dtype("bool")),
        "available": ((updates, 2), np.dtype("bool")),
        "eof": ((updates,), np.dtype("bool")),
        "decode_unavailable": ((updates,), np.dtype("bool")),
    }
    missing = set(expected) - set(arrays)
    if missing:
        raise ValueError(f"localized RGB cache is missing arrays {sorted(missing)}")
    for name, (shape, dtype) in expected.items():
        value = np.asarray(arrays[name])
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(
                f"{name} must have shape {shape} and dtype {dtype}, got "
                f"{value.shape} / {value.dtype}"
            )
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"{name} contains NaN or infinity")
    if len(arrays["ends"]) > 1 and not np.all(np.diff(arrays["ends"]) > 0):
        raise ValueError("ends must be strictly increasing")
    if len(arrays["update_rgb_times"]) > 1 and not np.all(
        np.diff(arrays["update_rgb_times"]) > 0
    ):
        raise ValueError("update_rgb_times must be strictly increasing")
    if not np.array_equal(arrays["available"][:, 0], arrays["available"][:, 1]):
        raise ValueError("the two causal frame slots must be jointly available")
    if not np.array_equal(arrays["crop_source"][:, 0], arrays["crop_source"][:, 1]):
        raise ValueError("the two causal frame slots must share a crop source")
    if np.any(arrays["frame_time_upper_bounds"] > arrays["update_rgb_times"][:, None] + 1e-9):
        raise ValueError("a localized RGB frame can occur after its update")
    if np.any(arrays["frame_slot_times"] > arrays["frame_time_upper_bounds"] + 1e-9):
        raise ValueError("frame slot times must not exceed their upper bounds")
    frame_durations = arrays["frame_time_upper_bounds"] - arrays["frame_slot_times"]
    if np.any(
        np.abs(frame_durations[arrays["available"]] - 1 / 6) > 1e-9
    ):
        raise ValueError("available frame timestamps must match the registered 6 Hz cadence")
    if np.any(np.diff(arrays["frame_slot_times"], axis=1) < -1e-9):
        raise ValueError("causal frame slots must be ordered oldest to newest")
    if not np.isin(arrays["crop_source"], (0, 1, 2, 3)).all():
        raise ValueError("crop_source contains an unknown status")
    if not np.array_equal(arrays["localization_valid"], arrays["crop_source"] == 1):
        raise ValueError("localization_valid disagrees with crop_source")
    if np.any((arrays["crop_center_norm"] < 0) | (arrays["crop_center_norm"] > 1)):
        raise ValueError("normalized crop centers must stay in [0, 1]")
    available = arrays["available"]
    unavailable = ~available
    if np.any(arrays["crop_source"][available] == 0):
        raise ValueError("available frames must identify a crop source")
    if np.any(arrays["frame_indices"][available] < 0):
        raise ValueError("available frames must identify a decoded frame")
    if np.any(arrays["crop_source"][unavailable] != 0):
        raise ValueError("unavailable frames must use crop-source zero")
    if np.any(arrays["frame_indices"][unavailable] != -1):
        raise ValueError("unavailable frames must use frame-index -1")
    if np.any(arrays["frame_slot_times"][unavailable] != 0) or np.any(
        arrays["frame_time_upper_bounds"][unavailable] != 0
    ):
        raise ValueError("unavailable frames must use zero time sentinels")
    unavailable_updates = ~available[:, 0]
    if np.any(unavailable_updates & ~(arrays["eof"] | arrays["decode_unavailable"])):
        raise ValueError("unavailable updates must identify EOF or decode failure")
    if np.any((arrays["eof"] | arrays["decode_unavailable"]) & available[:, 0]):
        raise ValueError("EOF or decode-failed updates cannot contain frames")
    for name in ("frame_cls", "patch_grid", "crop_center_norm", "crop_center_delta_norm"):
        if np.any(np.asarray(arrays[name])[unavailable] != 0):
            raise ValueError(f"{name} must use zero sentinels for unavailable frames")
    for update in np.nonzero(available[:, 0])[0]:
        if not np.array_equal(
            arrays["crop_center_norm"][update, 0],
            arrays["crop_center_norm"][update, 1],
        ):
            raise ValueError("causal frame slots must share the applied crop center")
        if not np.array_equal(
            arrays["crop_center_delta_norm"][update, 0],
            arrays["crop_center_delta_norm"][update, 1],
        ):
            raise ValueError("causal frame slots must share the crop-center delta")
    previous = None
    for update in np.nonzero(available[:, 0])[0]:
        center = arrays["crop_center_norm"][update, 0]
        expected_delta = np.zeros(2, dtype=np.float32) if previous is None else center - previous
        if not np.allclose(
            arrays["crop_center_delta_norm"][update, 0],
            expected_delta,
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError("crop-center deltas do not reproduce applied centers")
        previous = center


def write_artifact(path: Path, arrays: dict, sidecar: dict):
    path = Path(path)
    validate_arrays(arrays, len(arrays["ends"]))
    manifest = array_manifest(arrays)
    sidecar = {**sidecar, "array_manifest": manifest}
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".json")
    tmp_npz = path.with_suffix(".npz.tmp")
    tmp_json = json_path.with_suffix(".json.tmp")
    try:
        with tmp_npz.open("wb") as handle:
            np.savez_compressed(
                handle,
                artifact_version=np.int64(ARTIFACT_VERSION),
                source_kind=SOURCE_KIND,
                sampling_kind=SAMPLING_KIND,
                **arrays,
            )
        tmp_json.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_npz, path)
        os.replace(tmp_json, json_path)
    finally:
        tmp_npz.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)
    return sidecar


def load_validated_artifact(path: Path, expected: dict):
    path = Path(path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as values:
        if int(np.asarray(values["artifact_version"]).item()) != ARTIFACT_VERSION:
            raise ValueError("localized RGB artifact version drifted")
        if str(np.asarray(values["source_kind"]).item()) != SOURCE_KIND:
            raise ValueError("localized RGB source kind drifted")
        if str(np.asarray(values["sampling_kind"]).item()) != SAMPLING_KIND:
            raise ValueError("localized RGB sampling kind drifted")
        arrays = {
            name: np.asarray(values[name])
            for name in values.files
            if name not in {"artifact_version", "source_kind", "sampling_kind"}
        }
    expected_ends = np.asarray(expected["ends"], dtype=np.int64)
    expected_times = np.asarray(expected["update_rgb_times"], dtype=np.float64)
    validate_arrays(arrays, len(expected_ends))
    if not np.array_equal(arrays["ends"], expected_ends):
        raise ValueError("localized RGB update ends drifted")
    if not np.array_equal(arrays["update_rgb_times"], expected_times):
        raise ValueError("localized RGB update times drifted")
    for name in ("recording", "role", "sequence_slice", "encoder", "source"):
        if sidecar.get(name) != expected[name]:
            raise ValueError(f"localized RGB {name} contract drifted")
    if sidecar.get("array_manifest") != array_manifest(arrays):
        raise ValueError("localized RGB array manifest drifted")
    available = np.all(arrays["available"], axis=1)
    fresh = np.all(arrays["localization_valid"], axis=1)
    fallback = available & ~fresh
    expected_qc = {
        "available_updates": int(available.sum()),
        "availability_rate": float(available.mean()),
        "fresh_localization_updates": int(fresh.sum()),
        "fresh_localization_rate": float(fresh.mean()),
        "fallback_or_reuse_updates": int(fallback.sum()),
        "fallback_or_reuse_rate": float(fallback.mean()),
        "eof_updates": int(arrays["eof"].sum()),
        "decode_unavailable_updates": int(arrays["decode_unavailable"].sum()),
    }
    qc = sidecar.get("qc", {})
    for name, value in expected_qc.items():
        if name not in qc or not np.isclose(qc[name], value, rtol=0, atol=1e-12):
            raise ValueError(f"localized RGB QC field drifted: {name}")
    prefix = sidecar.get("prefix_check", {})
    required_prefix = {
        "metadata_equal",
        "crop_pixels_equal",
        "cls_min_cosine",
        "patch_grid_min_cosine",
        "threshold",
        "passed",
    }
    if not required_prefix.issubset(prefix):
        raise ValueError("localized RGB prefix-check evidence is incomplete")
    threshold = float(prefix["threshold"])
    cosine = min(
        float(prefix["cls_min_cosine"]),
        float(prefix["patch_grid_min_cosine"]),
    )
    if (
        not np.isfinite([threshold, cosine]).all()
        or threshold != 0.99999
        or not bool(prefix["metadata_equal"])
        or not bool(prefix["crop_pixels_equal"])
        or cosine < threshold
        or not bool(prefix["passed"])
    ):
        raise ValueError("localized RGB prefix-check evidence failed")
    return arrays, sidecar


def cache_config(sequence_index, source_index_sha256, encoder_provenance):
    return {
        "artifact_version": ARTIFACT_VERSION,
        "source_kind": SOURCE_KIND,
        "sampling_kind": SAMPLING_KIND,
        "protocol": protocol_contract(sequence_index),
        "source_sequence_index_sha256": source_index_sha256,
        "encoder": encoder_provenance,
        "final_split_cached": False,
        "protected_final_arrays_opened": False,
        "protected_final_media_opened": False,
    }
