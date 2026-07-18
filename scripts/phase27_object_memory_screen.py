#!/usr/bin/env python3
"""Run the Phase 27 calibration-only existing-evidence object-memory screen."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.evidence import atomic_write_json, sha256_file
from har.local_rgb_expert import CONTEXT_UPDATES, causal_context_indices
from har.structured_contract import load_contract
from har.structured_reporting import structured_component_metrics
from phase18_train_temporal_rgb import ContextRGB


ARTIFACT_VERSION = 1
EXPERIMENT = "phase27_object_memory_existing_evidence_screen"
CALIBRATION_SUBJECTS = ("P13", "P14")
CALIBRATION_RECORDINGS = ("P13_R02", "P14_R01", "P14_R02")
PROTECTED_FINAL_SUBJECTS = ("P02", "P05", "P06", "P07")
SELECTION_SUBJECTS = ("P15", "P16")
VERB_FAMILIES = {
    "take": (2, 6, 8, 11),
    "put_down": (3, 7, 9, 12),
}
CLASS_TO_FAMILY = {
    class_id: family
    for family, class_ids in VERB_FAMILIES.items()
    for class_id in class_ids
}
CONTROL_SEED = 270027
CALIBRATION_KEYS = {
    "artifact_version",
    "features",
    "class_probabilities",
    "boundary_probabilities",
    "decoded_class_ids",
    "decoded_age_seconds",
    "target_progress",
    "target_remaining_seconds",
    "active_mask",
    "completion_targets",
    "target_class_ids",
    "boundary_targets",
    "update_frames",
    "sequence_starts",
    "sequence_stops",
    "sequence_recordings",
    "background_id",
}


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii") + b"\0")
    digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _recording_rows(starts, stops, recordings, length):
    starts = np.asarray(starts, dtype=np.int64)
    stops = np.asarray(stops, dtype=np.int64)
    recordings = np.asarray(recordings)
    if (
        starts.shape != (3,)
        or stops.shape != (3,)
        or recordings.tolist() != list(CALIBRATION_RECORDINGS)
        or starts.tolist() != [0, 912, 1561]
        or stops.tolist() != [912, 1561, 2090]
        or int(stops[-1]) != length
    ):
        raise ValueError("Phase 27 requires the exact P13/P14 calibration rows")
    return [
        {
            "recording": str(recording),
            "start": int(start),
            "stop": int(stop),
        }
        for recording, start, stop in zip(recordings, starts, stops)
    ]


def load_phase25_calibration(path: Path, config_path: Path, index_path: Path) -> dict:
    """Load only the Phase 25 calibration artifact and validate its role boundary."""

    config = json.loads(config_path.read_text())
    index = json.loads(index_path.read_text())
    if (
        config.get("artifact_version") != 1
        or config.get("experiment") != "phase25_causal_action_progress"
        or config.get("cached_roles") != ["fit", "calibration"]
        or config.get("excluded_roles") != ["selection", "final"]
        or config.get("calibration_subjects") != list(CALIBRATION_SUBJECTS)
        or set(config.get("excluded_subjects", []))
        != set(SELECTION_SUBJECTS + PROTECTED_FINAL_SUBJECTS)
    ):
        raise ValueError("Phase 25 calibration role contract drifted")
    calibration_index = index.get("roles", {}).get("calibration")
    if not isinstance(calibration_index, list) or [
        row.get("recording") for row in calibration_index
    ] != list(CALIBRATION_RECORDINGS):
        raise ValueError("Phase 25 calibration sequence index drifted")
    if any(
        row.get("role") != "calibration"
        or row.get("subject") not in CALIBRATION_SUBJECTS
        for row in calibration_index
    ):
        raise ValueError("Phase 25 sequence index includes a non-calibration role")

    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != CALIBRATION_KEYS:
            raise ValueError("Phase 25 calibration array schema drifted")
        arrays = {name: np.asarray(values[name]).copy() for name in values.files}
    if int(arrays["artifact_version"].item()) != 1:
        raise ValueError("Phase 25 calibration artifact version drifted")
    length = 2090
    expected_shapes = {
        "class_probabilities": (length, 14),
        "boundary_probabilities": (length,),
        "decoded_class_ids": (length,),
        "target_class_ids": (length,),
        "boundary_targets": (length,),
        "update_frames": (length,),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("Phase 25 calibration arrays do not align")
    if int(arrays["background_id"].item()) != 13:
        raise ValueError("Phase 25 background class drifted")
    if not np.isfinite(arrays["boundary_probabilities"]).all():
        raise ValueError("Phase 25 boundary probabilities are not finite")
    sequences = _recording_rows(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
        length,
    )
    for expected, observed in zip(calibration_index, sequences):
        if (
            int(expected.get("start", -1)) != observed["start"]
            or int(expected.get("stop", -1)) != observed["stop"]
        ):
            raise ValueError("Phase 25 calibration slices drifted")
    arrays["sequences"] = sequences
    arrays["protocol"] = config["protocol"]
    arrays["source_sequence_index_sha256"] = config[
        "source_sequence_index_sha256"
    ]
    return arrays


def load_calibration_rgb(
    root: Path,
    sequences: list[dict],
    update_frames: np.ndarray,
    source_sequence_index_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Open exactly the three registered calibration RGB feature artifacts."""

    features, availability = [], []
    provenance = {}
    for sequence in sequences:
        recording = sequence["recording"]
        if recording not in CALIBRATION_RECORDINGS:
            raise ValueError("Phase 27 refuses non-calibration RGB artifacts")
        path = root / f"{recording}.npz"
        sidecar_path = root / f"{recording}.json"
        sidecar = json.loads(sidecar_path.read_text())
        start, stop = sequence["start"], sequence["stop"]
        if (
            sidecar.get("artifact_version") != 1
            or sidecar.get("recording") != recording
            or sidecar.get("role") != "calibration"
            or sidecar.get("causal") is not True
            or sidecar.get("updates") != stop - start
            or sidecar.get("prefix_check", {}).get("passed") is not True
            or sidecar.get("source", {}).get("sequence_index_sha256")
            != source_sequence_index_sha256
        ):
            raise ValueError(f"{recording}: localized RGB provenance drifted")
        with np.load(path, allow_pickle=False) as values:
            frame_cls = np.asarray(values["frame_cls"])
            available = np.asarray(values["available"])
            ends = np.asarray(values["ends"])
            update_times = np.asarray(values["update_rgb_times"])
            upper_bounds = np.asarray(values["frame_time_upper_bounds"])
        rows = stop - start
        if (
            frame_cls.shape != (rows, 2, 768)
            or available.shape != (rows, 2)
            or ends.shape != (rows,)
            or update_times.shape != (rows,)
            or upper_bounds.shape != (rows, 2)
            or not np.isfinite(frame_cls).all()
            or not np.array_equal(ends, update_frames[start:stop])
            or np.any(upper_bounds > update_times[:, None] + 1e-9)
        ):
            raise ValueError(f"{recording}: localized RGB arrays drifted")
        features.append(frame_cls.reshape(rows, 1536).astype(np.float32))
        availability.append(available.all(axis=1))
        provenance[recording] = {
            "artifact_sha256": sha256_file(path),
            "sidecar_sha256": sha256_file(sidecar_path),
            "updates": rows,
        }
    return np.concatenate(features), np.concatenate(availability), provenance


def infer_ordered_posteriors(
    features: np.ndarray,
    sequences: list[dict],
    run: Path,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, dict]:
    """Apply the frozen Phase 21 ordered-CLS expert without scoring selection."""

    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    checkpoint_path = run / "best.pt"
    normalization_path = run / "normalization.npz"
    role = config.get("n3_role_contract", {})
    if (
        config.get("artifact_version") != 1
        or config.get("experiment") != "phase21_isolated_local_rgb"
        or config.get("arm") != "ordered_cls"
        or config.get("seed") != 0
        or config.get("feature_dim") != 1536
        or config.get("context_updates") != CONTEXT_UPDATES
        or config.get("hidden_dim") != 128
        or config.get("dropout") != 0.2
        or config.get("transform_contract")
        != "two_full_cls_tokens_oldest_to_newest_v1"
        or role.get("checkpoint_role") != "calibration"
        or role.get("checkpoint_subjects") != list(CALIBRATION_SUBJECTS)
        or role.get("protected_final_arrays_opened") is not False
        or config.get("best_checkpoint_sha256") != sha256_file(checkpoint_path)
        or config.get("normalization_sha256") != sha256_file(normalization_path)
    ):
        raise ValueError("Phase 21 ordered-CLS run contract drifted")
    with np.load(normalization_path, allow_pickle=False) as values:
        if set(values.files) != {"mean", "std"}:
            raise ValueError("Phase 21 normalization schema drifted")
        mean = np.asarray(values["mean"], dtype=np.float32)
        std = np.asarray(values["std"], dtype=np.float32)
    if (
        features.ndim != 2
        or features.shape[1] != 1536
        or mean.shape != (1536,)
        or std.shape != (1536,)
        or np.any(std <= 0)
    ):
        raise ValueError("Phase 21 ordered-CLS normalization is incompatible")
    normalized = ((features - mean) / std).astype(np.float32, copy=False)
    contexts = causal_context_indices(sequences, len(normalized))
    model = ContextRGB(1536, 14, hidden_dim=128, dropout=0.2).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(normalized), batch_size):
            source = contexts[start : start + batch_size]
            batch = np.zeros((len(source), CONTEXT_UPDATES, 1536), dtype=np.float32)
            valid = source >= 0
            batch[valid] = normalized[source[valid]]
            logits, _ = model(torch.from_numpy(batch).to(device))
            outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(outputs).astype(np.float32, copy=False)
    if probabilities.shape != (2090, 14) or not np.isfinite(probabilities).all():
        raise ValueError("Phase 27 RGB posteriors do not align")
    return probabilities, {
        "source_run": run.as_posix(),
        "config_sha256": sha256_file(config_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": sha256_file(normalization_path),
        "arm": "ordered_cls",
        "seed": 0,
        "feature_contract": "two_full_cls_tokens_oldest_to_newest_v1",
    }


def _segment_slices(decoded: np.ndarray, sequences: list[dict]):
    decoded = np.asarray(decoded, dtype=np.int64)
    for sequence in sequences:
        start, stop = sequence["start"], sequence["stop"]
        cursor = start
        while cursor < stop:
            end = cursor + 1
            while end < stop and decoded[end] == decoded[cursor]:
                end += 1
            yield sequence["recording"], cursor, end
            cursor = end

