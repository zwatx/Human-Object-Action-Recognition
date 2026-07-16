"""Deterministic feature and context contracts for the Phase 21 RGB expert."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .local_rgb import development_entries, load_validated_artifact
from .protocol import FINAL_SUBJECTS, protocol_contract
from .stream_audit import sha256_file


CONTEXT_UPDATES = 13
PROJECTION_DIM = 32
CONTROL_SEED = 210321
PROJECTION_ALGORITHM = "shake256-box-muller-v1"
PROJECTION_SHA256 = "2f8d297c6fdb0acb8cb4cda9aba540d95cf757118d1b6065792b795be550be10"
TRANSFORM_CONTRACT = {
    "ordered_cls": "two_full_cls_tokens_oldest_to_newest_v1",
    "ordered_grid_position": "two_3x3_projected_grids_plus_applied_center_v1",
    "history_shuffle": "fixed_endpoint_preserving_history_permutation_v1",
    "relative_cell_permutation": "fixed_per_recording_nine_cell_permutation_v1",
    "absolute_center_shuffle": "fixed_within_recording_center_permutation_v1",
}
ARMS = (
    "ordered_cls",
    "ordered_grid_position",
    "history_shuffle",
    "relative_cell_permutation",
    "absolute_center_shuffle",
)


@dataclass(frozen=True)
class LocalRGBRecording:
    recording: str
    role: str
    start: int
    stop: int
    arrays: dict[str, np.ndarray]
    provenance: dict


@dataclass(frozen=True)
class LocalRGBDatasetData:
    sequence_index: dict
    sequences: tuple[dict, ...]
    labels: np.ndarray
    boundaries: np.ndarray
    availability: np.ndarray
    recordings: tuple[LocalRGBRecording, ...]
    provenance: dict


def _gaussian_projection() -> np.ndarray:
    """Generate a platform-stable Gaussian map from a registered SHAKE stream."""

    count = 768 * PROJECTION_DIM
    pairs = (count + 1) // 2
    raw = hashlib.shake_256(
        f"har-phase21-rgb-projection\0{CONTROL_SEED}".encode("ascii")
    ).digest(pairs * 16)
    integers = np.frombuffer(raw, dtype="<u8")
    uniform = ((integers >> 11).astype(np.float64) + 0.5) / float(1 << 53)
    radius = np.sqrt(-2.0 * np.log(uniform[0::2]))
    angle = 2.0 * np.pi * uniform[1::2]
    normal = np.empty(pairs * 2, dtype=np.float64)
    normal[0::2] = radius * np.cos(angle)
    normal[1::2] = radius * np.sin(angle)
    return (
        normal[:count].reshape(768, PROJECTION_DIM) / np.sqrt(PROJECTION_DIM)
    ).astype(np.float32)


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii") + b"\0")
    digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def fixed_projection() -> np.ndarray:
    projection = _gaussian_projection()
    digest = _array_sha256(projection)
    if digest != PROJECTION_SHA256:
        raise RuntimeError("registered Phase 21 RGB projection drifted")
    projection.setflags(write=False)
    return projection


def projection_provenance() -> dict:
    projection = fixed_projection()
    return {
        "algorithm": PROJECTION_ALGORITHM,
        "control_seed": CONTROL_SEED,
        "input_dim": 768,
        "output_dim": PROJECTION_DIM,
        "sha256": _array_sha256(projection),
    }


def input_hashes(local_rgb: Path | str, embeddings: Path | str) -> dict:
    """Bind the exact localized features and target artifacts used by a run."""

    local_rgb, embeddings = Path(local_rgb), Path(embeddings)
    localized = {}
    for path in sorted(local_rgb.glob("*.npz")):
        localized[path.stem] = {
            "artifact_sha256": sha256_file(path),
            "sidecar_sha256": sha256_file(path.with_suffix(".json")),
        }
    return {
        "cache_config_sha256": sha256_file(local_rgb / "cache_config.json"),
        "embedding_config_sha256": sha256_file(embeddings / "embedding_config.json"),
        "sequence_index_sha256": sha256_file(embeddings / "sequence_index.json"),
        "train_labels_sha256": sha256_file(embeddings / "train.npz"),
        "classes_sha256": sha256_file(embeddings / "classes.json"),
        "localized_recordings": localized,
    }


def _seed(*parts: object) -> int:
    value = "\0".join((str(CONTROL_SEED), *(str(part) for part in parts)))
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "little")


def causal_context_indices(
    sequences: tuple[dict, ...] | list[dict],
    length: int,
    *,
    shuffle_history: bool = False,
) -> np.ndarray:
    """Return right-aligned causal contexts that reset at recording boundaries."""

    contexts = np.full((length, CONTEXT_UPDATES), -1, dtype=np.int64)
    cursor = 0
    for sequence in sequences:
        recording = str(sequence["recording"])
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start != cursor or stop <= start or stop > length:
            raise ValueError("recording slices must contiguously cover all feature rows")
        for current in range(start, stop):
            history = np.arange(max(start, current - CONTEXT_UPDATES + 1), current)
            if shuffle_history and len(history) > 1:
                history = np.random.default_rng(
                    _seed("history", recording, current - start)
                ).permutation(history)
            context = np.concatenate((history, np.asarray([current], dtype=np.int64)))
            contexts[current, -len(context) :] = context
        cursor = stop
    if cursor != length:
        raise ValueError("recording slices must cover every feature row")
    return contexts


def _validate_development_contract(
    local_config: dict,
    embedding_config: dict,
    sequence_index: dict,
    sequence_index_path: Path,
) -> tuple[dict, list[dict]]:
    expected_protocol = protocol_contract(sequence_index)
    sequence_hash = sha256_file(sequence_index_path)
    if embedding_config.get("protocol") != expected_protocol:
        raise ValueError("Phase 18 labels do not satisfy the frozen protocol")
    if embedding_config.get("sequence_index_sha256") != sequence_hash:
        raise ValueError("Phase 18 label sequence index drifted")
    if embedding_config.get("final_split_cached") is not False or any(
        embedding_config.get(name) is True
        for name in ("protected_final_arrays_opened", "protected_final_media_opened")
    ):
        raise ValueError("Phase 18 label source includes protected-final data")
    if (
        local_config.get("protocol") != expected_protocol
        or local_config.get("source_sequence_index_sha256") != sequence_hash
        or local_config.get("final_split_cached") is not False
        or local_config.get("protected_final_arrays_opened") is not False
        or local_config.get("protected_final_media_opened") is not False
        or not isinstance(local_config.get("encoder"), dict)
    ):
        raise ValueError("localized RGB cache violates the development-only contract")
    entries = development_entries(sequence_index)
    expected_recordings = [row["recording"] for row in entries]
    if local_config.get("cached_recordings") != expected_recordings:
        raise ValueError("localized RGB recording order or coverage drifted")
    return expected_protocol, entries


def _load_projected_recording(
    path: Path,
    entry: dict,
    local_config: dict,
    sequence_hash: str,
    projection: np.ndarray,
) -> LocalRGBRecording:
    sidecar = json.loads(path.with_suffix(".json").read_text())
    recording = str(entry["recording"])
    if (
        recording[:3] in FINAL_SUBJECTS
        or str(sidecar.get("recording", ""))[:3] in FINAL_SUBJECTS
    ):
        raise ValueError("protected-final RGB artifact was requested")
    source = sidecar.get("source")
    if not isinstance(source, dict) or source.get("sequence_index_sha256") != sequence_hash:
        raise ValueError(f"localized RGB source index drifted for {recording}")
    with np.load(path, allow_pickle=False) as values:
        ends = np.asarray(values["ends"])
        update_times = np.asarray(values["update_rgb_times"])
    expected = {
        "ends": ends,
        "update_rgb_times": update_times,
        "recording": recording,
        "role": entry["role"],
        "sequence_slice": [int(entry["start"]), int(entry["stop"])],
        "encoder": local_config["encoder"],
        "source": source,
    }
    arrays, sidecar = load_validated_artifact(path, expected)
    updates = int(entry["stop"]) - int(entry["start"])
    if len(arrays["ends"]) != updates:
        raise ValueError(f"localized RGB rows do not align for {recording}")
    projected_cls = np.einsum(
        "ufi,ij->ufj", arrays["frame_cls"].astype(np.float32), projection,
        optimize=True,
    ).astype(np.float32, copy=False)
    projected_grid = np.einsum(
        "ufrci,ij->ufrcj", arrays["patch_grid"].astype(np.float32), projection,
        optimize=True,
    ).astype(np.float32, copy=False)
    compressed = {
        "frame_cls": arrays["frame_cls"].copy(),
        "projected_cls": projected_cls,
        "projected_grid": projected_grid,
        "center": arrays["crop_center_norm"][:, 0].copy(),
        "center_delta": arrays["crop_center_delta_norm"][:, 0].copy(),
        "availability": np.all(arrays["available"], axis=1),
        "ends": arrays["ends"].copy(),
        "update_rgb_times": arrays["update_rgb_times"].copy(),
    }
    return LocalRGBRecording(
        recording=recording,
        role=str(entry["role"]),
        start=int(entry["start"]),
        stop=int(entry["stop"]),
        arrays=compressed,
        provenance={
            "artifact_manifest": sidecar["array_manifest"],
            "source": sidecar["source"],
            "prefix_check": sidecar["prefix_check"],
        },
    )


def load_local_rgb_dataset(
    local_rgb_dir: Path | str,
    embedding_dir: Path | str,
) -> LocalRGBDatasetData:
    """Strictly align all development RGB artifacts with Phase 18 targets."""

    local_rgb_dir, embedding_dir = Path(local_rgb_dir), Path(embedding_dir)
    local_config = json.loads((local_rgb_dir / "cache_config.json").read_text())
    embedding_config = json.loads((embedding_dir / "embedding_config.json").read_text())
    sequence_index_path = embedding_dir / "sequence_index.json"
    sequence_index = json.loads(sequence_index_path.read_text())
    expected_protocol, entries = _validate_development_contract(
        local_config, embedding_config, sequence_index, sequence_index_path
    )
    expected_names = {f"{row['recording']}.npz" for row in entries}
    actual_names = {path.name for path in local_rgb_dir.glob("*.npz")}
    if actual_names != expected_names:
        unexpected_final = sorted(
            name for name in actual_names - expected_names if name[:3] in FINAL_SUBJECTS
        )
        raise ValueError(
            "localized RGB artifact set drifted"
            + (f"; protected-final={unexpected_final}" if unexpected_final else "")
        )

    target_path = embedding_dir / "train.npz"
    with np.load(target_path, allow_pickle=False) as values:
        version = int(np.asarray(values["artifact_version"]).item())
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    rows = int(entries[-1]["stop"]) if entries else 0
    if (
        version != 1
        or embeddings.shape != (rows, 256)
        or embeddings.dtype != np.float32
        or not np.isfinite(embeddings).all()
        or labels.shape != (rows,)
        or labels.dtype != np.int64
        or np.any((labels < 0) | (labels >= 14))
        or boundaries.shape != (rows,)
        or boundaries.dtype != np.float32
        or not np.isfinite(boundaries).all()
        or not np.isin(boundaries, (0.0, 1.0)).all()
    ):
        raise ValueError("Phase 18 target arrays do not align with the sequence index")

    projection = fixed_projection()
    sequence_hash = sha256_file(sequence_index_path)
    recordings = tuple(
        _load_projected_recording(
            local_rgb_dir / f"{entry['recording']}.npz",
            entry,
            local_config,
            sequence_hash,
            projection,
        )
        for entry in entries
    )
    availability = np.concatenate(
        [recording.arrays["availability"] for recording in recordings]
    )
    if availability.shape != (rows,):
        raise ValueError("localized RGB availability does not align with targets")
    return LocalRGBDatasetData(
        sequence_index=sequence_index,
        sequences=tuple(sequence_index["splits"]["train"]),
        labels=labels.copy(),
        boundaries=boundaries.copy(),
        availability=availability,
        recordings=recordings,
        provenance={
            "protocol": expected_protocol,
            "sequence_index_sha256": sequence_hash,
            "projection": projection_provenance(),
            "transforms": TRANSFORM_CONTRACT,
            "target_artifact_sha256": sha256_file(target_path),
            "final_split_cached": False,
            "protected_final_arrays_opened": False,
        },
    )


def _concatenate(dataset: LocalRGBDatasetData, name: str) -> np.ndarray:
    return np.concatenate([recording.arrays[name] for recording in dataset.recordings])


def shuffled_centers_with_deltas(
    dataset: LocalRGBDatasetData,
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle centers only within recordings and recompute temporal deltas."""

    centers = _concatenate(dataset, "center").copy()
    availability = dataset.availability
    for recording in dataset.recordings:
        rows = np.arange(recording.start, recording.stop)
        available_rows = rows[availability[rows]]
        if len(available_rows) > 1:
            order = np.random.default_rng(
                _seed("absolute-center", recording.recording)
            ).permutation(len(available_rows))
            centers[available_rows] = centers[available_rows[order]]
    deltas = np.zeros_like(centers)
    for recording in dataset.recordings:
        previous = None
        for row in range(recording.start, recording.stop):
            if not availability[row]:
                continue
            if previous is not None:
                deltas[row] = centers[row] - centers[previous]
            previous = row
    return centers, deltas


def build_arm_features(
    dataset: LocalRGBDatasetData,
    arm: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one frozen arm and its ordered or endpoint-shuffled contexts."""

    if arm not in ARMS:
        raise ValueError(f"unknown Phase 21 RGB arm {arm!r}")
    shuffle_history = arm == "history_shuffle"
    contexts = causal_context_indices(
        dataset.sequences, len(dataset.labels), shuffle_history=shuffle_history
    )
    if arm == "ordered_cls":
        features = _concatenate(dataset, "frame_cls").reshape(
            len(dataset.labels), -1
        )
        return features.astype(np.float32, copy=False), contexts

    grid = _concatenate(dataset, "projected_grid").reshape(
        len(dataset.labels), 2, 9, PROJECTION_DIM
    )
    if arm == "relative_cell_permutation":
        grid = grid.copy()
        for recording in dataset.recordings:
            permutation = np.random.default_rng(
                _seed("relative-cell", recording.recording)
            ).permutation(9)
            grid[recording.start : recording.stop] = grid[
                recording.start : recording.stop, :, permutation
            ]
    centers = _concatenate(dataset, "center")
    if arm == "absolute_center_shuffle":
        centers, _ = shuffled_centers_with_deltas(dataset)
    features = np.concatenate((grid.reshape(len(grid), -1), centers), axis=1)
    if features.shape[1] != 2 * 3 * 3 * PROJECTION_DIM + 2:
        raise RuntimeError("Phase 21 candidate feature dimension drifted")
    return features.astype(np.float32, copy=False), contexts


def fit_normalization(
    features: np.ndarray,
    fit_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score with frozen fit rows only."""

    features = np.asarray(features, dtype=np.float32)
    fit_indices = np.asarray(fit_indices, dtype=np.int64)
    if (
        features.ndim != 2
        or fit_indices.ndim != 1
        or len(fit_indices) == 0
        or np.any((fit_indices < 0) | (fit_indices >= len(features)))
        or not np.isfinite(features).all()
    ):
        raise ValueError("normalization requires finite features and valid fit rows")
    mean = features[fit_indices].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features[fit_indices].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    normalized = ((features - mean) / std).astype(np.float32, copy=False)
    if not np.isfinite(normalized).all():
        raise ValueError("normalized Phase 21 RGB features are not finite")
    return normalized, mean, std


class LocalRGBContextDataset(Dataset):
    """Gather padded contexts lazily while retaining Phase 18's batch tuple."""

    def __init__(self, features, labels, boundaries, rows, contexts):
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        boundaries = np.asarray(boundaries, dtype=np.float32)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.contexts = np.asarray(contexts, dtype=np.int64)
        if (
            features.ndim != 2
            or labels.shape != (len(features),)
            or boundaries.shape != (len(features),)
            or self.rows.ndim != 1
            or np.any((self.rows < 0) | (self.rows >= len(features)))
            or self.contexts.shape != (len(features), CONTEXT_UPDATES)
        ):
            raise ValueError("context dataset arrays are not aligned")
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.boundaries = torch.from_numpy(boundaries)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        row = int(self.rows[item])
        source = self.contexts[row]
        valid = source >= 0
        context = torch.zeros(CONTEXT_UPDATES, self.features.shape[1])
        context[torch.from_numpy(valid)] = self.features[
            torch.from_numpy(source[valid])
        ]
        return context, self.labels[row], self.boundaries[row]
