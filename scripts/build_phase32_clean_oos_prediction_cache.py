#!/usr/bin/env python3
"""Build the immutable P15/P16 cache from clean Phase32 frozen checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from har.causal_seg import CausalTCN
from har.graph import Graph
from har.model import STGCN
from har.prediction_cache import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    save_prediction_cache,
    sha256_file,
)
from har.protocol import (
    CALIBRATION_SUBJECTS,
    CLEAN_PROTOCOL_ID,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.reliability_fusion import RGBExpert


EXPECTED_HASHES = {
    "skeleton_train": "bba0e5ef706c61ae36ad608f1c5156e27cd54d8ed25c994ea88726b0bafc8673",
    "sequence_index": "70c06340e35cacdaaa508a0de7f340efe1269db063fce2b417b2520af156b668",
    "classes": "5c9171a428b174d206969934de692eee51353134069565e4ad598f8a1e994566",
    "parents": "aa5104991c3e1596479470c95c40741deccf050630e2af63091cfee150b00149",
    "rgb_train": "796c64a2102430dffc019b0146656c29aa2d3d3eb1626d4a7a5894043dafafff",
    "rgb_sequence_index": "70c06340e35cacdaaa508a0de7f340efe1269db063fce2b417b2520af156b668",
    "endpoint_checkpoint": "eb2f705a844917e7f62a70c25e3672ea48f9149c72a265c3d65064af6f683b70",
    "endpoint_config": "c0f6b108a74443a24e81889554b350d234659ab0bed38efc7b5038e0c1140c01",
    "temporal_checkpoint": "bbfa2bc448c188383eb5b6df93f63802cb3ae0468bc01a09a1d8ccd00eed159e",
    "temporal_config": "05cc1fd18556293fdb9dd1a66782c1705c74fc5dddd392fff1380cbb52b8b38d",
    "rgb_checkpoint": "0c0e8b879df585b3a9a577b849d50eae05dbd75f10a346656c92b9fa42db2400",
    "rgb_config": "fc7d537ff8d192712f5e9973b37843e47950d349129d75247c37ec910df00d05",
}

REJECTED_CACHE = Path("outputs/oof_prediction_cache_phase38_s0")
TARGET_SUBJECTS = frozenset(CALIBRATION_SUBJECTS | SELECTION_SUBJECTS)


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode()


def _write_json_once(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"immutable build output already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(_canonical_json(value))
    os.replace(temporary, path)


def _load_state(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"checkpoint cannot be loaded exactly: {path}") from exc


def _paths(
    skeleton_data: Path, rgb_data: Path, phase32_run: Path, rgb_run: Path
) -> dict[str, Path]:
    return {
        "skeleton_train": skeleton_data / "train.npz",
        "sequence_index": skeleton_data / "sequence_index.json",
        "classes": skeleton_data / "classes.json",
        "parents": skeleton_data / "parents.json",
        "rgb_train": rgb_data / "train.npz",
        "rgb_sequence_index": rgb_data / "sequence_index.json",
        "endpoint_checkpoint": phase32_run / "endpoint/best.pt",
        "endpoint_config": phase32_run / "endpoint/config.json",
        "temporal_checkpoint": phase32_run / "temporal/best.pt",
        "temporal_config": phase32_run / "temporal/config.json",
        "rgb_checkpoint": rgb_run / "rgb.pt",
        "rgb_config": rgb_run / "config.json",
    }


def _validate_clean_protocol(protocol: object, name: str) -> None:
    expected = {
        "protocol_id": CLEAN_PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "checkpoint_role": "calibration",
        "selection_used_for_training_or_checkpointing": False,
        "final_used_for_training_or_checkpointing": False,
    }
    if not isinstance(protocol, dict) or any(
        protocol.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f"{name} clean Phase32 protocol/config drifted")


def verify_inputs(
    skeleton_data: Path,
    rgb_data: Path,
    phase32_run: Path,
    rgb_run: Path,
    expected_hashes: dict[str, str],
) -> tuple[dict[str, str], dict, dict, dict]:
    """Hash every input before any NPZ or checkpoint is opened."""

    paths = _paths(skeleton_data, rgb_data, phase32_run, rgb_run)
    forbidden = {
        (skeleton_data / "val.npz").resolve(),
        (rgb_data / "val.npz").resolve(),
    }
    if any(path.resolve() in forbidden for path in paths.values()):
        raise ValueError("protected-final arrays are prohibited")
    actual = {name: sha256_file(path) for name, path in paths.items()}
    if actual != expected_hashes:
        raise ValueError(f"registered clean reconstruction input hashes drifted: {actual}")

    endpoint = json.loads(paths["endpoint_config"].read_text())
    temporal = json.loads(paths["temporal_config"].read_text())
    rgb = json.loads(paths["rgb_config"].read_text())
    _validate_clean_protocol(endpoint.get("protocol"), "endpoint")
    _validate_clean_protocol(temporal.get("protocol"), "temporal")
    _validate_clean_protocol(
        temporal.get("embedding_config", {}).get("protocol"),
        "temporal embedding",
    )
    embedding = temporal["embedding_config"]
    if (
        temporal.get("checkpoint_metric")
        != "calibration_class_ce_plus_weighted_boundary_bce"
        or temporal.get("sequence_index_sha256") != actual["sequence_index"]
        or embedding.get("sequence_index_sha256") != actual["sequence_index"]
        or embedding.get("source_checkpoint_sha256") != actual["endpoint_checkpoint"]
        or embedding.get("source_config_sha256") != actual["endpoint_config"]
        or embedding.get("encoder_frozen") is not True
        or embedding.get("final_split_cached") is not False
    ):
        raise ValueError("Phase32 endpoint/temporal checkpoint chain drifted")
    if (
        set(rgb.get("fit_subjects", [])) != set(FIT_SUBJECTS)
        or set(rgb.get("calibration_subjects", [])) != set(CALIBRATION_SUBJECTS)
        or set(rgb.get("selection_subjects", [])) != set(SELECTION_SUBJECTS)
        or rgb.get("checkpoint_role") != "calibration"
        or rgb.get("selection_used_for_training_or_checkpointing") is not False
        or rgb.get("protected_final_used") is not False
        or rgb.get("input_sha256", {}).get("train_npz") != actual["rgb_train"]
        or rgb.get("input_sha256", {}).get("sequence_index")
        != actual["rgb_sequence_index"]
        or rgb.get("input_sha256", {}).get("classes") != actual["classes"]
    ):
        raise ValueError("Phase38 RGB protocol/config/hash chain drifted")
    return actual, endpoint, temporal, rgb


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_tensor = torch.from_numpy(logits).to(dtype=torch.float64)
    labels_tensor = torch.from_numpy(labels).long()
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.2, max_iter=50, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits_tensor / log_temperature.exp(), labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    value = log_temperature.detach().clamp(-4.0, 4.0).exp()
    if not torch.isfinite(value):
        raise ValueError("temperature calibration produced a nonfinite value")
    return float(value.item())


def _reconstruct(
    windows: np.ndarray,
    rgb_features: np.ndarray,
    sequences: list[dict],
    parents: dict,
    classes: int,
    endpoint_config: dict,
    temporal_config: dict,
    rgb_config: dict,
    paths: dict[str, Path],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    endpoint = STGCN(
        classes,
        graph.A,
        adaptive_graph=endpoint_config.get("adaptive_graph", False),
        spatial_operator=endpoint_config.get("spatial_operator", "stgcn"),
    )
    endpoint.load_state_dict(_load_state(paths["endpoint_checkpoint"]), strict=True)
    endpoint.eval()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            embeddings.append(
                endpoint.extract_features(
                    torch.from_numpy(windows[start : start + batch_size])
                ).numpy()
            )
    embeddings_array = np.concatenate(embeddings).astype(np.float32, copy=False)
    if embeddings_array.shape != (len(windows), temporal_config["input_dim"]):
        raise ValueError("clean endpoint embedding shape drifted")

    temporal = CausalTCN(
        num_classes=temporal_config["num_classes"],
        input_dim=temporal_config["input_dim"],
        hidden_dim=temporal_config["hidden_dim"],
        dropout=temporal_config["dropout"],
        dilations=temporal_config["dilations"],
        kernel_size=temporal_config["kernel_size"],
    )
    temporal.load_state_dict(_load_state(paths["temporal_checkpoint"]), strict=True)
    temporal.eval()
    skeleton_parts = []
    cursor = 0
    with torch.inference_mode():
        for sequence in sequences:
            length = int(sequence["stop"]) - int(sequence["start"])
            current, _ = temporal(
                torch.from_numpy(embeddings_array[cursor : cursor + length]).unsqueeze(0)
            )
            skeleton_parts.append(current[0].numpy())
            cursor += length
    skeleton = np.concatenate(skeleton_parts).astype(np.float32, copy=False)

    rgb = RGBExpert(rgb_config["rgb_dim"], classes)
    rgb.load_state_dict(_load_state(paths["rgb_checkpoint"]), strict=True)
    rgb.eval()
    rgb_parts = []
    with torch.inference_mode():
        for start in range(0, len(rgb_features), 1024):
            rgb_parts.append(rgb(torch.from_numpy(rgb_features[start : start + 1024])).numpy())
    object_logits = np.concatenate(rgb_parts).astype(np.float32, copy=False)
    for name, value in (("temporal", skeleton), ("RGB", object_logits)):
        if value.shape != (len(windows), classes) or not np.isfinite(value).all():
            raise ValueError(f"reconstructed {name} logits are incomplete or mis-shaped")
    return embeddings_array, skeleton, object_logits


def _diagnostics(logits: np.ndarray, labels: np.ndarray, target_ids: list[int]) -> dict:
    predictions = logits.argmax(1)
    target = np.isin(labels, target_ids)
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return {
        "continuous_accuracy": float(np.mean(predictions == labels)),
        "continuous_cross_entropy": float(
            -np.log(probabilities[np.arange(len(labels)), labels].clip(1e-12)).mean()
        ),
        "target_event_rows": int(target.sum()),
        "target_event_accuracy": (
            float(np.mean(predictions[target] == labels[target])) if target.any() else None
        ),
    }


def build_cache(
    skeleton_data: Path,
    rgb_data: Path,
    phase32_run: Path,
    rgb_run: Path,
    output: Path,
    *,
    expected_hashes: dict[str, str] = EXPECTED_HASHES,
    batch_size: int = 64,
) -> tuple[dict, dict]:
    skeleton_data, rgb_data = Path(skeleton_data), Path(rgb_data)
    phase32_run, rgb_run, output = Path(phase32_run), Path(rgb_run), Path(output)
    hashes, endpoint_config, temporal_config, rgb_config = verify_inputs(
        skeleton_data, rgb_data, phase32_run, rgb_run, expected_hashes
    )
    paths = _paths(skeleton_data, rgb_data, phase32_run, rgb_run)
    index = json.loads(paths["sequence_index"].read_text())
    rgb_index = json.loads(paths["rgb_sequence_index"].read_text())
    classes = json.loads(paths["classes"].read_text())
    parents = json.loads(paths["parents"].read_text())
    if index != rgb_index:
        raise ValueError("skeleton and RGB sequence indices differ")
    sequences = index.get("splits", {}).get("train")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("complete train sequence index is missing")

    chosen = [row for row in sequences if row["recording"][:3] in TARGET_SUBJECTS]
    if {row["recording"][:3] for row in chosen} != TARGET_SUBJECTS:
        raise ValueError("P13/P14 calibration or P15/P16 selection recordings are incomplete")
    source_indices = np.concatenate(
        [np.arange(int(row["start"]), int(row["stop"])) for row in chosen]
    )
    # These are the only array opens in the builder. Both are pre-hashed train inputs.
    with np.load(paths["skeleton_train"], allow_pickle=False) as values:
        windows = np.asarray(values["X"][source_indices], dtype=np.float32)
        labels = np.asarray(values["y"][source_indices], dtype=np.int64)
    with np.load(paths["rgb_train"], allow_pickle=False) as values:
        rgb_features = np.asarray(values["rgb_features"][source_indices], dtype=np.float32)
        available = np.asarray(values["availability"][source_indices])
        fresh = np.asarray(values["fresh_detection"][source_indices])
        rgb_labels = np.asarray(values["y"][source_indices], dtype=np.int64)
    if (
        not np.array_equal(labels, rgb_labels)
        or available.dtype != np.dtype(bool)
        or fresh.dtype != np.dtype(bool)
        or rgb_features.shape != (len(labels), rgb_config["rgb_dim"])
    ):
        raise ValueError("skeleton/RGB selected-row alignment drifted")

    _, skeleton, object_logits = _reconstruct(
        windows,
        rgb_features,
        chosen,
        parents,
        len(classes),
        endpoint_config,
        temporal_config,
        rgb_config,
        paths,
        batch_size,
    )
    subjects_all = np.concatenate(
        [
            np.repeat(row["recording"][:3], int(row["stop"]) - int(row["start"]))
            for row in chosen
        ]
    )
    calibration_rows = np.isin(subjects_all, sorted(CALIBRATION_SUBJECTS))
    selection_rows = np.isin(subjects_all, sorted(SELECTION_SUBJECTS))
    skeleton_temperature = fit_temperature(skeleton[calibration_rows], labels[calibration_rows])
    object_temperature = fit_temperature(
        object_logits[calibration_rows], labels[calibration_rows]
    )

    skeleton = skeleton[selection_rows]
    object_logits = object_logits[selection_rows]
    labels = labels[selection_rows]
    available = available[selection_rows]
    fresh = fresh[selection_rows]
    selected_sequences = [
        row for row in chosen if row["recording"][:3] in SELECTION_SUBJECTS
    ]
    subjects, recordings, folds, sequence_ids = [], [], [], []
    ordinals, positions, starts, stops = [], [], [], []
    cursor = 0
    for sequence in selected_sequences:
        length = int(sequence["stop"]) - int(sequence["start"])
        subject = sequence["recording"][:3]
        subjects.extend([subject] * length)
        recordings.extend([sequence["recording"]] * length)
        folds.extend([f"held_{subject}"] * length)
        sequence_ids.extend([sequence["recording"]] * length)
        ordinals.extend(range(length))
        positions.extend(range(cursor, cursor + length))
        starts.extend([cursor] * length)
        stops.extend([cursor + length] * length)
        cursor += length
    if cursor != len(labels) or not np.array_equal(np.asarray(subjects), subjects_all[selection_rows]):
        raise ValueError("selected continuous sequence reconstruction is incomplete")

    influence = {}
    evidence = {}
    for held in sorted(SELECTION_SUBJECTS):
        influence[f"held_{held}"] = {
            "skeleton": {
                "gradient_fit_subjects": sorted(FIT_SUBJECTS),
                "checkpoint_selection_subjects": sorted(CALIBRATION_SUBJECTS),
                "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            },
            "object": {
                "gradient_fit_subjects": sorted(FIT_SUBJECTS),
                "checkpoint_selection_subjects": [],
                "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            },
        }
        evidence[f"held_{held}"] = {
            "skeleton": {
                "protocol_id": CLEAN_PROTOCOL_ID,
                "protocol_evidence_kind": "declared_clean_protocol",
                "checkpoint_role": "calibration",
                "selection_used_for_training_or_checkpointing": False,
                "protected_final_used": False,
                "config_evidence": {
                    "endpoint": hashes["endpoint_config"],
                    "temporal": hashes["temporal_config"],
                },
            },
            "object": {
                "protocol_id": None,
                "protocol_evidence_kind": (
                    "declared_subject_partition_and_exclusion_fields"
                ),
                "checkpoint_role": "calibration",
                "checkpoint_selection_method": (
                    "fixed_epoch_last_state_saved_before_calibration"
                ),
                "selection_used_for_training_or_checkpointing": False,
                "protected_final_used": False,
                "config_evidence": {"rgb": hashes["rgb_config"]},
            },
        }
    arrays = {
        "subject": np.asarray(subjects),
        "recording": np.asarray(recordings),
        "causal_update_ordinal": np.asarray(ordinals, dtype=np.int64),
        "window_position": np.asarray(positions, dtype=np.int64),
        "split": np.asarray(["selection"] * len(labels)),
        "fold": np.asarray(folds),
        "sequence_id": np.asarray(sequence_ids),
        "sequence_start": np.asarray(starts, dtype=np.int64),
        "sequence_stop": np.asarray(stops, dtype=np.int64),
        "label": labels,
        "skeleton_raw_logits": skeleton,
        "skeleton_calibrated_logits": skeleton / skeleton_temperature,
        "object_raw_logits": object_logits,
        "object_calibrated_logits": object_logits / object_temperature,
        "object_available": available,
        "object_fresh": fresh,
        "object_quality": (available & fresh).astype(np.float32),
    }
    manifest = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "class_names": [row["label"] for row in classes],
        "expert_influence_subjects_by_fold": influence,
        "expert_protocol_evidence_by_fold": evidence,
        "source_hashes": {
            key: hashes[key]
            for key in (
                "skeleton_train", "sequence_index", "classes", "parents",
                "rgb_train", "rgb_sequence_index",
            )
        },
        "checkpoint_hashes": {
            "skeleton": hashes["temporal_checkpoint"],
            "object": hashes["rgb_checkpoint"],
        },
        "checkpoint_config_hashes": {
            "skeleton_endpoint": hashes["endpoint_config"],
            "skeleton_temporal": hashes["temporal_config"],
            "object": hashes["rgb_config"],
        },
        "endpoint_checkpoint_sha256": hashes["endpoint_checkpoint"],
        "continuous_rows": True,
        "timing": {
            "field": "causal_update_ordinal",
            "unit": "update",
            "derivation": "zero_based_position_within_complete_recording",
        },
        "object_quality": {
            "field": "object_quality",
            "derivation": "binary_conjunction_of_object_available_and_object_fresh",
            "independent_detector_score": False,
        },
        "protected_final_included": False,
        "temperatures": {
            "skeleton": skeleton_temperature,
            "object": object_temperature,
            "fit_subjects": sorted(CALIBRATION_SUBJECTS),
        },
        "scientific_provenance_eligible": True,
        "merger_training_justified": False,
    }
    saved = save_prediction_cache(output, arrays, manifest)
    target_ids = list(rgb_config.get("target_class_ids", []))
    report = {
        "artifact_version": 1,
        "experiment": "phase32_clean_oos_prediction_cache",
        "rows": len(labels),
        "recordings": [row["recording"] for row in selected_sequences],
        "folds": sorted(set(folds)),
        "class_count": len(classes),
        "input_hashes": hashes,
        "cache": {
            "path": output.name,
            "sha256": saved["npz_sha256"],
            "manifest_sha256": saved["manifest_sha256"],
        },
        "influence_sets": influence,
        "temperatures": manifest["temperatures"],
        "diagnostics": {
            "scope": "descriptive selection-fold diagnostics; not protected-final evidence",
            "skeleton": _diagnostics(
                arrays["skeleton_calibrated_logits"], labels, target_ids
            ),
            "object": _diagnostics(
                arrays["object_calibrated_logits"], labels, target_ids
            ),
        },
        "rejected_prior_cache": {
            "path": REJECTED_CACHE.as_posix(),
            "status": "rejected_for_scientific_training_eligibility",
            "skeleton_leak": (
                "P13/P14 skeleton logits came from outputs/phase16/temporal_s0, "
                "whose config had no development protocol, selected "
                "val_class_ce_plus_weighted_boundary_bce, and trained on "
                "data/phase16_embeddings_s0/train.npz containing P13 and P14."
            ),
            "reused": False,
        },
        "superseded_prior_clean_cache": {
            "path": "outputs/oof_prediction_cache_phase32_clean_s0",
            "status": "superseded",
            "reason": (
                "The prior clean cache manifest used the ambiguous "
                "scientific_training_eligible flag, which could be misread as "
                "permission to train the learned merger."
            ),
            "reused": False,
        },
        "eligibility": {
            "scientific_provenance_eligible": True,
            "merger_training_justified": False,
            "decision": "eligible_provenance_but_do_not_train_merger_yet",
            "remaining_blocker": (
                "The frozen RGB checkpoint is an implementation-smoke artifact and "
                "its upstream target probe stopped; selection diagnostics must show "
                "useful complementary object signal before merger training is justified."
            ),
        },
    }
    _write_json_once(output.parent / "build_report.json", report)
    return saved, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skeleton-data", default="data/processed_xsubject_phase16")
    parser.add_argument("--rgb-data", default="data/phase16_fusion_s0")
    parser.add_argument(
        "--phase32-run",
        default="outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0",
    )
    parser.add_argument("--rgb-run", default="outputs/phase38/target_fusion_smoke_s0")
    parser.add_argument(
        "--output",
        default=(
            "outputs/oof_prediction_cache_phase32_clean_s0_v2/"
            "expert_predictions.npz"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    _, report = build_cache(
        Path(args.skeleton_data),
        Path(args.rgb_data),
        Path(args.phase32_run),
        Path(args.rgb_run),
        Path(args.output),
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
