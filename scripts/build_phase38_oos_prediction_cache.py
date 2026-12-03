#!/usr/bin/env python3
"""Reconstruct the immutable P13/P14 out-of-subject expert cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from har.prediction_cache import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    save_prediction_cache,
    sha256_file,
)
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.reliability_fusion import RGBExpert


EXPECTED_HASHES = {
    "train_npz": "796c64a2102430dffc019b0146656c29aa2d3d3eb1626d4a7a5894043dafafff",
    "fusion_config": "5f80e3f35165830a91262b8c050364b3c07d0b4b5dd6b3d88fb3052d76257570",
    "sequence_index": "70c06340e35cacdaaa508a0de7f340efe1269db063fce2b417b2520af156b668",
    "classes": "5c9171a428b174d206969934de692eee51353134069565e4ad598f8a1e994566",
    "rgb_checkpoint": "0c0e8b879df585b3a9a577b849d50eae05dbd75f10a346656c92b9fa42db2400",
    "rgb_config": "fc7d537ff8d192712f5e9973b37843e47950d349129d75247c37ec910df00d05",
    "protocol_code": "017c6f4bd526c3df69348ab0718c1eef51dabdde28e3ad93fff9d1e19084daef",
    "skeleton_training_code": "fc4796c540c74acb4e983341661a3e03f0b92cd644d22c2af2b4eb2c19e5f540",
    "rgb_training_code": "b2c7eaef1074cb66e8016cd66ec70b747f34f203d9a59b7b7a45b8e77b7bf0a3",
}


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


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit one deterministic scalar temperature to raw held-subject logits."""

    logits = logits.detach().to(dtype=torch.float64)
    labels = labels.detach().long()
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.2, max_iter=50, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    value = log_temperature.detach().clamp(-4.0, 4.0).exp()
    if not torch.isfinite(value):
        raise ValueError("temperature calibration produced a nonfinite value")
    return float(value.item())


def reconstruct_rgb_logits(
    features: np.ndarray, checkpoint: Path, input_dim: int, classes: int
) -> np.ndarray:
    """Load the exact frozen RGB state and run deterministic CPU inference."""

    model = RGBExpert(input_dim, classes)
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise ValueError("frozen RGB checkpoint cannot be loaded exactly") from exc
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(features), 1024):
            outputs.append(model(torch.from_numpy(features[start : start + 1024])).numpy())
    logits = np.concatenate(outputs).astype(np.float32, copy=False)
    if logits.shape != (len(features), classes) or not np.isfinite(logits).all():
        raise ValueError("reconstructed RGB logits are missing, nonfinite, or mis-shaped")
    return logits


def _verify_inputs(data: Path, rgb_run: Path, expected_hashes: dict[str, str]) -> dict:
    paths = {
        "train_npz": data / "train.npz",
        "fusion_config": data / "fusion_config.json",
        "sequence_index": data / "sequence_index.json",
        "classes": data / "classes.json",
        "rgb_checkpoint": rgb_run / "rgb.pt",
        "rgb_config": rgb_run / "config.json",
        "protocol_code": Path("src/har/protocol.py"),
        "skeleton_training_code": Path("scripts/phase16_train_tcn.py"),
        "rgb_training_code": Path("scripts/phase38_target_fusion.py"),
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    if actual != expected_hashes:
        raise ValueError(f"registered reconstruction input hashes drifted: {actual}")
    rgb_config = json.loads(paths["rgb_config"].read_text())
    if rgb_config.get("input_sha256") != {
        name: actual[name]
        for name in ("train_npz", "fusion_config", "sequence_index", "classes")
    }:
        raise ValueError("Phase38 config input hashes drifted")
    if (
        set(rgb_config.get("fit_subjects", [])) != set(FIT_SUBJECTS)
        or rgb_config.get("selection_used_for_training_or_checkpointing") is not False
        or rgb_config.get("protected_final_used") is not False
    ):
        raise ValueError("Phase38 RGB checkpoint influence contract drifted")
    return actual


def build_cache(
    data: Path,
    rgb_run: Path,
    output: Path,
    *,
    expected_hashes: dict[str, str] = EXPECTED_HASHES,
) -> tuple[dict, dict]:
    raise ValueError(
        "historical Phase38 P13/P14 cache source is ineligible; "
        "clean schema-v2 provenance is required"
    )

    data, rgb_run, output = Path(data), Path(rgb_run), Path(output)
    if (
        data.name.lower() == "val.npz"
        or output.name.lower() == "val.npz"
        or any(part.lower() == "val.npz" for part in output.parts)
    ):
        raise ValueError("protected-final arrays are prohibited")
    hashes = _verify_inputs(data, rgb_run, expected_hashes)
    fusion_config = json.loads((data / "fusion_config.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    classes = json.loads((data / "classes.json").read_text())
    sequences = index.get("splits", {}).get("train")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("training sequence index is missing")
    if set(index.get("splits", {})) - {"train", "val"}:
        raise ValueError("unexpected sequence split")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        names = set(values.files)
        required = {
            "artifact_version", "skeleton_logits", "rgb_features", "availability",
            "fresh_detection", "y",
        }
        if not required <= names:
            raise ValueError(f"source cache is missing {sorted(required - names)}")
        artifact_version = int(np.asarray(values["artifact_version"]).item())
        skeleton = np.asarray(values["skeleton_logits"], dtype=np.float32)
        features = np.asarray(values["rgb_features"], dtype=np.float32)
        available = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
        labels = np.asarray(values["y"])
    rows = len(labels)
    if (
        artifact_version != 1
        or skeleton.shape != (rows, len(classes))
        or features.shape != (rows, fusion_config.get("rgb_dim"))
        or available.shape != (rows,)
        or fresh.shape != (rows,)
        or labels.shape != (rows,)
        or available.dtype != np.dtype(bool)
        or fresh.dtype != np.dtype(bool)
        or not np.isfinite(skeleton).all()
        or not np.isfinite(features).all()
    ):
        raise ValueError("source cache arrays are missing, nonfinite, or inconsistent")
    cursor = 0
    selected_sequences = []
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start != cursor or stop <= start or stop > rows:
            raise ValueError("row/sequence alignment is ambiguous")
        cursor = stop
        subject = sequence["recording"][:3]
        if subject in FINAL_SUBJECTS:
            raise ValueError("protected-final sequence requested")
        if subject in CALIBRATION_SUBJECTS:
            selected_sequences.append(sequence)
    if cursor != rows or {row["recording"][:3] for row in selected_sequences} != set(
        CALIBRATION_SUBJECTS
    ):
        raise ValueError("continuous calibration sequence coverage is incomplete")

    source_indices = np.concatenate(
        [np.arange(int(row["start"]), int(row["stop"])) for row in selected_sequences]
    )
    rgb = reconstruct_rgb_logits(
        features[source_indices], rgb_run / "rgb.pt", features.shape[1], len(classes)
    )
    skeleton = skeleton[source_indices]
    labels = labels[source_indices].astype(np.int64, copy=False)
    available = available[source_indices]
    fresh = fresh[source_indices]

    subjects, recordings, folds, sequence_ids = [], [], [], []
    ordinals, positions, starts, stops = [], [], [], []
    output_cursor = 0
    for sequence_number, sequence in enumerate(selected_sequences):
        length = int(sequence["stop"]) - int(sequence["start"])
        subject = sequence["recording"][:3]
        subjects.extend([subject] * length)
        recordings.extend([sequence["recording"]] * length)
        folds.extend([f"held_{subject}"] * length)
        sequence_ids.extend([sequence["recording"]] * length)
        ordinals.extend(range(length))
        positions.extend(range(output_cursor, output_cursor + length))
        starts.extend([output_cursor] * length)
        stops.extend([output_cursor + length] * length)
        output_cursor += length
    subjects_array = np.asarray(subjects)
    skeleton_calibrated = np.empty_like(skeleton)
    rgb_calibrated = np.empty_like(rgb)
    temperatures = {}
    for held in sorted(CALIBRATION_SUBJECTS):
        calibrator = next(subject for subject in CALIBRATION_SUBJECTS if subject != held)
        calibration_rows = np.flatnonzero(subjects_array == calibrator)
        held_rows = np.flatnonzero(subjects_array == held)
        skeleton_temperature = fit_temperature(
            torch.from_numpy(skeleton[calibration_rows]),
            torch.from_numpy(labels[calibration_rows]),
        )
        rgb_temperature = fit_temperature(
            torch.from_numpy(rgb[calibration_rows]),
            torch.from_numpy(labels[calibration_rows]),
        )
        skeleton_calibrated[held_rows] = skeleton[held_rows] / skeleton_temperature
        rgb_calibrated[held_rows] = rgb[held_rows] / rgb_temperature
        temperatures[f"held_{held}"] = {
            "calibration_subject": calibrator,
            "skeleton": skeleton_temperature,
            "object": rgb_temperature,
        }

    influence = {}
    for held in sorted(CALIBRATION_SUBJECTS):
        calibrator = next(subject for subject in CALIBRATION_SUBJECTS if subject != held)
        influence[f"held_{held}"] = {
            "skeleton": {
                "gradient_fit_subjects": sorted(FIT_SUBJECTS),
                "checkpoint_selection_subjects": sorted(SELECTION_SUBJECTS),
                "calibration_subjects": [calibrator],
            },
            "object": {
                "gradient_fit_subjects": sorted(FIT_SUBJECTS),
                "checkpoint_selection_subjects": [],
                "calibration_subjects": [calibrator],
            },
        }
    arrays = {
        "subject": subjects_array,
        "recording": np.asarray(recordings),
        "causal_update_ordinal": np.asarray(ordinals, dtype=np.int64),
        "window_position": np.asarray(positions, dtype=np.int64),
        "split": np.asarray(["calibration"] * len(labels)),
        "fold": np.asarray(folds),
        "sequence_id": np.asarray(sequence_ids),
        "sequence_start": np.asarray(starts, dtype=np.int64),
        "sequence_stop": np.asarray(stops, dtype=np.int64),
        "label": labels,
        "skeleton_raw_logits": skeleton,
        "skeleton_calibrated_logits": skeleton_calibrated,
        "object_raw_logits": rgb,
        "object_calibrated_logits": rgb_calibrated,
        "object_available": available,
        "object_fresh": fresh,
        "object_quality": (available & fresh).astype(np.float32),
    }
    manifest = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "class_names": [row["label"] for row in classes],
        "class_map": classes,
        "expert_influence_subjects_by_fold": influence,
        "temperatures_by_fold": temperatures,
        "source_hashes": {
            name: value for name, value in hashes.items()
            if name not in {"rgb_checkpoint"}
        },
        "checkpoint_hashes": {
            "skeleton": fusion_config["source_temporal_checkpoint_sha256"],
            "object": hashes["rgb_checkpoint"],
        },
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
        "continuous_rows": True,
        "protected_final_included": False,
    }
    complete = save_prediction_cache(output, arrays, manifest)
    report = {
        "schema_version": 1,
        "status": "scientifically_eligible_for_learned_merger_training",
        "cache_file": output.name,
        "manifest_file": output.with_suffix(".manifest.json").name,
        "rows": len(labels),
        "recordings": sorted(set(recordings)),
        "subjects": sorted(set(subjects)),
        "folds": sorted(set(folds)),
        "class_count": len(classes),
        "influence_sets": influence,
        "temperatures_by_fold": temperatures,
        "npz_sha256": complete["npz_sha256"],
        "manifest_sha256": complete["manifest_sha256"],
        "remaining_blocker": None,
    }
    report["report_sha256"] = hashlib.sha256(_canonical_json(report)).hexdigest()
    _write_json_once(output.with_name("build_report.json"), report)
    return complete, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase16_fusion_s0")
    parser.add_argument("--rgb-run", default="outputs/phase38/target_fusion_smoke_s0")
    parser.add_argument(
        "--output",
        default="outputs/oof_prediction_cache_phase38_s0/expert_predictions.npz",
    )
    args = parser.parse_args()
    _, report = build_cache(Path(args.data), Path(args.rgb_run), Path(args.output))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
