"""Fail-closed provenance gate for the clean Checkpoint C baseline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN, boundary_aware_decode
from har.protocol import PROTOCOL_ID, protocol_contract
from har.stream_eval import live_feature_path


MODEL_REPRO_RTOL = 1e-5
MODEL_REPRO_ATOL = 1e-5


class C0GateError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise C0GateError(f"invalid JSON artifact: {path}") from exc


def _require_clean_protocol(protocol, expected, name):
    if protocol != expected:
        raise C0GateError(f"{name} does not carry the clean protocol")


def _validate_complete_history(run, config, name):
    history_path = run / "history.json"
    if not history_path.is_file():
        raise C0GateError(f"{name} history is missing")
    history = _load_json(history_path)
    epochs = config.get("epochs")
    if (
        not isinstance(history, list)
        or not isinstance(epochs, int)
        or isinstance(epochs, bool)
        or epochs < 1
        or len(history) != epochs
        or any(not isinstance(row, dict) for row in history)
        or [row.get("epoch") for row in history] != list(range(epochs))
    ):
        raise C0GateError(f"{name} run is incomplete")
    for row in history:
        numeric_values = [
            value
            for value in row.values()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if not all(math.isfinite(value) for value in numeric_values):
            raise C0GateError(f"{name} history contains non-finite values")


def _validate_source_encoder(embedding_config, expected_protocol):
    if embedding_config.get("final_split_cached") is not False:
        raise C0GateError("embedding cache reports protected-final access")
    source_run_value = embedding_config.get("source_run")
    source_data_value = embedding_config.get("source_data")
    source_checkpoint_value = embedding_config.get("source_checkpoint")
    if not all(
        isinstance(value, str) and value
        for value in (source_run_value, source_data_value, source_checkpoint_value)
    ):
        raise C0GateError("embedding source encoder artifacts are incomplete")
    source_run = Path(source_run_value).resolve()
    source_data = Path(source_data_value).resolve()
    source_checkpoint = Path(source_checkpoint_value).resolve()
    source_config_path = source_run / "config.json"
    expected_checkpoint = (source_run / "best.pt").resolve()
    if (
        not source_run.is_dir()
        or not source_data.is_dir()
        or source_checkpoint != expected_checkpoint
        or not source_checkpoint.is_file()
        or not source_config_path.is_file()
    ):
        raise C0GateError("embedding source encoder artifacts are incomplete")
    if embedding_config.get("source_checkpoint_sha256") != sha256(source_checkpoint):
        raise C0GateError("embedding source encoder checkpoint hash drifted")
    if embedding_config.get("source_config_sha256") != sha256(source_config_path):
        raise C0GateError("embedding source encoder config hash drifted")
    source_config = _load_json(source_config_path)
    if (
        Path(str(source_config.get("data", ""))).resolve() != source_data
        or source_config.get("protocol") != expected_protocol
        or source_config.get("rgb_features")
        or source_config.get("skeleton_streams")
        or source_config.get("spatial_operator", "stgcn")
        != embedding_config.get("spatial_operator")
        or not isinstance(source_config.get("parameter_count"), int)
        or source_config.get("parameter_count")
        != embedding_config.get("source_model_parameter_count")
    ):
        raise C0GateError("embedding source encoder provenance drifted")
    _validate_complete_history(source_run, source_config, "source encoder")


def _load_temporal_model(run, config):
    _validate_complete_history(run, config, "temporal")
    try:
        model = CausalTCN(
            num_classes=config["num_classes"],
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
            dilations=config["dilations"],
            kernel_size=config["kernel_size"],
        )
        state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise C0GateError("temporal checkpoint cannot be reproduced") from exc
    model.eval()
    return model


def _validate_temporal_cache(model, embeddings, sequences, class_logits, boundary_logits):
    cursor = 0
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            if start != cursor or stop <= start or stop > len(embeddings):
                raise C0GateError("embedding sequence grid is not contiguous")
            batch = torch.from_numpy(embeddings[start:stop]).unsqueeze(0)
            expected_class, expected_boundary = model(batch)
            expected_class = expected_class[0].numpy()
            expected_boundary = expected_boundary[0].numpy()
            if not np.allclose(
                class_logits[start:stop],
                expected_class,
                rtol=MODEL_REPRO_RTOL,
                atol=MODEL_REPRO_ATOL,
            ) or not np.allclose(
                boundary_logits[start:stop],
                expected_boundary,
                rtol=MODEL_REPRO_RTOL,
                atol=MODEL_REPRO_ATOL,
            ):
                raise C0GateError("RGB cache does not reproduce the temporal checkpoint")
            cursor = stop
    if cursor != len(embeddings):
        raise C0GateError("embedding sequence grid does not cover the cache")


def _validate_selection_predictions(path, report, sequences, labels, boundaries):
    required = {
        "artifact_version",
        "class_probabilities",
        "boundary_probabilities",
        "decoded_class_ids",
        "target_class_ids",
        "boundary_targets",
        "sequence_starts",
        "sequence_stops",
        "source_sequence_starts",
        "source_sequence_stops",
        "sequence_recordings",
        "background_id",
    }
    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != required:
            raise C0GateError("selection prediction artifact schema drifted")
        version = int(np.asarray(values["artifact_version"]).item())
        probabilities = np.asarray(values["class_probabilities"])
        boundary_probabilities = np.asarray(values["boundary_probabilities"])
        decoded = np.asarray(values["decoded_class_ids"])
        targets = np.asarray(values["target_class_ids"])
        boundary_targets = np.asarray(values["boundary_targets"])
        starts = np.asarray(values["sequence_starts"])
        stops = np.asarray(values["sequence_stops"])
        source_starts = np.asarray(values["source_sequence_starts"])
        source_stops = np.asarray(values["source_sequence_stops"])
        recordings = np.asarray(values["sequence_recordings"])
        background_id = int(np.asarray(values["background_id"]).item())
    rows = len(targets)
    if version != 1 or probabilities.shape != (rows, 14):
        raise C0GateError("selection class prediction shape or version drifted")
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6)
    ):
        raise C0GateError("selection class probabilities are invalid")
    if boundary_probabilities.shape != (rows,) or not np.isfinite(
        boundary_probabilities
    ).all() or np.any((boundary_probabilities < 0) | (boundary_probabilities > 1)):
        raise C0GateError("selection boundary probabilities are invalid")
    if any(array.shape != (rows,) for array in (decoded, targets, boundary_targets)):
        raise C0GateError("selection target and prediction rows do not align")
    if not all(
        np.issubdtype(array.dtype, np.integer) for array in (decoded, targets)
    ) or background_id != 13:
        raise C0GateError("selection class-id contract drifted")
    expected_recordings = np.asarray(
        [row["recording"] for row in sequences], dtype="U"
    )
    expected_source_starts = np.asarray(
        [int(row["start"]) for row in sequences], dtype=np.int64
    )
    expected_source_stops = np.asarray(
        [int(row["stop"]) for row in sequences], dtype=np.int64
    )
    lengths = expected_source_stops - expected_source_starts
    expected_starts = np.cumsum([0] + lengths[:-1].tolist(), dtype=np.int64)
    expected_stops = np.cumsum(lengths, dtype=np.int64)
    for actual, expected, name in (
        (recordings, expected_recordings, "recordings"),
        (starts, expected_starts, "local starts"),
        (stops, expected_stops, "local stops"),
        (source_starts, expected_source_starts, "source starts"),
        (source_stops, expected_source_stops, "source stops"),
    ):
        if not np.array_equal(actual, expected):
            raise C0GateError(f"selection prediction {name} drifted")
    expected_targets = np.concatenate(
        [labels[start:stop] for start, stop in zip(source_starts, source_stops)]
    )
    expected_boundaries = np.concatenate(
        [boundaries[start:stop] for start, stop in zip(source_starts, source_stops)]
    )
    if not np.array_equal(targets, expected_targets) or not np.array_equal(
        boundary_targets, expected_boundaries
    ):
        raise C0GateError("selection prediction targets drifted from cached arrays")
    if report.get("prediction_artifact", {}).get("updates") != rows:
        raise C0GateError("selection report update count drifted")
    return {
        "rows": rows,
        "class_probabilities": probabilities,
        "boundary_probabilities": boundary_probabilities,
        "decoded_class_ids": decoded,
        "sequence_starts": starts,
        "sequence_stops": stops,
        "source_sequence_starts": source_starts,
        "source_sequence_stops": source_stops,
    }


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def check_c0(embeddings, temporal_run, selection_eval, rgb_cache):
    embeddings = Path(embeddings)
    temporal_run = Path(temporal_run)
    selection_eval = Path(selection_eval)
    rgb_cache = Path(rgb_cache)
    for root, name in (
        (embeddings, "embedding cache"),
        (temporal_run, "temporal run"),
        (selection_eval, "selection evaluation"),
        (rgb_cache, "RGB cache"),
    ):
        if not root.is_dir():
            raise C0GateError(f"missing {name}: {root}")
    if (embeddings / "val.npz").exists() or (rgb_cache / "val.npz").exists():
        raise C0GateError("development caches must not contain protected final arrays")

    embedding_config = _load_json(embeddings / "embedding_config.json")
    sequence_index_path = embeddings / "sequence_index.json"
    sequence_index = _load_json(sequence_index_path)
    expected_protocol = protocol_contract(sequence_index)
    temporal_config = _load_json(temporal_run / "config.json")
    selection_report = _load_json(selection_eval / "stream_report.json")
    fusion_config = _load_json(rgb_cache / "fusion_config.json")
    protocols = {
        "embeddings": embedding_config.get("protocol"),
        "temporal": temporal_config.get("protocol"),
        "selection": selection_report.get("protocol"),
        "RGB": fusion_config.get("protocol"),
    }
    for name, protocol in protocols.items():
        _require_clean_protocol(protocol, expected_protocol, name)

    sequence_hash = sha256(sequence_index_path)
    if embedding_config.get("sequence_index_sha256") != sequence_hash:
        raise C0GateError("embedding sequence-index hash drifted")
    _validate_source_encoder(embedding_config, expected_protocol)
    rgb_index = rgb_cache / "sequence_index.json"
    if not rgb_index.is_file() or rgb_index.read_bytes() != sequence_index_path.read_bytes():
        raise C0GateError("RGB sequence index differs from the embedding cache")
    if fusion_config.get("sequence_index_sha256") != sequence_hash:
        raise C0GateError("RGB sequence-index hash drifted")

    if Path(temporal_config.get("data", "")).resolve() != embeddings.resolve():
        raise C0GateError("temporal run points at a different embedding cache")
    if temporal_config.get("embedding_config") != embedding_config:
        raise C0GateError("temporal run embedding provenance drifted")
    train_embedding_path = embeddings / "train.npz"
    if temporal_config.get("embedding_artifact_sha256") != sha256(
        train_embedding_path
    ):
        raise C0GateError("temporal run embedding artifact hash drifted")
    if temporal_config.get("sequence_index_sha256") != sequence_hash:
        raise C0GateError("temporal run sequence-index hash drifted")
    if Path(fusion_config.get("source_embedding_data", "")).resolve() != embeddings.resolve():
        raise C0GateError("RGB cache points at a different embedding cache")
    if Path(fusion_config.get("source_temporal_run", "")).resolve() != temporal_run.resolve():
        raise C0GateError("RGB cache points at a different temporal run")
    temporal_hash = sha256(temporal_run / "best.pt")
    if fusion_config.get("source_temporal_checkpoint_sha256") != temporal_hash:
        raise C0GateError("RGB cache temporal checkpoint hash drifted")
    if selection_report.get("temporal_checkpoint_sha256") != temporal_hash:
        raise C0GateError("selection report temporal checkpoint hash drifted")
    if selection_report.get("split") != "train_subject_selection":
        raise C0GateError("C0 report is not the frozen selection split")
    if Path(selection_report.get("run", "")).resolve() != temporal_run.resolve():
        raise C0GateError("selection report points at a different temporal run")
    if Path(selection_report.get("embedding_data", "")).resolve() != embeddings.resolve():
        raise C0GateError("selection report points at different embeddings")
    if fusion_config.get("final_split_cached") is not False or fusion_config.get(
        "protected_final_arrays_opened"
    ) is not False:
        raise C0GateError("RGB cache reports protected-final access")

    prediction_path = selection_eval / selection_report.get(
        "prediction_artifact", {}
    ).get("path", "")
    if not prediction_path.is_file() or selection_report["prediction_artifact"].get("sha256") != sha256(prediction_path):
        raise C0GateError("selection prediction artifact hash drifted")

    with np.load(train_embedding_path, allow_pickle=False) as values:
        embedding_version = int(np.asarray(values["artifact_version"]).item())
        embedding_values = np.asarray(values["embeddings"])
        embedding_labels = np.asarray(values["y"])
        embedding_boundaries = np.asarray(values["boundary"])
    embedding_rows = len(embedding_values)
    if (
        embedding_version != 1
        or embedding_values.shape != (embedding_rows, 256)
        or not np.isfinite(embedding_values).all()
        or embedding_labels.shape != (embedding_rows,)
        or embedding_boundaries.shape != (embedding_rows,)
    ):
        raise C0GateError("embedding train artifact violates its shape/value contract")
    selection_sequences = expected_protocol["selection_recordings"]
    selection_sequence_rows = [
        row
        for row in sequence_index["splits"]["train"]
        if row["recording"] in selection_sequences
    ]
    selection_predictions = _validate_selection_predictions(
        prediction_path,
        selection_report,
        selection_sequence_rows,
        embedding_labels,
        embedding_boundaries,
    )
    with np.load(rgb_cache / "train.npz", allow_pickle=False) as values:
        rgb_labels = np.asarray(values["y"])
        rgb_boundaries = np.asarray(values["boundary"])
        skeleton_logits = np.asarray(values["skeleton_logits"])
        skeleton_boundary_logits = np.asarray(values["boundary_logits"])
        rgb_features = np.asarray(values["rgb_features"])
        availability = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
    lengths = {
        "skeleton_logits": len(skeleton_logits),
        "boundary_logits": len(skeleton_boundary_logits),
        "rgb_features": len(rgb_features),
        "availability": len(availability),
        "fresh_detection": len(fresh),
    }
    if any(length != embedding_rows for length in lengths.values()):
        raise C0GateError(f"RGB cache arrays do not align: {lengths}")
    rgb_dim = fusion_config.get("rgb_dim")
    if (
        skeleton_logits.shape != (embedding_rows, 14)
        or skeleton_boundary_logits.shape != (embedding_rows,)
        or not isinstance(rgb_dim, int)
        or rgb_features.shape != (embedding_rows, rgb_dim)
        or availability.shape != (embedding_rows,)
        or fresh.shape != (embedding_rows,)
        or not all(
            np.isfinite(values).all()
            for values in (skeleton_logits, skeleton_boundary_logits, rgb_features)
        )
        or not np.isin(availability, (0, 1)).all()
        or not np.isin(fresh, (0, 1)).all()
    ):
        raise C0GateError("RGB cache expert arrays violate their shape/value contract")
    if not np.array_equal(embedding_labels, rgb_labels) or not np.array_equal(
        embedding_boundaries, rgb_boundaries
    ):
        raise C0GateError("RGB cache targets drifted from the embedding cache")
    temporal_model = _load_temporal_model(temporal_run, temporal_config)
    _validate_temporal_cache(
        temporal_model,
        embedding_values,
        sequence_index["splits"]["train"],
        skeleton_logits,
        skeleton_boundary_logits,
    )

    source_starts = selection_predictions["source_sequence_starts"]
    source_stops = selection_predictions["source_sequence_stops"]
    cached_class = _softmax(
        np.concatenate(
            [skeleton_logits[start:stop] for start, stop in zip(source_starts, source_stops)]
        )
    )
    cached_boundary = _sigmoid(
        np.concatenate(
            [
                skeleton_boundary_logits[start:stop]
                for start, stop in zip(source_starts, source_stops)
            ]
        )
    )
    if not np.allclose(
        cached_class,
        selection_predictions["class_probabilities"],
        rtol=1e-5,
        atol=1e-6,
    ) or not np.allclose(
        cached_boundary,
        selection_predictions["boundary_probabilities"],
        rtol=1e-5,
        atol=1e-6,
    ):
        raise C0GateError("C0 selection predictions differ from the cached skeleton expert")
    decoded = np.concatenate(
        [
            boundary_aware_decode(cached_class[start:stop], cached_boundary[start:stop])
            for start, stop in zip(
                selection_predictions["sequence_starts"],
                selection_predictions["sequence_stops"],
            )
        ]
    )
    if not np.array_equal(decoded, selection_predictions["decoded_class_ids"]):
        raise C0GateError("C0 decoded class ids do not reproduce")

    rgb_train = rgb_cache / "train.npz"
    if fusion_config.get("train_cache_sha256") != sha256(rgb_train):
        raise C0GateError("RGB train-cache hash drifted")

    expected_recordings = set(protocols["RGB"]["fit_recordings"])
    expected_recordings.update(protocols["RGB"]["calibration_recordings"])
    expected_recordings.update(protocols["RGB"]["selection_recordings"])
    recorded_order = fusion_config.get("rgb_recordings")
    expected_order = [
        row["recording"] for row in sequence_index["splits"]["train"]
    ]
    if recorded_order != expected_order:
        raise C0GateError("RGB recording provenance order drifted")
    recorded_hashes = fusion_config.get("rgb_artifact_sha256_by_recording", {})
    if set(recorded_hashes) != expected_recordings:
        raise C0GateError("RGB per-recording provenance is incomplete")
    rgb_stream = Path(fusion_config.get("rgb_stream", ""))
    for recording in expected_order:
        source = live_feature_path(rgb_stream, recording)
        if not source.is_file() or recorded_hashes[recording] != sha256(source):
            raise C0GateError(f"RGB source artifact hash drifted for {recording}")
    return {
        "passes": True,
        "protocol_id": PROTOCOL_ID,
        "embedding_rows": embedding_rows,
        "selection_updates": selection_predictions["rows"],
        "temporal_checkpoint_sha256": temporal_hash,
        "rgb_recordings": len(expected_recordings),
        "protected_final_arrays_opened": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--temporal-run", required=True)
    parser.add_argument("--selection-eval", required=True)
    parser.add_argument("--rgb-cache", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = check_c0(
        args.embeddings, args.temporal_run, args.selection_eval, args.rgb_cache
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
