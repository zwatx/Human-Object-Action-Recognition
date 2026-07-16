#!/usr/bin/env python3
"""Train the Phase 18 previous-state logit-adjustment diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from har.causal_seg import (
    CHUNK_BODY_UPDATES,
    MEMORY_UPDATES,
    TCN_DILATIONS,
    TCN_KERNEL_SIZE,
    CausalTCN,
    RecordingChunkDataset,
    boundary_aware_decode,
    endpoint_targets,
    masked_temporal_loss,
)
from har.long_tail import (
    adjust_training_logits,
    build_transition_eligibility,
    build_transition_matrix,
    count_fit_segments,
    previous_endpoint_states,
)
from har.protocol import (
    PROTOCOL_ID,
    protocol_contract,
    protocol_partitions,
    validate_split_array_lengths,
)
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device
from phase16_train_tcn import (
    BATCH_SIZE,
    DROPOUT,
    EPOCHS,
    HIDDEN_DIM,
    LEARNING_RATE,
    WEIGHT_DECAY,
    load_arrays,
)
from phase17_cache_temporal_tokens import validate_source_run


ARTIFACT_VERSION = 1
EXPERIMENT = "single_activity_previous_state_la"
MODEL_NAME = "previous_state_temporal_logit_adjustment"
REGISTERED_TAU = 0.5
VARIANTS = ("ce", "frequency_only", "previous_state")
RARE_ACTION_LABELS = (
    "Take subsystem",
    "Put down measuring rod",
    "Take measuring rod",
    "Put down subsystem",
    "Consult sheets",
)
RARE_ACTION_IDS = (11, 7, 6, 12, 0)
EVAL_CHUNK_UPDATES = 24


def _json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _safe_stream_path(source_data, relative):
    root = Path(source_data).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"source stream escapes the data root: {relative}")
    return path


def registered_rare_action_ids(classes):
    if len(classes) != 14 or classes[-1].get("label") != "background":
        raise ValueError("Phase 18 requires 13 actions plus final background")
    labels = [row.get("label") for row in classes]
    if len(labels) != len(set(labels)):
        raise ValueError("class labels must be unique")
    missing = [label for label in RARE_ACTION_LABELS if label not in labels]
    if missing:
        raise ValueError(f"registered rare-action labels are missing: {missing}")
    ids = [labels.index(label) for label in RARE_ACTION_LABELS]
    if ids != list(RARE_ACTION_IDS) or any(
        row.get("id") != index for index, row in enumerate(classes)
    ):
        raise ValueError("registered rare-action class ids drifted")
    return ids


def validate_artifact(data, seed):
    data = Path(data).resolve()
    index_path = data / "sequence_index.json"
    index = json.loads(index_path.read_text())
    expected_protocol = protocol_contract(index)
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    if (
        not embedding_config.get("encoder_frozen")
        or embedding_config.get("embedding_dim") != 256
        or embedding_config.get("protocol") != expected_protocol
        or embedding_config.get("sequence_index_sha256") != sha256_file(index_path)
    ):
        raise ValueError("embedding artifact does not satisfy the clean protocol")
    if (data / "val.npz").exists():
        raise ValueError("clean Phase 18 embeddings must not cache the final split")
    source_run = Path(embedding_config.get("source_run", "")).resolve()
    source_data = Path(embedding_config.get("source_data", "")).resolve()
    source_config = validate_source_run(source_run, source_data, index)
    if source_config.get("seed") != seed:
        raise ValueError("diagnostic seed must match the endpoint encoder seed")
    checkpoint = Path(embedding_config.get("source_checkpoint", "")).resolve()
    if (
        checkpoint != (source_run / "best.pt").resolve()
        or embedding_config.get("source_checkpoint_sha256") != sha256_file(checkpoint)
    ):
        raise ValueError("embedding checkpoint provenance drifted")
    classes = json.loads((data / "classes.json").read_text())
    registered_rare_action_ids(classes)
    return embedding_config, index, protocol_partitions(index), classes


def derive_fit_statistics(source_data, fit_sequences, labels, num_classes, background_id):
    timelines = []
    endpoints = []
    previous = np.full(len(labels), background_id, dtype=np.int64)
    source_hashes = []
    for sequence in fit_sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        path = _safe_stream_path(source_data, sequence["stream"])
        with np.load(path, allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"], dtype=np.int64)
            ends = np.asarray(stream["ends"], dtype=np.int64)
        expected, _ = endpoint_targets(gt, ends, background_id)
        if len(expected) != stop - start or not np.array_equal(labels[start:stop], expected):
            raise ValueError(f"{sequence['recording']}: cached endpoint labels drifted")
        timelines.append(gt)
        endpoints.append(expected)
        previous[start:stop] = previous_endpoint_states(
            expected,
            [{"start": 0, "stop": len(expected)}],
            background_id,
            num_classes,
        )
        source_hashes.append(
            {
                "recording": sequence["recording"],
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )
    counts = count_fit_segments(timelines, num_classes, background_id)
    eligibility = build_transition_eligibility(
        timelines, endpoints, num_classes, background_id
    )
    statistics = {
        "fit_recordings": [row["recording"] for row in fit_sequences],
        "segment_counts": counts.tolist(),
        "previous_state_eligibility": eligibility.astype(int).tolist(),
        "source_streams": source_hashes,
    }
    return previous, counts, eligibility, statistics, _json_sha256(statistics)


class LongTailChunkDataset(RecordingChunkDataset):
    def __init__(self, embeddings, labels, boundaries, previous, sequences):
        super().__init__(embeddings, labels, boundaries, sequences)
        self.previous = torch.as_tensor(previous, dtype=torch.long)
        if self.previous.shape != self.labels.shape:
            raise ValueError("previous states must align with endpoint labels")

    def __getitem__(self, index):
        features, labels, boundaries, mask = super().__getitem__(index)
        prior = torch.zeros_like(labels)
        source_start, source_stop, destination_start, destination_stop = (
            self.chunk_copy_range(index)
        )
        prior[destination_start:destination_stop] = self.previous[
            source_start:source_stop
        ]
        return features, labels, boundaries, prior, mask


def variant_contract(variant, counts, eligibility):
    if variant not in VARIANTS:
        raise ValueError(f"unknown Phase 18 variant: {variant}")
    if variant == "frequency_only":
        matrix = build_transition_matrix(counts, np.ones_like(eligibility, dtype=bool))
    else:
        matrix = build_transition_matrix(counts, eligibility)
    return matrix, 0.0 if variant == "ce" else REGISTERED_TAU


def run_epoch(model, loader, device, boundary_pos_weight, matrix, tau, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {
        key: 0.0
        for key in (
            "optimization_loss",
            "raw_loss",
            "raw_class_loss",
            "boundary_loss",
        )
    }
    correct = positions = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, labels, boundaries, previous, mask in loader:
            features, labels, boundaries, previous, mask = (
                value.to(device) for value in (features, labels, boundaries, previous, mask)
            )
            if training:
                optimizer.zero_grad()
            logits, boundary_logits = model(features)
            raw_loss, raw_class, boundary_loss = masked_temporal_loss(
                logits, boundary_logits, labels, boundaries, mask, boundary_pos_weight
            )
            adjusted = adjust_training_logits(logits, previous, matrix, tau)
            if adjusted is logits:
                optimization_loss = raw_loss
            else:
                optimization_loss, _, _ = masked_temporal_loss(
                    adjusted,
                    boundary_logits,
                    labels,
                    boundaries,
                    mask,
                    boundary_pos_weight,
                )
            if training:
                optimization_loss.backward()
                optimizer.step()
            count = int(mask.sum())
            values = (optimization_loss, raw_loss, raw_class, boundary_loss)
            for key, value in zip(totals, values):
                totals[key] += float(value.detach()) * count
            correct += int((logits.argmax(-1)[mask] == labels[mask]).sum())
            positions += count
    if not positions:
        raise ValueError("epoch has no supervised positions")
    return {
        **{key: value / positions for key, value in totals.items()},
        "class_accuracy": correct / positions,
    }


def infer_selection(model, embeddings, sequences, device):
    class_sequences, boundary_sequences = [], []
    model.eval()
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            recording = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            class_parts, boundary_parts, state = [], [], None
            for chunk_start in range(0, recording.shape[1], EVAL_CHUNK_UPDATES):
                class_logits, boundary_logits, state = model.forward_stream(
                    recording[:, chunk_start : chunk_start + EVAL_CHUNK_UPDATES], state
                )
                class_parts.append(class_logits)
                boundary_parts.append(boundary_logits)
            class_sequences.append(
                torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy()
            )
            boundary_sequences.append(
                torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy()
            )
    return class_sequences, boundary_sequences


def _write_prediction_artifact(path, arrays):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--tau", type=float, default=REGISTERED_TAU)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.tau != REGISTERED_TAU:
        parser.error(f"Phase 18 registers exactly tau={REGISTERED_TAU}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data, out = Path(args.data).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    embedding_config, index, partitions, classes = validate_artifact(data, args.seed)
    embeddings, labels, boundaries = load_arrays(data, "train")
    validate_split_array_lengths(
        index["splits"]["train"], (embeddings, labels, boundaries), "train"
    )
    source_data = Path(embedding_config["source_data"]).resolve()
    background_id = len(classes) - 1
    previous, counts, eligibility, statistics, statistics_hash = derive_fit_statistics(
        source_data,
        partitions["fit"]["sequences"],
        labels,
        len(classes),
        background_id,
    )
    rare_ids = registered_rare_action_ids(classes)
    matrix, effective_tau = variant_contract(args.variant, counts, eligibility)

    fit_dataset = LongTailChunkDataset(
        embeddings, labels, boundaries, previous, partitions["fit"]["sequences"]
    )
    selection_dataset = LongTailChunkDataset(
        embeddings,
        labels,
        boundaries,
        previous,
        partitions["selection"]["sequences"],
    )
    fit_indices = partitions["fit"]["indices"]
    positives = float(boundaries[fit_indices].sum())
    if positives <= 0:
        raise ValueError("fit fold has no transition targets")
    boundary_pos_weight = (len(fit_indices) - positives) / positives
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        fit_dataset.sample_weights,
        len(fit_dataset),
        replacement=True,
        generator=generator,
    )
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        generator=generator,
    )
    selection_loader = DataLoader(
        selection_dataset, batch_size=args.batch_size, shuffle=False
    )
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = CausalTCN(len(classes), 256, HIDDEN_DIM, DROPOUT).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    training_contract = {
        "architecture": "CausalTCN",
        "input_dim": 256,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "dilations": list(TCN_DILATIONS),
        "kernel_size": TCN_KERNEL_SIZE,
        "memory_updates": MEMORY_UPDATES,
        "body_updates": CHUNK_BODY_UPDATES,
        "transition_sample_weight": 2.0,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "boundary_pos_weight": boundary_pos_weight,
    }
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "model": MODEL_NAME,
        "not_a_gtla_reproduction": True,
        "variant": args.variant,
        "registered_tau": REGISTERED_TAU,
        "effective_tau": effective_tau,
        "seed": args.seed,
        "data": str(data),
        "protocol": protocol_contract(index),
        "training_contract": training_contract,
        "fit_statistics": statistics,
        "fit_statistics_sha256": statistics_hash,
        "registered_rare_action_labels": list(RARE_ACTION_LABELS),
        "registered_rare_action_ids": rare_ids,
        "transition_matrix": matrix.tolist(),
        "embedding_config": embedding_config,
        "input_provenance": {
            "train_npz_sha256": sha256_file(data / "train.npz"),
            "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
            "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        },
        "checkpoint_metric": "selection_raw_ce_plus_boundary_bce",
        "training_logit_adjustment_only": True,
        "raw_logits_used_for_inference": True,
        "final_used_for_training_or_checkpointing": False,
        "device": str(device),
    }
    atomic_write_json(out / "config.json", config)

    history, best_loss, best_epoch = [], float("inf"), -1
    for epoch in range(args.epochs):
        started = time.time()
        fit_row = run_epoch(
            model, fit_loader, device, boundary_pos_weight, matrix, effective_tau, optimizer
        )
        selection_row = run_epoch(
            model, selection_loader, device, boundary_pos_weight, matrix, 0.0
        )
        row = {
            "epoch": epoch,
            "fit": fit_row,
            "selection": selection_row,
            "seconds": time.time() - started,
        }
        history.append(row)
        if selection_row["raw_loss"] < best_loss:
            best_loss, best_epoch = selection_row["raw_loss"], epoch
            torch.save(model.state_dict(), out / "best.pt")
        atomic_write_json(out / "history.json", history)
        print(
            f"epoch {epoch:02d} fit {fit_row['optimization_loss']:.4f} "
            f"select {selection_row['raw_loss']:.4f} "
            f"acc {selection_row['class_accuracy']:.4f} best {best_loss:.4f}"
        )
    torch.save(model.state_dict(), out / "last.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    selection_sequences = partitions["selection"]["sequences"]
    class_sequences, boundary_sequences = infer_selection(
        model, embeddings, selection_sequences, device
    )
    family_of = load_family_map(source_data, classes[:-1])
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        selection_sequences,
        class_sequences,
        boundary_sequences,
        boundaries,
        len(classes) - 1,
        family_of,
        background_id,
    )
    lengths = [int(row["stop"]) - int(row["start"]) for row in selection_sequences]
    selected_labels = np.concatenate(
        [labels[int(row["start"]) : int(row["stop"])] for row in selection_sequences]
    )
    selected_boundaries = np.concatenate(
        [boundaries[int(row["start"]) : int(row["stop"])] for row in selection_sequences]
    )
    flat_classes = np.concatenate(class_sequences)
    flat_boundaries = np.concatenate(boundary_sequences)
    decoded = np.concatenate(
        [boundary_aware_decode(c, b) for c, b in zip(class_sequences, boundary_sequences)]
    )
    prediction_path = out / "selection_predictions.npz"
    _write_prediction_artifact(
        prediction_path,
        {
            "artifact_version": np.int64(ARTIFACT_VERSION),
            "class_probabilities": flat_classes.astype(np.float32, copy=False),
            "boundary_probabilities": flat_boundaries.astype(np.float32, copy=False),
            "decoded_class_ids": decoded.astype(np.int64, copy=False),
            "target_class_ids": selected_labels.astype(np.int64, copy=False),
            "boundary_targets": selected_boundaries.astype(np.float32, copy=False),
            "sequence_starts": np.cumsum([0] + lengths[:-1], dtype=np.int64),
            "sequence_stops": np.cumsum(lengths, dtype=np.int64),
            "source_sequence_starts": np.asarray([row["start"] for row in selection_sequences]),
            "source_sequence_stops": np.asarray([row["stop"] for row in selection_sequences]),
            "sequence_recordings": np.asarray([row["recording"] for row in selection_sequences]),
            "background_id": np.int64(background_id),
        },
    )
    config["best_epoch"] = best_epoch
    config["best_selection_raw_loss"] = best_loss
    atomic_write_json(out / "config.json", config)
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "model": MODEL_NAME,
        "not_a_gtla_reproduction": True,
        "variant": args.variant,
        "seed": args.seed,
        "registered_tau": REGISTERED_TAU,
        "effective_tau": effective_tau,
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol_contract(index),
        "split": "train_subject_selection",
        "dataset": "inhard",
        "data": str(source_data),
        "embedding_data": str(data),
        "window": 45,
        "stride": 15,
        "causal_memory_updates": MEMORY_UPDATES,
        "sustain": 2,
        "boundary_threshold": 0.5,
        "decoder_sustain": 2,
        "decoder_refractory_updates": 1,
        "recordings": len(selection_sequences),
        "training_logit_adjustment_only": True,
        "raw_logits_used_for_inference": True,
        "final_used_for_training_or_checkpointing": False,
        "fit_statistics_sha256": statistics_hash,
        "registered_rare_action_labels": list(RARE_ACTION_LABELS),
        "registered_rare_action_ids": rare_ids,
        "training_contract": training_contract,
        "input_provenance": config["input_provenance"],
        "config_artifact": {"path": "config.json", "sha256": sha256_file(out / "config.json")},
        "checkpoint_artifact": {"path": "best.pt", "sha256": sha256_file(out / "best.pt")},
        "prediction_artifact": {
            "path": prediction_path.name,
            "sha256": sha256_file(prediction_path),
            "updates": len(selected_labels),
        },
        "best_epoch": best_epoch,
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    atomic_write_json(out / "selection_report.json", report)
    print("wrote", out)


if __name__ == "__main__":
    main()
