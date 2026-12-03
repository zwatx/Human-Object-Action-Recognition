#!/usr/bin/env python3
"""Train matched causal heads on fit recordings and save development scores."""

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from build_backbone_ablation_cache import validate_recordings
from har.causal_seg import CausalTCN, RecordingChunkDataset, endpoint_targets
from har.evidence import sha256_file, write_once_json
from s3_campaign import CHECKPOINT_RECORDINGS


def recording_split(recordings):
    checkpoint_names = set(CHECKPOINT_RECORDINGS)
    fit, checkpoint, calibration = [], [], []
    for row in recordings:
        if row["role"] == "evaluation":
            calibration.append(row)
        elif row["recording"] in checkpoint_names:
            checkpoint.append(row)
        else:
            fit.append(row)
    if {row["recording"] for row in checkpoint} != checkpoint_names or not fit or not calibration:
        raise ValueError("fit-internal checkpoint split changed")
    return fit, checkpoint, calibration


def select_rows(array, recordings):
    return np.concatenate([array[row["start"]:row["stop"]] for row in recordings])


def feature_matrix(skeleton, appearance, recordings, mode):
    """Build inputs independently per recording using current and earlier rows."""
    if mode == "current":
        return skeleton
    pieces = []
    for row in recordings:
        start, stop = row["start"], row["stop"]
        current = skeleton[start:stop]
        indices = np.arange(len(current))
        if mode == "pooled":
            cumulative = np.concatenate([np.zeros_like(current[:1]), np.cumsum(current, axis=0, dtype=np.float64)])
            blocks = [current]
            for span in (3, 12):
                left = np.maximum(0, indices + 1 - span)
                blocks.append((cumulative[indices + 1] - cumulative[left]) / (indices + 1 - left)[:, None])
        elif mode in ("previous", "difference"):
            previous = current[np.maximum(0, indices - 1)]
            blocks = [current, previous if mode == "previous" else current - previous]
        elif mode in ("appearance", "delayed_appearance"):
            delay = 12 if mode == "delayed_appearance" else 0
            blocks = [current, appearance[start + np.maximum(0, indices - delay)]]
        else:
            raise ValueError(f"unsupported input features: {mode}")
        pieces.append(np.concatenate(blocks, axis=1))
    return np.concatenate(pieces).astype(np.float32)


def make_model(condition, plan, input_dim, class_count):
    dilations, kernel = {
        "none": ((1, 1, 1), 1),
        "short": ((1, 1, 1), 3),
        "long": ((1, 2, 3), 3),
    }[condition["history"]]
    memory = (kernel - 1) * sum(dilations)
    return CausalTCN(
        class_count, input_dim=input_dim, hidden_dim=plan["hidden_dim"],
        dropout=plan["dropout"], dilations=dilations, kernel_size=kernel,
        expected_memory_updates=memory,
    )


def chunk_tensors(features, labels, boundaries, recordings, memory):
    dataset = RecordingChunkDataset(
        features, labels, boundaries, recordings, warmup=memory, pad_recording_start=False
    )
    return tuple(torch.stack(column) for column in zip(*dataset)), dataset.sample_weights


def loss_batch(model, batch, boundary_weight, class_adjustment=None):
    features, labels, boundaries, mask = batch
    class_logits, boundary_logits = model(features)
    if class_adjustment is not None:
        class_logits = class_logits + class_adjustment
    return F.cross_entropy(class_logits[mask], labels[mask]) + F.binary_cross_entropy_with_logits(
        boundary_logits[mask], boundaries[mask], pos_weight=boundary_weight
    )


def fit_head(plan, condition, seed, arrays, recordings, splits):
    started = time.monotonic()
    torch.manual_seed(seed)
    fit, checkpoint, calibration = splits
    skeleton, appearance, labels, boundaries = arrays
    features = feature_matrix(skeleton, appearance, recordings, condition["features"])
    fit_features = select_rows(features, fit)
    mean = fit_features.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(fit_features.std(0, dtype=np.float64), 1e-4).astype(np.float32)
    features = (features - mean) / scale
    model = make_model(condition, plan, features.shape[1], 14)
    train, weights = chunk_tensors(features, labels, boundaries, fit, model.memory_updates)
    validate, _ = chunk_tensors(features, labels, boundaries, checkpoint, model.memory_updates)
    fit_counts = np.bincount(select_rows(labels, fit), minlength=14)
    fit_boundary = select_rows(boundaries, fit)
    positives = int(fit_boundary.sum())
    boundary_weight = torch.tensor((len(fit_boundary) - positives) / positives, dtype=torch.float32)
    prior = (fit_counts + 1) / (fit_counts.sum() + len(fit_counts))
    adjustment = torch.as_tensor(condition["prior_strength"] * np.log(prior), dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=plan["learning_rate"], weight_decay=plan["weight_decay"]
    )
    generator = torch.Generator().manual_seed(seed)
    batch_size = plan["batch_size"]
    history = []
    best_loss = float("inf")
    for epoch in range(plan["epochs"]):
        model.train()
        draw = torch.multinomial(weights, len(weights), replacement=True, generator=generator)
        epoch_train = 0.0
        for ids in draw.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_batch(model, tuple(tensor[ids] for tensor in train), boundary_weight, adjustment)
            loss.backward()
            optimizer.step()
            epoch_train += loss.item() * len(ids)
        model.eval()
        with torch.inference_mode():
            total_loss = 0.0
            total_rows = 0
            for start in range(0, len(validate[0]), batch_size):
                batch = tuple(value[start:start + batch_size] for value in validate)
                rows = int(batch[-1].sum())
                total_loss += loss_batch(model, batch, boundary_weight).item() * rows
                total_rows += rows
            val_loss = total_loss / total_rows
        if not np.isfinite(val_loss) or not np.isfinite(epoch_train):
            raise ValueError(f"nonfinite training at epoch {epoch}")
        history.append({"train_loss": epoch_train / len(weights), "checkpoint_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    logits, boundary_scores = [], []
    with torch.inference_mode():
        for row in calibration:
            logits_i, boundary_i = model(torch.from_numpy(features[row["start"]:row["stop"]]).unsqueeze(0))
            logits.append(logits_i[0].numpy())
            boundary_scores.append(boundary_i[0].sigmoid().numpy())

    result = {
        "parameters": sum(value.numel() for value in model.parameters()),
        "feature_dimensions": features.shape[1],
        "memory_updates": model.memory_updates,
        "best_epoch": best_epoch,
        "fit_class_counts": fit_counts.tolist(),
        "gradient_recordings": [row["recording"] for row in fit],
        "checkpoint_recordings": [row["recording"] for row in checkpoint],
        "calibration_recordings": [row["recording"] for row in calibration],
        "elapsed_seconds": time.monotonic() - started,
        "history": history,
    }
    return result, best_state, {
        "logits": np.concatenate(logits), "boundary": np.concatenate(boundary_scores),
        "labels": select_rows(labels, calibration), "feature_mean": mean, "feature_scale": scale,
    }


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    plan = json.loads(args.plan.read_text())
    if args.backbone not in plan["backbones"]:
        raise ValueError("backbone is outside the registered comparison")
    manifest_hash = sha256_file(args.manifest)
    payload_receipt_path = args.manifest.parent.parent / "payload_receipt.json"
    if sha256_file(payload_receipt_path) != plan["payload_receipt_sha256"]:
        raise ValueError("benchmark payload receipt changed")
    payload_receipt = json.loads(payload_receipt_path.read_text())
    if manifest_hash != payload_receipt["files"]["reference/manifest.json"]:
        raise ValueError("reference manifest changed")
    manifest = json.loads(args.manifest.read_text())
    validate_recordings(manifest)
    splits = recording_split(manifest["recordings"])
    embedding_receipt = json.loads((args.embeddings / "receipt.json").read_text())
    plan_hash = sha256_file(args.plan)
    if (
        embedding_receipt["plan_sha256"] != plan_hash
        or embedding_receipt["payload_receipt_sha256"] != plan["payload_receipt_sha256"]
        or embedding_receipt["protected_final_opened"] is not False
    ):
        raise ValueError("frozen embedding plan or protocol changed")
    embedding = args.embeddings / f"embeddings_s{args.backbone}.npy"
    embedding_hash = sha256_file(embedding)
    if embedding_hash != embedding_receipt["embedding_sha256"][embedding.name]:
        raise ValueError("frozen embedding bytes changed")
    reference_dir = args.manifest.parent
    files = ("appearance_features.f32", "labels.i32")
    for filename in files:
        if sha256_file(reference_dir / filename) != manifest["receipts"][filename]:
            raise ValueError(f"reference input changed: {filename}")

    skeleton = np.load(embedding, allow_pickle=False)
    labels = np.fromfile(reference_dir / "labels.i32", dtype="<i4").astype(np.int64)
    appearance = np.fromfile(reference_dir / "appearance_features.f32", dtype="<f4").reshape(len(labels), 64)
    boundaries = np.empty(len(labels), dtype=np.float32)
    # The exact transition target includes transitions between updates.
    if set(manifest["provenance"]["source_receipts"]) != {row["recording"] for row in manifest["recordings"]}:
        raise ValueError("stream receipt coverage changed")
    for row in manifest["recordings"]:
        recording = row["recording"]
        path = args.streams / f"{recording}.npz"
        if sha256_file(path) != manifest["provenance"]["source_receipts"][recording]["stream_sha256"]:
            raise ValueError(f"stream receipt changed: {recording}")
        with np.load(path, allow_pickle=False) as stream:
            current_labels, current_boundaries = endpoint_targets(stream["gt"], stream["ends"], 13)
        selected = slice(row["start"], row["stop"])
        if not np.array_equal(labels[selected], current_labels):
            raise ValueError(f"exact stream labels disagree with cached labels: {recording}")
        boundaries[selected] = current_boundaries

    root = args.out / f"backbone_s{args.backbone}"
    root.mkdir(parents=True, exist_ok=True)
    for condition in plan["conditions"]:
        for seed in plan["head_seeds"]:
            destination = root / f"{condition['name']}_s{seed}"
            contract = {
                "plan_sha256": plan_hash,
                "manifest_sha256": manifest_hash,
                "embedding_sha256": embedding_hash,
                "trainer_sha256": sha256_file(Path(__file__)),
                "causal_seg_sha256": sha256_file(Path(__file__).resolve().parents[1] / "src/har/causal_seg.py"),
                "backbone": args.backbone,
                "seed": seed,
                "condition": condition,
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "cpu_threads": args.threads,
                "protected_final_opened": False,
            }
            if destination.exists():
                saved = json.loads((destination / "report.json").read_text())
                if saved["contract"] != contract or any(
                    sha256_file(destination / name) != digest for name, digest in saved["artifacts"].items()
                ):
                    raise ValueError(f"completed run changed: {destination}")
                continue
            print(f"start {destination}", flush=True)
            result, weights, scores = fit_head(
                plan, condition, seed, (skeleton, appearance, labels, boundaries), manifest["recordings"], splits
            )
            with tempfile.TemporaryDirectory(dir=root) as staging:
                ready = Path(staging) / "result"
                ready.mkdir()
                torch.save(weights, ready / "head.pt")
                np.savez_compressed(ready / "scores.npz", **scores)
                write_once_json(ready / "report.json", {
                    **result, "contract": contract,
                    "artifacts": {name: sha256_file(ready / name) for name in ("head.pt", "scores.npz")},
                })
                os.rename(ready, destination)
            print(f"finish {destination} ({result['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "manifest", "embeddings", "streams", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--backbone", type=int, required=True)
    parser.add_argument("--threads", type=int, default=3)
    run(parser.parse_args())
