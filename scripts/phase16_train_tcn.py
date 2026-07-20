"""Train the frozen Phase 16 causal temporal head on cached embeddings."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from har.causal_seg import (
    CHUNK_BODY_UPDATES,
    MEMORY_UPDATES,
    TCN_KERNEL_SIZE,
    CausalTCN,
    RecordingChunkDataset,
    masked_temporal_loss,
    stable_segment_consistency_loss,
)
from har.protocol import (
    CALIBRATION_SUBJECTS,
    CLEAN_PROTOCOL_ID,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
    protocol_contract,
    protocol_partitions,
    validate_split_array_lengths,
)
from har.train import get_device
from har.stream_audit import sha256_file


HIDDEN_DIM = 128
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
EPOCHS = 60
MEMORY_FRAMES = MEMORY_UPDATES * 15
GRID_DILATIONS = {15: (1, 2, 3), 10: (1, 2, 6), 5: (1, 5, 12)}


def temporal_grid(update_stride):
    if update_stride not in GRID_DILATIONS:
        raise ValueError(f"unsupported temporal stride: {update_stride}")
    return MEMORY_FRAMES // update_stride, GRID_DILATIONS[update_stride]


def load_arrays(data, split):
    with np.load(Path(data) / f"{split}.npz", allow_pickle=False) as values:
        version = int(np.asarray(values["artifact_version"]).item())
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    if version != 1 or embeddings.ndim != 2 or embeddings.shape[1] != 256:
        raise ValueError(f"{split}: incompatible embedding artifact")
    return embeddings, labels, boundaries


def load_split(data, split, sequences, memory_updates=MEMORY_UPDATES):
    embeddings, labels, boundaries = load_arrays(data, split)
    return RecordingChunkDataset(
        embeddings,
        labels,
        boundaries,
        sequences,
        warmup=memory_updates,
        body=CHUNK_BODY_UPDATES,
    ), boundaries


def load_training_folds(
    data,
    sequence_index,
    development_protocol=False,
    clean_development_protocol=False,
    memory_updates=MEMORY_UPDATES,
):
    """Load historical train/val data or fit/selection rows from train only."""

    if not (development_protocol or clean_development_protocol):
        train_dataset, train_boundaries = load_split(
            data, "train", sequence_index["splits"]["train"], memory_updates
        )
        val_dataset, _ = load_split(
            data, "val", sequence_index["splits"]["val"], memory_updates
        )
        return train_dataset, val_dataset, train_boundaries, None

    partitions = protocol_partitions(sequence_index)
    embeddings, labels, boundaries = load_arrays(data, "train")
    validate_split_array_lengths(
        sequence_index["splits"]["train"],
        (embeddings, labels, boundaries),
        "train",
    )
    fit = partitions["fit"]
    checkpoint = partitions[
        "calibration" if clean_development_protocol else "selection"
    ]
    return (
        RecordingChunkDataset(
            embeddings, labels, boundaries, fit["sequences"],
            warmup=memory_updates, body=CHUNK_BODY_UPDATES,
        ),
        RecordingChunkDataset(
            embeddings, labels, boundaries, checkpoint["sequences"],
            warmup=memory_updates, body=CHUNK_BODY_UPDATES,
        ),
        boundaries[fit["indices"]],
        (
            clean_protocol_contract(sequence_index)
            if clean_development_protocol
            else protocol_contract(sequence_index)
        ),
    )


def validate_development_embedding(embedding_config, clean=False):
    """Reject embeddings produced by an encoder outside the clean protocol."""

    source_run = Path(embedding_config.get("source_run", ""))
    try:
        source_config = json.loads((source_run / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("development embedding source config is unavailable") from exc
    source_protocol = source_config.get("protocol", {})
    expected = {
        "protocol_id": CLEAN_PROTOCOL_ID if clean else PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "checkpoint_role": "calibration" if clean else "selection",
        "final_used_for_training_or_checkpointing": False,
    }
    if any(source_protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "development embeddings require a clean subject-protocol endpoint encoder"
        )


def evaluate(model, loader, device, boundary_pos_weight, consistency_weight=0.0):
    model.eval()
    total_loss = class_loss = boundary_loss = positions = 0.0
    correct = 0
    with torch.no_grad():
        for features, labels, boundaries, mask in loader:
            features = features.to(device)
            labels = labels.to(device)
            boundaries = boundaries.to(device)
            mask = mask.to(device)
            class_logits, boundary_logits = model(features)
            loss, class_value, boundary_value = masked_temporal_loss(
                class_logits,
                boundary_logits,
                labels,
                boundaries,
                mask,
                boundary_pos_weight,
            )
            consistency = stable_segment_consistency_loss(
                class_logits, labels, boundaries, mask
            )
            loss = loss + consistency_weight * consistency
            count = int(mask.sum())
            total_loss += loss.item() * count
            class_loss += class_value.item() * count
            boundary_loss += boundary_value.item() * count
            correct += int((class_logits.argmax(-1)[mask] == labels[mask]).sum())
            positions += count
    return {
        "loss": total_loss / positions,
        "class_loss": class_loss / positions,
        "boundary_loss": boundary_loss / positions,
        "class_accuracy": correct / positions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument(
        "--development-protocol",
        action="store_true",
        help="fit frozen subjects and checkpoint on P15/P16 without loading val",
    )
    parser.add_argument(
        "--clean-development-protocol",
        action="store_true",
        help="fit frozen subjects and checkpoint on P13/P14 calibration only",
    )
    args = parser.parse_args()
    if args.development_protocol and args.clean_development_protocol:
        parser.error("development protocol modes are mutually exclusive")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.consistency_weight < 0:
        parser.error("--consistency-weight must be nonnegative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    update_stride = int(embedding_config.get("stride", 0))
    memory_updates, dilations = temporal_grid(update_stride)
    if not embedding_config.get("encoder_frozen"):
        raise ValueError("Phase 16 temporal training requires frozen embeddings")
    if args.development_protocol or args.clean_development_protocol:
        validate_development_embedding(
            embedding_config, clean=args.clean_development_protocol
        )
    classes = json.loads((data / "classes.json").read_text())
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase 16 class contract drifted")
    index = json.loads((data / "sequence_index.json").read_text())
    train_dataset, val_dataset, train_boundaries, development_contract = (
        load_training_folds(
            data,
            index,
            args.development_protocol,
            args.clean_development_protocol,
            memory_updates,
        )
    )
    positives = float(train_boundaries.sum())
    if positives <= 0:
        raise ValueError("training split has no transition targets")
    boundary_pos_weight = (len(train_boundaries) - positives) / positives

    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        train_dataset.sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=generator,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    device = get_device()
    model = CausalTCN(
        num_classes=len(classes),
        input_dim=256,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        dilations=dilations,
        expected_memory_updates=memory_updates,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    config = {
        "data": args.data,
        "seed": args.seed,
        "num_classes": len(classes),
        "input_dim": 256,
        "hidden_dim": HIDDEN_DIM,
        "layers": 3,
        "kernel_size": TCN_KERNEL_SIZE,
        "dilations": list(dilations),
        "dropout": DROPOUT,
        "memory_updates": memory_updates,
        "memory_frames": MEMORY_FRAMES,
        "update_stride": update_stride,
        "warmup_updates": memory_updates,
        "body_updates": CHUNK_BODY_UPDATES,
        "transition_sample_weight": 2.0,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": args.epochs,
        "boundary_pos_weight": boundary_pos_weight,
        "checkpoint_metric": (
            f"{development_contract['checkpoint_role']}_class_ce_plus_weighted_boundary_bce"
            if development_contract is not None
            else "val_class_ce_plus_weighted_boundary_bce"
        ),
        "consistency_weight": args.consistency_weight,
        "decoder_sustain_updates": max(1, round(30 / update_stride)),
        "decoder_refractory_updates": max(1, round(15 / update_stride)),
        "device": str(device),
        "embedding_config": embedding_config,
        "embedding_artifact_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
    }
    if development_contract is not None:
        config["protocol"] = development_contract
    (out / "config.json").write_text(json.dumps(config, indent=2))

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        started = time.time()
        total_loss = class_loss = boundary_loss = positions = 0.0
        correct = 0
        for features, labels, boundaries, mask in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            boundaries = boundaries.to(device)
            mask = mask.to(device)
            optimizer.zero_grad()
            class_logits, boundary_logits = model(features)
            loss, class_value, boundary_value = masked_temporal_loss(
                class_logits,
                boundary_logits,
                labels,
                boundaries,
                mask,
                boundary_pos_weight,
            )
            consistency = stable_segment_consistency_loss(
                class_logits, labels, boundaries, mask
            )
            loss = loss + args.consistency_weight * consistency
            loss.backward()
            optimizer.step()
            count = int(mask.sum())
            total_loss += loss.item() * count
            class_loss += class_value.item() * count
            boundary_loss += boundary_value.item() * count
            correct += int((class_logits.argmax(-1)[mask] == labels[mask]).sum())
            positions += count
        train_row = {
            "loss": total_loss / positions,
            "class_loss": class_loss / positions,
            "boundary_loss": boundary_loss / positions,
            "class_accuracy": correct / positions,
        }
        val_row = evaluate(
            model,
            val_loader,
            device,
            boundary_pos_weight,
            args.consistency_weight,
        )
        row = {
            "epoch": epoch,
            "train": train_row,
            "val": val_row,
            "seconds": time.time() - started,
        }
        history.append(row)
        if val_row["loss"] < best_loss:
            best_loss = val_row["loss"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch:02d} train {train_row['loss']:.4f} "
            f"val {val_row['loss']:.4f} acc {val_row['class_accuracy']:.4f} "
            f"best {best_loss:.4f} {row['seconds']:.1f}s"
        )
    torch.save(model.state_dict(), out / "last.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()
