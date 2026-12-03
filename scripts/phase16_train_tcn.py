"""Train the frozen Phase 16 causal temporal head on cached embeddings."""

import argparse
import json
import os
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
MIN_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 10
MEMORY_FRAMES = MEMORY_UPDATES * 15
GRID_DILATIONS = {15: (1, 2, 3), 10: (1, 2, 6), 5: (1, 5, 12)}
DEFAULT_TARGET_CLASS_IDS = (2, 3, 8, 9)


def temporal_grid(update_stride):
    if update_stride not in GRID_DILATIONS:
        raise ValueError(f"unsupported temporal stride: {update_stride}")
    return MEMORY_FRAMES // update_stride, GRID_DILATIONS[update_stride]


def resolve_device(name):
    """Resolve an explicit training device without silently falling back."""

    if name == "auto":
        return get_device()
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    return torch.device(name)


def parse_target_class_ids(value, num_classes):
    """Parse a stable, unique action-class list for the weighted objective."""

    if isinstance(value, str):
        try:
            values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
        except ValueError as exc:
            raise ValueError("target class ids must be comma-separated integers") from exc
    elif len(value) == 1 and isinstance(value[0], str) and "," in value[0]:
        return parse_target_class_ids(value[0], num_classes)
    else:
        values = tuple(int(item) for item in value)
    if not values:
        raise ValueError("at least one target class id is required")
    if len(set(values)) != len(values):
        raise ValueError("target class ids must be unique")
    if any(class_id < 0 or class_id >= num_classes - 1 for class_id in values):
        raise ValueError("target class ids must refer to action classes")
    return values


def target_position_weights(labels, target_class_ids, target_weight):
    """Return per-position CE weights while leaving boundary BCE unchanged."""

    if target_weight < 1.0:
        raise ValueError("target weight must be at least 1.0")
    weights = torch.ones_like(labels, dtype=torch.float32)
    if target_weight != 1.0:
        selected = torch.zeros_like(labels, dtype=torch.bool)
        for class_id in target_class_ids:
            selected |= labels.eq(class_id)
        weights[selected] = target_weight
    return weights


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def _atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def training_resume_contract(
    args,
    data,
    out,
    target_class_ids,
    update_stride,
    development_contract,
    device,
):
    """Bind resumable state to every behavior-affecting campaign input."""

    input_artifacts = {
        name: sha256_file(data / name)
        for name in (
            "train.npz",
            "sequence_index.json",
            "classes.json",
            "embedding_config.json",
        )
    }
    if development_contract is None and (data / "val.npz").is_file():
        input_artifacts["val.npz"] = sha256_file(data / "val.npz")
    return {
        "artifact_version": 1,
        "data": str(data.resolve()),
        "out": str(out.resolve()),
        "seed": args.seed,
        "epochs": args.epochs,
        "min_epochs": args.min_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "consistency_weight": args.consistency_weight,
        "target_class_ids": list(target_class_ids),
        "target_weight": args.target_weight,
        "device": str(device),
        "update_stride": update_stride,
        "memory_updates": MEMORY_FRAMES // update_stride,
        "dilations": list(GRID_DILATIONS[update_stride]),
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "input_artifacts": input_artifacts,
        "protocol_id": None
        if development_contract is None
        else development_contract["protocol_id"],
    }


def save_training_state(
    path,
    model,
    optimizer,
    history,
    epoch,
    sampler_generator,
    device,
    contract,
    early_stopping,
):
    """Atomically save exact epoch-boundary temporal training state."""

    state = {
        "artifact_version": 1,
        "contract": contract,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "sampler_generator_state": sampler_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "early_stopping": dict(early_stopping),
        "best_checkpoint_sha256": sha256_file(Path(contract["out"]) / "best.pt"),
    }
    if device.type == "cuda":
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["mps_rng_state"] = torch.mps.get_rng_state()
    _atomic_torch_save(state, path)


def resume_contract_matches(stored, expected):
    if not isinstance(stored, dict):
        return False
    # Older development checkpoints recorded a digest of an unused val split.
    # Ignore only that historical field, without reopening the protected file.
    inputs = stored.get("input_artifacts")
    if expected.get("protocol_id") is not None and isinstance(inputs, dict):
        stored = {**stored, "input_artifacts": {name: value for name, value in inputs.items() if name != "val.npz"}}
    return stored == expected


def load_training_state(
    path,
    model,
    optimizer,
    sampler_generator,
    device,
    contract,
):
    """Restore a state from :func:`save_training_state` exactly."""

    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("artifact_version") != 1 or not resume_contract_matches(state.get("contract"), contract):
        raise ValueError("resume state does not match the temporal run contract")
    best_checkpoint = Path(contract["out"]) / "best.pt"
    if (
        not best_checkpoint.is_file()
        or sha256_file(best_checkpoint) != state.get("best_checkpoint_sha256")
    ):
        raise ValueError("resume state best checkpoint is missing or changed")
    if device.type == "cuda" and "cuda_rng_state_all" not in state:
        raise ValueError("resume state is missing CUDA RNG state")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(device)
    sampler_generator.set_state(state["sampler_generator_state"])
    torch.set_rng_state(state["torch_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    elif device.type == "mps" and "mps_rng_state" in state:
        torch.mps.set_rng_state(state["mps_rng_state"])
    early_stopping = state.get("early_stopping")
    if not isinstance(early_stopping, dict):
        raise ValueError("resume state is missing early-stopping state")
    return state["epoch"] + 1, state["history"], early_stopping


def invocation_stop_epoch(start_epoch, total_epochs, epochs_this_invocation=None):
    if epochs_this_invocation is None:
        return total_epochs
    if epochs_this_invocation < 1:
        raise ValueError("epochs this invocation must be positive")
    return min(total_epochs, start_epoch + epochs_this_invocation)


def should_stop_early(epoch, min_epochs, patience, early_stopping):
    """Return whether a completed epoch satisfies the registered stop rule."""

    return (
        epoch + 1 >= min_epochs
        and early_stopping["epochs_without_improvement"] >= patience
    )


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
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument(
        "--early-stopping-patience", type=int, default=EARLY_STOPPING_PATIENCE
    )
    parser.add_argument(
        "--target-class-ids",
        nargs="+",
        default=[str(value) for value in DEFAULT_TARGET_CLASS_IDS],
    )
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-state", default=None)
    parser.add_argument(
        "--save-state",
        action="store_true",
        help="accepted for runner compatibility; state is always saved each epoch",
    )
    parser.add_argument("--epochs-this-invocation", type=int, default=None)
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
    if not 1 <= args.epochs <= EPOCHS:
        parser.error(f"--epochs must be between 1 and {EPOCHS}")
    args.min_epochs = (
        min(MIN_EPOCHS, args.epochs)
        if args.min_epochs is None
        else args.min_epochs
    )
    if not 1 <= args.min_epochs <= args.epochs:
        parser.error("--min-epochs must be between 1 and --epochs")
    if args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be positive")
    if args.target_weight < 1.0:
        parser.error("--target-weight must be at least 1.0")
    if args.consistency_weight < 0:
        parser.error("--consistency-weight must be nonnegative")
    try:
        invocation_stop_epoch(0, args.epochs, args.epochs_this_invocation)
    except ValueError as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data)
    out = Path(args.out)
    if (out / "complete.json").exists():
        raise ValueError("temporal output is complete and immutable")
    if (out / "train_state.pt").exists() and args.resume_state is None:
        raise ValueError("partial temporal output requires --resume-state")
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
    target_class_ids = parse_target_class_ids(args.target_class_ids, len(classes))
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
    device = resolve_device(args.device)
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
        "target_class_ids": list(target_class_ids),
        "target_weight": args.target_weight,
        "min_epochs": args.min_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "decoder_sustain_updates": max(1, round(30 / update_stride)),
        "decoder_refractory_updates": max(1, round(15 / update_stride)),
        "device": str(device),
        "embedding_config": embedding_config,
        "embedding_artifact_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
    }
    if development_contract is not None:
        config["protocol"] = development_contract
    resume_contract = training_resume_contract(
        args,
        data,
        out,
        target_class_ids,
        update_stride,
        development_contract,
        device,
    )
    config["resume_contract"] = resume_contract
    if args.resume_state is None:
        _atomic_json(out / "config.json", config)
    else:
        try:
            stored_config = json.loads((out / "config.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("resume output config is unavailable") from exc
        stored_contract = stored_config.get("resume_contract")
        if resume_contract_matches(stored_contract, resume_contract):
            stored_config["resume_contract"] = resume_contract
        if stored_config != config:
            raise ValueError("resume output config does not match the temporal run")

    early_stopping = {
        "best_loss": float("inf"),
        "best_epoch": None,
        "epochs_without_improvement": 0,
    }
    history = []
    start_epoch = 0
    if args.resume_state is not None:
        start_epoch, history, early_stopping = load_training_state(
            args.resume_state,
            model,
            optimizer,
            generator,
            device,
            resume_contract,
        )
    stop_epoch = invocation_stop_epoch(
        start_epoch, args.epochs, args.epochs_this_invocation
    )
    stopped_early = False
    for epoch in range(start_epoch, stop_epoch):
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
                position_weights=target_position_weights(
                    labels, target_class_ids, args.target_weight
                ),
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
        if val_row["loss"] < early_stopping["best_loss"]:
            early_stopping = {
                "best_loss": val_row["loss"],
                "best_epoch": epoch,
                "epochs_without_improvement": 0,
            }
            _atomic_torch_save(model.state_dict(), out / "best.pt")
        else:
            early_stopping["epochs_without_improvement"] += 1
        _atomic_json(out / "history.json", history)
        save_training_state(
            out / "train_state.pt",
            model,
            optimizer,
            history,
            epoch,
            generator,
            device,
            resume_contract,
            early_stopping,
        )
        print(
            f"epoch {epoch:02d} train {train_row['loss']:.4f} "
            f"val {val_row['loss']:.4f} acc {val_row['class_accuracy']:.4f} "
            f"best {early_stopping['best_loss']:.4f} {row['seconds']:.1f}s"
        )
        if should_stop_early(
            epoch,
            args.min_epochs,
            args.early_stopping_patience,
            early_stopping,
        ):
            stopped_early = True
            break
    if not stopped_early and len(history) < args.epochs:
        print(f"paused after epoch {history[-1]['epoch']}; resume from train_state.pt")
        return
    _atomic_torch_save(model.state_dict(), out / "last.pt")
    _atomic_json(
        out / "complete.json",
        {
            "artifact_version": 1,
            "status": "early_stopped" if stopped_early else "max_epochs",
            "epochs_completed": len(history),
            "best_epoch": early_stopping["best_epoch"],
            "best_loss": early_stopping["best_loss"],
            "best_checkpoint_sha256": sha256_file(out / "best.pt"),
            "last_checkpoint_sha256": sha256_file(out / "last.pt"),
        },
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
