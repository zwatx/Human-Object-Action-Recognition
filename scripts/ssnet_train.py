"""Train the SSNet-inspired adaptive-context head on frozen embeddings."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from har.adaptive_context import AdaptiveContextHead, adaptive_context_loss
from har.train import get_device


HIDDEN_DIM = 128
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
EPOCHS = 60
AGE_WEIGHT = 0.1


def load_split(data, split):
    with np.load(Path(data) / f"{split}.npz", allow_pickle=False) as values:
        version = int(np.asarray(values["artifact_version"]).item())
        arrays = tuple(
            np.asarray(values[key])
            for key in ("embeddings", "y", "boundary", "age", "scale_target")
        )
    embeddings, labels, boundaries, ages, scales = arrays
    if version != 1 or embeddings.ndim != 3 or embeddings.shape[-1] != 256:
        raise ValueError(f"{split}: incompatible adaptive embedding artifact")
    if not all(len(value) == len(embeddings) for value in arrays[1:]):
        raise ValueError(f"{split}: embedding and target lengths differ")
    return TensorDataset(
        torch.from_numpy(embeddings),
        torch.from_numpy(labels).long(),
        torch.from_numpy(boundaries).float(),
        torch.from_numpy(ages).float(),
        torch.from_numpy(scales).long(),
    ), boundaries


def initialize_classifier(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    weight = state.get("fc.weight")
    bias = state.get("fc.bias")
    if weight is None or bias is None or weight.shape[-2:] != (1, 1):
        raise ValueError("source checkpoint has no compatible endpoint classifier")
    if weight.shape[:2] != model.class_head.weight.shape:
        raise ValueError("source endpoint classifier shape does not match adaptive head")
    with torch.no_grad():
        model.class_head.weight.copy_(weight[:, :, 0, 0])
        model.class_head.bias.copy_(bias)


def run_epoch(
    model, loader, device, pos_weight, max_age, age_weight=AGE_WEIGHT, optimizer=None
):
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in ("loss", "class_loss", "boundary_loss", "age_loss")}
    correct = count = 0
    age_error = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for embeddings, labels, boundaries, ages, scales in loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            boundaries = boundaries.to(device)
            ages = ages.to(device)
            scales = scales.to(device)
            if training:
                optimizer.zero_grad()
            logits, boundary_logits, predicted_ages = model(embeddings, scales)
            values = adaptive_context_loss(
                logits,
                boundary_logits,
                predicted_ages,
                labels,
                boundaries,
                ages,
                pos_weight,
                max_age,
                age_weight,
            )
            if training:
                values[0].backward()
                optimizer.step()
            batch = len(labels)
            for key, value in zip(totals, values):
                totals[key] += value.item() * batch
            correct += int((logits.argmax(-1) == labels).sum())
            age_error += float((predicted_ages.detach() - ages).abs().sum())
            count += batch
    return {
        **{key: value / count for key, value in totals.items()},
        "class_accuracy": correct / count,
        "age_mae_frames": age_error / count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--age-weight", type=float, default=AGE_WEIGHT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.age_weight < 0:
        raise SystemExit("--age-weight must be nonnegative")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is unavailable")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedding_config = json.loads((data / "adaptive_embedding_config.json").read_text())
    classes = json.loads((data / "classes.json").read_text())
    scales = tuple(embedding_config["context_scales"])
    train_dataset, train_boundaries = load_split(data, "train")
    val_dataset, _ = load_split(data, "val")
    positives = float(train_boundaries.sum())
    if positives <= 0:
        raise ValueError("training split has no transition targets")
    pos_weight = (len(train_boundaries) - positives) / positives
    generator = torch.Generator().manual_seed(args.seed)
    weights = torch.where(
        train_dataset.tensors[2] > 0,
        torch.tensor(2.0, dtype=torch.double),
        torch.tensor(1.0, dtype=torch.double),
    )
    sampler = WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=generator
    )
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler, generator=generator
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = AdaptiveContextHead(
        len(classes), hidden_dim=HIDDEN_DIM, dropout=DROPOUT, scales=scales
    ).to(device)
    initialize_classifier(model, embedding_config["source_checkpoint"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    config = {
        "data": args.data,
        "seed": args.seed,
        "num_classes": len(classes),
        "input_dim": 256,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "context_scales": list(scales),
        "boundary_reset": True,
        "boundary_threshold": 0.5,
        "age_weight": args.age_weight,
        "age_max_frames": max(scales),
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": args.epochs,
        "boundary_pos_weight": pos_weight,
        "checkpoint_metric": "teacher_scale_validation_total_loss",
        "embedding_config": embedding_config,
        "device": str(device),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        started = time.time()
        train_row = run_epoch(
            model,
            train_loader,
            device,
            pos_weight,
            max(scales),
            args.age_weight,
            optimizer,
        )
        val_row = run_epoch(
            model, val_loader, device, pos_weight, max(scales), args.age_weight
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
            f"age_mae {val_row['age_mae_frames']:.2f} best {best_loss:.4f}"
        )
    torch.save(model.state_dict(), out / "last.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()
