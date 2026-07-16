"""Train the discrete cumulative-scale SSNet-v2 head on frozen embeddings."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler

from har.adaptive_context import (
    DiscreteScaleContextHead,
    discrete_scale_context_loss,
)
from har.protocol import candidate_fit_and_selection_indices
from har.train import get_device
from ssnet_train import initialize_classifier


HIDDEN_DIM = 128
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
EPOCHS = 60


def load_split(data, split):
    with np.load(Path(data) / f"{split}.npz", allow_pickle=False) as values:
        version = int(np.asarray(values["artifact_version"]).item())
        arrays = tuple(
            np.asarray(values[key])
            for key in (
                "embeddings",
                "y",
                "boundary",
                "scale_target",
                "previous_y",
                "transitioned",
                "mixed_action",
            )
        )
    if version != 2 or arrays[0].ndim != 3 or arrays[0].shape[-1] != 256:
        raise ValueError(f"{split}: incompatible SSNet-v2 embedding artifact")
    if not all(len(value) == len(arrays[0]) for value in arrays[1:]):
        raise ValueError(f"{split}: embedding and target lengths differ")
    tensors = [torch.from_numpy(value) for value in arrays]
    tensors[1] = tensors[1].long()
    tensors[2] = tensors[2].float()
    tensors[3] = tensors[3].long()
    tensors[4] = tensors[4].long()
    return TensorDataset(*tensors)


def run_epoch(
    model,
    loader,
    device,
    boundary_pos_weight,
    scale_weight,
    previous_weight,
    temperature,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)
    names = ("loss", "class_loss", "boundary_loss", "scale_loss", "previous_loss")
    totals = {name: 0.0 for name in names}
    correct = scale_correct = previous_correct = previous_count = count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for embeddings, labels, boundaries, scales, previous, _, _ in loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            boundaries = boundaries.to(device)
            scales = scales.to(device)
            previous = previous.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(
                embeddings, selection_mode="soft", temperature=temperature
            )
            values = discrete_scale_context_loss(
                *outputs[:4],
                labels,
                boundaries,
                scales,
                previous,
                boundary_pos_weight,
                scale_weight,
                previous_weight,
            )
            if training:
                values[0].backward()
                optimizer.step()
            batch = len(labels)
            for name, value in zip(names, values):
                totals[name] += value.item() * batch
            correct += int((outputs[0].argmax(-1) == labels).sum())
            scale_correct += int((outputs[2].argmax(-1) == scales).sum())
            mask = previous != -100
            previous_correct += int((outputs[3].argmax(-1)[mask] == previous[mask]).sum())
            previous_count += int(mask.sum())
            count += batch
    return {
        **{name: value / count for name, value in totals.items()},
        "class_accuracy": correct / count,
        "scale_accuracy": scale_correct / count,
        "previous_accuracy": previous_correct / previous_count if previous_count else None,
        "previous_targets": previous_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--scale-weight", type=float, default=0.1)
    parser.add_argument("--previous-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.scale_weight, args.previous_weight) < 0 or args.temperature <= 0:
        raise SystemExit("loss weights must be nonnegative and temperature positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedding_config = json.loads((data / "adaptive_embedding_config.json").read_text())
    classes = json.loads((data / "classes.json").read_text())
    sequences = json.loads((data / "sequence_index.json").read_text())["splits"]["train"]
    dataset = load_split(data, "train")
    fit_indices, selection_indices = candidate_fit_and_selection_indices(sequences)
    fit_boundaries = dataset.tensors[2][fit_indices]
    positives = float(fit_boundaries.sum())
    if positives <= 0:
        raise ValueError("candidate fit fold has no transition targets")
    boundary_pos_weight = (len(fit_boundaries) - positives) / positives
    generator = torch.Generator().manual_seed(args.seed)
    weights = torch.where(
        fit_boundaries > 0,
        torch.tensor(2.0, dtype=torch.double),
        torch.tensor(1.0, dtype=torch.double),
    )
    sampler = WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=generator
    )
    fit_loader = DataLoader(
        Subset(dataset, fit_indices.tolist()),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        generator=generator,
    )
    selection_loader = DataLoader(
        Subset(dataset, selection_indices.tolist()), batch_size=BATCH_SIZE, shuffle=False
    )
    device = get_device() if args.device == "auto" else torch.device(args.device)
    scales = tuple(embedding_config["context_scales"])
    model = DiscreteScaleContextHead(
        len(classes), hidden_dim=HIDDEN_DIM, dropout=DROPOUT, scales=scales
    ).to(device)
    initialize_classifier(model, embedding_config["source_checkpoint"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    config = {
        "model": "discrete_scale",
        "data": args.data,
        "seed": args.seed,
        "num_classes": len(classes),
        "input_dim": 256,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "context_scales": list(scales),
        "scale_weight": args.scale_weight,
        "previous_weight": args.previous_weight,
        "temperature": args.temperature,
        "selection_mode_train": "soft",
        "fit_subjects": "all Phase16 training subjects except P15/P16",
        "selection_subjects": ["P15", "P16"],
        "final_xsubject_validation_used_for_checkpointing": False,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": args.epochs,
        "boundary_pos_weight": boundary_pos_weight,
        "checkpoint_metric": "train_subject_selection_total_loss",
        "embedding_config": embedding_config,
        "device": str(device),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        started = time.time()
        fit_row = run_epoch(
            model, fit_loader, device, boundary_pos_weight,
            args.scale_weight, args.previous_weight, args.temperature, optimizer
        )
        selection_row = run_epoch(
            model, selection_loader, device, boundary_pos_weight,
            args.scale_weight, args.previous_weight, args.temperature
        )
        row = {
            "epoch": epoch,
            "fit": fit_row,
            "selection": selection_row,
            "seconds": time.time() - started,
        }
        history.append(row)
        if selection_row["loss"] < best_loss:
            best_loss = selection_row["loss"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch:02d} fit {fit_row['loss']:.4f} "
            f"select {selection_row['loss']:.4f} acc {selection_row['class_accuracy']:.4f} "
            f"scale {selection_row['scale_accuracy']:.4f} best {best_loss:.4f}"
        )
    torch.save(model.state_dict(), out / "last.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()
