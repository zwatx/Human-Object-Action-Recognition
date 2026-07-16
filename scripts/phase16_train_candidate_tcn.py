"""Train the typed-transition and segment-regularized Phase16 TCN candidate."""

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
    TCN_DILATIONS,
    TCN_KERNEL_SIZE,
    TRANSITION_KINDS,
    CausalTCN,
    RecordingChunkCandidateDataset,
    masked_temporal_loss,
    segment_cdf_loss,
    typed_transition_loss,
    typed_transition_targets,
)
from har.protocol import (
    candidate_fit_and_selection_indices,
    candidate_fit_and_selection_sequences,
)
from har.train import get_device


HIDDEN_DIM = 128
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
EPOCHS = 60


def checkpoint_is_eligible(epoch, segment_weight, segment_start_epoch):
    return segment_weight == 0.0 or epoch >= segment_start_epoch


def derive_candidate_targets(
    source_data,
    sequences,
    total_updates,
    short_action_frames=60,
    short_weight=1.5,
    transition_weight=1.5,
):
    if short_action_frames < 1 or min(short_weight, transition_weight) < 1.0:
        raise ValueError("candidate duration and transition weights are invalid")
    typed = np.zeros((total_updates, len(TRANSITION_KINDS)), dtype=np.float32)
    position_weights = np.ones(total_updates, dtype=np.float32)
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        with np.load(Path(source_data) / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
        if len(ends) != stop - start:
            raise ValueError(f"{sequence['recording']}: source stream grid drifted")
        current_typed = typed_transition_targets(gt, ends)
        typed[start:stop] = current_typed
        local_weights = np.ones(len(ends), dtype=np.float32)
        for segment in sequence["segments"]:
            if segment["duration_frames"] < short_action_frames:
                selected = (ends >= segment["start"]) & (ends <= segment["end"])
                local_weights[selected] = np.maximum(local_weights[selected], short_weight)
        local_weights[current_typed.any(axis=1)] = np.maximum(
            local_weights[current_typed.any(axis=1)], transition_weight
        )
        position_weights[start:stop] = local_weights
    return typed, position_weights


def load_arrays(data):
    with np.load(Path(data) / "train.npz", allow_pickle=False) as values:
        version = int(np.asarray(values["artifact_version"]).item())
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    if version != 1 or embeddings.ndim != 2 or embeddings.shape[1] != 256:
        raise ValueError("candidate TCN requires Phase16 embedding artifact v1")
    return embeddings, labels, boundaries


def run_epoch(
    model,
    loader,
    device,
    boundary_pos_weight,
    typed_pos_weights,
    typed_weight,
    segment_weight,
    segment_margin,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in (
        "loss", "class_loss", "boundary_loss", "typed_loss", "segment_loss"
    )}
    correct = positions = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, labels, boundaries, typed, weights, mask in loader:
            features = features.to(device)
            labels = labels.to(device)
            boundaries = boundaries.to(device)
            typed = typed.to(device)
            weights = weights.to(device)
            mask = mask.to(device)
            if training:
                optimizer.zero_grad()
            class_logits, boundary_logits, typed_logits = model.forward_with_typed(features)
            base_loss, class_loss, boundary_loss = masked_temporal_loss(
                class_logits,
                boundary_logits,
                labels,
                boundaries,
                mask,
                boundary_pos_weight,
                position_weights=weights,
            )
            typed_loss = (
                typed_transition_loss(typed_logits, typed, mask, typed_pos_weights)
                if typed_weight
                else typed_logits.sum() * 0.0
            )
            cdf_loss = (
                segment_cdf_loss(
                    class_logits, labels, mask, margin_updates=segment_margin
                )
                if segment_weight
                else class_logits.sum() * 0.0
            )
            loss = base_loss + typed_weight * typed_loss + segment_weight * cdf_loss
            if training:
                loss.backward()
                optimizer.step()
            count = int(mask.sum())
            for key, value in zip(
                totals,
                (loss, class_loss, boundary_loss, typed_loss, cdf_loss),
            ):
                totals[key] += value.item() * count
            correct += int((class_logits.argmax(-1)[mask] == labels[mask]).sum())
            positions += count
    return {
        **{key: value / positions for key, value in totals.items()},
        "class_accuracy": correct / positions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--typed-weight", type=float, default=0.2)
    parser.add_argument("--segment-weight", type=float, default=0.02)
    parser.add_argument("--segment-start-epoch", type=int, default=10)
    parser.add_argument("--segment-margin", type=int, default=1)
    parser.add_argument("--short-weight", type=float, default=1.5)
    parser.add_argument("--transition-weight", type=float, default=1.5)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.typed_weight, args.segment_weight) < 0 or args.batch_size < 1:
        raise SystemExit("candidate loss weights must be nonnegative")
    if not 0 <= args.segment_start_epoch < args.epochs or args.segment_margin < 0:
        raise SystemExit("segment schedule is invalid")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    classes = json.loads((data / "classes.json").read_text())
    if (
        not embedding_config.get("encoder_frozen")
        or embedding_config.get("window") != 45
        or embedding_config.get("stride") != 15
    ):
        raise ValueError("candidate requires frozen Phase16 45/15 embeddings")
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("candidate requires 13 actions plus final background")
    source_run_config = json.loads(
        (Path(embedding_config["source_run"]) / "config.json").read_text()
    )
    if source_run_config.get("seed") != args.seed:
        raise ValueError("candidate seed must match the endpoint embedding seed")
    sequences = json.loads((data / "sequence_index.json").read_text())["splits"]["train"]
    embeddings, labels, boundaries = load_arrays(data)
    typed, position_weights = derive_candidate_targets(
        embedding_config["source_data"],
        sequences,
        len(labels),
        short_weight=args.short_weight,
        transition_weight=args.transition_weight,
    )
    fit_sequences, selection_sequences = candidate_fit_and_selection_sequences(sequences)
    fit_indices, _ = candidate_fit_and_selection_indices(sequences)
    fit_boundaries = boundaries[fit_indices]
    positives = float(fit_boundaries.sum())
    boundary_pos_weight = (len(fit_boundaries) - positives) / positives
    typed_positives = typed[fit_indices].sum(axis=0)
    if np.any(typed_positives <= 0):
        raise ValueError("candidate fit fold is missing a transition type")
    typed_pos_weights = (len(fit_indices) - typed_positives) / typed_positives
    fit_dataset = RecordingChunkCandidateDataset(
        embeddings, labels, boundaries, typed, position_weights, fit_sequences
    )
    selection_dataset = RecordingChunkCandidateDataset(
        embeddings, labels, boundaries, typed, position_weights, selection_sequences
    )
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        fit_dataset.sample_weights,
        num_samples=len(fit_dataset),
        replacement=True,
        generator=generator,
    )
    fit_loader = DataLoader(
        fit_dataset, batch_size=args.batch_size, sampler=sampler, generator=generator
    )
    selection_loader = DataLoader(
        selection_dataset, batch_size=args.batch_size, shuffle=False
    )
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = CausalTCN(
        num_classes=len(classes),
        input_dim=256,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        typed_transitions=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    config = {
        "model": "causal_tcn_typed_segment",
        "data": args.data,
        "seed": args.seed,
        "num_classes": len(classes),
        "input_dim": 256,
        "hidden_dim": HIDDEN_DIM,
        "kernel_size": TCN_KERNEL_SIZE,
        "dilations": list(TCN_DILATIONS),
        "dropout": DROPOUT,
        "memory_updates": MEMORY_UPDATES,
        "warmup_updates": MEMORY_UPDATES,
        "body_updates": CHUNK_BODY_UPDATES,
        "typed_transition_kinds": list(TRANSITION_KINDS),
        "typed_weight": args.typed_weight,
        "typed_pos_weights": typed_pos_weights.tolist(),
        "segment_weight": args.segment_weight,
        "segment_start_epoch": args.segment_start_epoch,
        "segment_margin": args.segment_margin,
        "short_action_frames": 60,
        "short_weight": args.short_weight,
        "transition_weight": args.transition_weight,
        "selection_subjects": ["P15", "P16"],
        "final_xsubject_validation_used_for_checkpointing": False,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "boundary_pos_weight": boundary_pos_weight,
        "checkpoint_metric": "train_subject_selection_total_loss",
        "checkpoint_eligible_from_epoch": (
            args.segment_start_epoch if args.segment_weight else 0
        ),
        "embedding_config": embedding_config,
        "device": str(device),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    history = []
    best_loss = float("inf")
    for epoch in range(args.epochs):
        started = time.time()
        active_segment_weight = args.segment_weight if epoch >= args.segment_start_epoch else 0.0
        fit_row = run_epoch(
            model, fit_loader, device, boundary_pos_weight, typed_pos_weights,
            args.typed_weight, active_segment_weight, args.segment_margin, optimizer
        )
        selection_row = run_epoch(
            model, selection_loader, device, boundary_pos_weight, typed_pos_weights,
            args.typed_weight, args.segment_weight, args.segment_margin
        )
        row = {
            "epoch": epoch,
            "active_segment_weight": active_segment_weight,
            "fit": fit_row,
            "selection": selection_row,
            "seconds": time.time() - started,
        }
        history.append(row)
        eligible = checkpoint_is_eligible(
            epoch, args.segment_weight, args.segment_start_epoch
        )
        row["checkpoint_eligible"] = eligible
        if eligible and selection_row["loss"] < best_loss:
            best_loss = selection_row["loss"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch:02d} fit {fit_row['loss']:.4f} "
            f"select {selection_row['loss']:.4f} acc {selection_row['class_accuracy']:.4f} "
            f"best {best_loss:.4f}"
        )
    torch.save(model.state_dict(), out / "last.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()
