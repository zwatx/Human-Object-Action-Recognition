#!/usr/bin/env python3
"""Fit-only masked-motion pretraining for the bounded Checkpoint F experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from har.mamp import (
    MASK_RATIO,
    MASK_TEMPERATURE,
    MAMPEncoder,
    MAMPPretrainer,
    fit_dual_view_normalization,
    normalize_dual_view,
    sample_motion_aware_mask,
    mamp_model_contract,
)
from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.train import get_device


ARTIFACT_VERSION = 1
OFFICIAL_EPOCHS = 120
BATCH_SIZE = 16
ACCUMULATION_STEPS = 4
PEAK_LR = 1e-3
MIN_LR = 5e-4
WARMUP_EPOCHS = 6
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.95)


def official_recipe(args: argparse.Namespace) -> bool:
    return (
        args.epochs == OFFICIAL_EPOCHS
        and args.batch_size == BATCH_SIZE
        and args.accumulation_steps == ACCUMULATION_STEPS
        and args.lr == PEAK_LR
        and args.min_lr == MIN_LR
        and args.warmup_epochs == WARMUP_EPOCHS
        and args.weight_decay == WEIGHT_DECAY
        and args.mask_ratio == MASK_RATIO
        and args.mask_temperature == MASK_TEMPERATURE
    )


def source_row_sha256(indices: np.ndarray) -> str:
    values = np.ascontiguousarray(indices, dtype="<i8")
    if values.ndim != 1:
        raise ValueError("source rows must be one-dimensional")
    return hashlib.sha256(values.tobytes()).hexdigest()


def validate_optimizer_rows(consumed: np.ndarray, expected: np.ndarray) -> str:
    consumed = np.asarray(consumed, dtype=np.int64)
    expected = np.asarray(expected, dtype=np.int64)
    if (
        consumed.shape != expected.shape
        or len(np.unique(consumed)) != len(consumed)
        or not np.array_equal(np.sort(consumed), expected)
    ):
        raise ValueError("optimizer rows do not exactly match the frozen fit fold")
    return source_row_sha256(np.sort(consumed))


def epoch_learning_rate(epoch: int, epochs: int, warmup: int, peak: float, floor: float) -> float:
    if not 0 <= epoch < epochs or not 0 <= warmup < epochs:
        raise ValueError("invalid learning-rate schedule position")
    if epoch < warmup:
        return peak * (epoch + 1) / warmup if warmup else peak
    denominator = max(1, epochs - warmup - 1)
    progress = (epoch - warmup) / denominator
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def invocation_stop_epoch(start: int, total: int, count: int | None) -> int:
    if count is None:
        return total
    if count < 1:
        raise ValueError("epochs_this_invocation must be positive")
    return min(total, start + count)


def _atomic_torch_save(value, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_numpy_save(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, values)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_normalization(path: Path, mean: np.ndarray, std: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, mean=mean, std=std)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_fit_windows(data: Path) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Open only the development train artifact and select exact fit rows."""

    index_path = data / "sequence_index.json"
    sequence_index = json.loads(index_path.read_text())
    partitions = protocol_partitions(sequence_index)
    fit_indices = np.asarray(partitions["fit"]["indices"], dtype=np.int64)
    # train.npz contains all development roles. Only fit_indices are copied into
    # the optimizer dataset; val.npz, the protected final fold, is never opened.
    windows = load_train_windows(data / "train.npz")
    expected_rows = int(sequence_index["splits"]["train"][-1]["stop"])
    if windows.shape != (expected_rows, 3, 45, 21) or not np.isfinite(windows).all():
        raise ValueError("MAMP requires the registered Phase16 train windows")
    if len(fit_indices) != 18156 or len(np.unique(fit_indices)) != len(fit_indices):
        raise ValueError("MAMP fit-row contract drifted")
    return (
        np.ascontiguousarray(windows[fit_indices]), fit_indices,
        sequence_index, protocol_contract(sequence_index),
    )


def load_train_windows(path: Path) -> np.ndarray:
    """Read exactly the unlabeled pose array from a Phase16 train archive."""

    with np.load(path, allow_pickle=False) as values:
        return np.asarray(values["X"], dtype=np.float32)


def resume_contract(
    args, data: Path, out: Path, fit_indices_path: Path,
    normalization_path: Path, device: torch.device,
) -> dict:
    return {
        "artifact_version": ARTIFACT_VERSION,
        "protocol_id": PROTOCOL_ID,
        "data": str(data),
        "out": str(out),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": args.weight_decay,
        "betas": list(BETAS),
        "mask_ratio": args.mask_ratio,
        "mask_temperature": args.mask_temperature,
        "train_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "fit_indices_sha256": sha256_file(fit_indices_path),
        "fit_source_rows_sha256": source_row_sha256(np.load(fit_indices_path, allow_pickle=False)),
        "normalization_sha256": sha256_file(normalization_path),
        "official_recipe": official_recipe(args),
        "device_type": device.type,
        "model_contract": mamp_model_contract(),
    }


def save_state(path, model, optimizer, epoch, history, order_generator, mask_generator, device, contract):
    state = {
        "contract": contract,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "order_generator_state": order_generator.get_state(),
        "mask_generator_state": mask_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
    }
    if device.type == "mps":
        state["mps_rng_state"] = torch.mps.get_rng_state()
    _atomic_torch_save(state, path)


def load_state(path, model, optimizer, order_generator, mask_generator, device, contract):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("contract") != contract:
        raise ValueError("MAMP resume contract drifted")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    order_generator.set_state(state["order_generator_state"])
    mask_generator.set_state(state["mask_generator_state"])
    torch.set_rng_state(state["torch_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    if device.type == "mps" and "mps_rng_state" in state:
        torch.mps.set_rng_state(state["mps_rng_state"])
    return int(state["epoch"]) + 1, list(state["history"])


def write_config(args, data, out, protocol, contract, model, history) -> None:
    completed = len(history) == args.epochs
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase20_mamp_fit_only",
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol,
        "seed": args.seed,
        "epochs": args.epochs,
        "completed_epochs": len(history),
        "official_recipe": official_recipe(args),
        "promotion_eligible": bool(completed and official_recipe(args)),
        "checkpoint_selection_used": False,
        "checkpoint_policy": "fixed_last_epoch",
        "fit_only": True,
        "optimizer_rows": 18156,
        "protected_final_arrays_opened": False,
        "final_split_cached": False,
        "development_train_artifact_opened": True,
        "train_archive_physically_contains_reserved_rows": True,
        "train_npz_keys_accessed": ["X"],
        "labels_accessed": False,
        "calibration_or_selection_rows_used_by_optimizer": False,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device_type": contract["device_type"],
        "model_contract": contract["model_contract"],
        "recipe": {
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "peak_lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_epochs": args.warmup_epochs,
            "weight_decay": args.weight_decay,
            "betas": list(BETAS),
            "mask_ratio": args.mask_ratio,
            "mask_temperature": args.mask_temperature,
            "augmentation": None,
            "amp": False,
        },
        "provenance": {
            "source_data": str(data),
            "train_sha256": contract["train_sha256"],
            "sequence_index_sha256": contract["sequence_index_sha256"],
            "fit_indices_sha256": contract["fit_indices_sha256"],
            "fit_source_rows_sha256": contract["fit_source_rows_sha256"],
            "normalization_sha256": contract["normalization_sha256"],
        },
    }
    hashes = {
        "initial_checkpoint_sha256": out / "initial.pt",
        "last_checkpoint_sha256": out / "last.pt",
        "history_sha256": out / "history.json",
        "train_state_sha256": out / "train_state.pt",
    }
    for name, path in hashes.items():
        if path.is_file():
            config[name] = sha256_file(path)
    atomic_write_json(out / "config.json", config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs-this-invocation", type=int)
    parser.add_argument("--resume-state")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    args.epochs = OFFICIAL_EPOCHS
    args.batch_size = BATCH_SIZE
    args.accumulation_steps = ACCUMULATION_STEPS
    args.lr = PEAK_LR
    args.min_lr = MIN_LR
    args.warmup_epochs = WARMUP_EPOCHS
    args.weight_decay = WEIGHT_DECAY
    args.mask_ratio = MASK_RATIO
    args.mask_temperature = MASK_TEMPERATURE
    try:
        invocation_stop_epoch(0, args.epochs, args.epochs_this_invocation)
    except ValueError as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data, out = Path(args.data).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fit_windows, fit_indices, sequence_index, protocol = load_fit_windows(data)
    if protocol != protocol_contract(sequence_index):
        raise ValueError("MAMP protocol reconstruction drifted")

    fit_indices_path = out / "fit_indices.npy"
    normalization_path = out / "normalization.npz"
    if args.resume_state:
        if not fit_indices_path.is_file() or not normalization_path.is_file():
            raise ValueError("MAMP resume artifacts are incomplete")
        stored_indices = np.load(fit_indices_path, allow_pickle=False)
        if not np.array_equal(stored_indices, fit_indices):
            raise ValueError("MAMP fit indices drifted")
        with np.load(normalization_path, allow_pickle=False) as values:
            mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
    else:
        if any(out.iterdir()):
            raise ValueError("fresh MAMP output directory must be empty")
        mean, std = fit_dual_view_normalization(
            torch.from_numpy(fit_windows), np.arange(len(fit_windows))
        )
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        _atomic_numpy_save(fit_indices_path, fit_indices)
        _atomic_normalization(normalization_path, mean, std)

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    contract = resume_contract(
        args, data, out, fit_indices_path, normalization_path, device
    )
    encoder = MAMPEncoder(torch.as_tensor(mean), torch.as_tensor(std))
    model = MAMPPretrainer(encoder)
    initial_path = out / "initial.pt"
    if not args.resume_state:
        _atomic_torch_save(model.encoder.state_dict(), initial_path)
    elif not initial_path.is_file():
        raise ValueError("MAMP initial checkpoint is missing")

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=BETAS, weight_decay=args.weight_decay
    )
    order_generator = torch.Generator().manual_seed(args.seed + 1)
    mask_generator = torch.Generator().manual_seed(args.seed + 2)
    start_epoch, history = 0, []
    if args.resume_state:
        start_epoch, history = load_state(
            Path(args.resume_state).resolve(), model, optimizer, order_generator,
            mask_generator, device, contract,
        )
    stop_epoch = invocation_stop_epoch(start_epoch, args.epochs, args.epochs_this_invocation)
    dataset = TensorDataset(torch.from_numpy(fit_windows), torch.from_numpy(fit_indices))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, generator=order_generator,
        num_workers=0,
    )

    for epoch in range(start_epoch, stop_epoch):
        started = time.time()
        lr = epoch_learning_rate(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        rows = 0
        consumed_rows = []
        pending_rows = []
        batches = len(loader)
        for batch_index, (cpu_windows, source_rows) in enumerate(loader):
            group_start = (batch_index // args.accumulation_steps) * args.accumulation_steps
            group_size = min(args.accumulation_steps, batches - group_start)
            normalized = normalize_dual_view(cpu_windows, mean, std)
            masking = sample_motion_aware_mask(
                normalized,
                generator=mask_generator,
                mask_ratio=args.mask_ratio,
                tau=args.mask_temperature,
            ).to(device)
            loss, _prediction, _target = model(cpu_windows.to(device), masking)
            (loss / group_size).backward()
            pending_rows.append(source_rows.numpy())
            if (batch_index + 1) % args.accumulation_steps == 0 or batch_index + 1 == batches:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                consumed_rows.extend(pending_rows)
                pending_rows.clear()
            loss_sum += float(loss.detach()) * len(cpu_windows)
            rows += len(cpu_windows)
        optimizer_rows_sha256 = validate_optimizer_rows(
            np.concatenate(consumed_rows), fit_indices
        )
        if optimizer_rows_sha256 != contract["fit_source_rows_sha256"]:
            raise ValueError("optimizer row audit hash drifted")
        row = {
            "epoch": epoch,
            "loss": loss_sum / rows,
            "lr": lr,
            "rows": rows,
            "optimizer_rows_sha256": optimizer_rows_sha256,
            "seconds": time.time() - started,
        }
        if not np.isfinite(row["loss"]):
            raise ValueError("MAMP pretraining produced a non-finite loss")
        history.append(row)
        if len(history) == args.epochs:
            _atomic_torch_save(model.encoder.state_dict(), out / "last.pt")
        atomic_write_json(out / "history.json", history)
        save_state(
            out / "train_state.pt", model, optimizer, epoch, history,
            order_generator, mask_generator, device, contract,
        )
        write_config(args, data, out, protocol, contract, model, history)
        print(f"epoch {epoch:03d} loss {row['loss']:.6f} lr {lr:.7f} {row['seconds']:.1f}s")

    write_config(args, data, out, protocol, contract, model, history)
    print("wrote", out)


if __name__ == "__main__":
    main()
