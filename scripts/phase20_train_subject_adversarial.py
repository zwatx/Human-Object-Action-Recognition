#!/usr/bin/env python3
"""Run one frozen arm of the Phase 20 subject-invariance diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, TensorDataset

from har.graph import Graph
from har.model import STGCN
from har.protocol import FIT_SUBJECTS, PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.subject_adversarial import ClassConditionedSubjectHead, grl_schedule


ARTIFACT_VERSION = 1
EXPERIMENT = "phase20_class_conditioned_subject_adversarial"
NUM_CLASSES = 14
NUM_SUBJECTS = 8
OPTIMIZER_EPOCHS = 45
SCHEDULER_HORIZON_EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.05
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
GRL_GAMMA = 10.0
GRL_MAXIMUM = 1.0
SEED = 0


def _array_sha256(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def _atomic_torch_save(value, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _atomic_numpy_save(values: np.ndarray, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def subject_targets_from_protocol(sequence_index: dict) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return exact fit rows and their stable subject IDs."""

    partitions = protocol_partitions(sequence_index)
    fit_indices = np.asarray(partitions["fit"]["indices"], dtype=np.int64)
    subjects = sorted(FIT_SUBJECTS)
    subject_map = {subject: index for index, subject in enumerate(subjects)}
    train_sequences = sequence_index["splits"]["train"]
    row_count = int(train_sequences[-1]["stop"])
    full_targets = np.full(row_count, -1, dtype=np.int64)
    assigned = np.zeros(row_count, dtype=bool)
    for sequence in partitions["fit"]["sequences"]:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        subject = sequence["recording"][:3]
        if subject not in subject_map:
            raise ValueError(f"fit recording has unknown subject: {subject}")
        if assigned[start:stop].any():
            raise ValueError(f"fit subject slices overlap at {sequence['recording']}")
        assigned[start:stop] = True
        full_targets[start:stop] = subject_map[subject]
    if not np.array_equal(np.flatnonzero(assigned), fit_indices):
        raise ValueError("fit subject targets do not cover exactly the registered fit rows")
    targets = full_targets[fit_indices]
    if set(np.unique(targets)) != set(range(NUM_SUBJECTS)):
        raise ValueError("fit subject target IDs are incomplete")
    return fit_indices, targets, subject_map


class AuditedRandomSampler(Sampler[int]):
    """Match DataLoader's seeded random order while retaining its exact row hash."""

    def __init__(self, length: int, generator: torch.Generator):
        if length < 1:
            raise ValueError("sampler length must be positive")
        self.length = length
        self.generator = generator
        self.last_order: np.ndarray | None = None

    def __iter__(self):
        order = torch.randperm(self.length, generator=self.generator)
        self.last_order = order.numpy().astype(np.int64, copy=False)
        return iter(order.tolist())

    def __len__(self) -> int:
        return self.length


def grl_coefficient(arm: str, global_step: int, total_steps: int) -> float:
    if arm not in ("control", "adversarial"):
        raise ValueError(f"unknown subject-adversarial arm: {arm}")
    if total_steps < 2 or not 0 <= global_step < total_steps:
        raise ValueError("global step violates the frozen GRL schedule")
    if arm == "control":
        return 0.0
    return grl_schedule(
        global_step / (total_steps - 1), gamma=GRL_GAMMA, maximum=GRL_MAXIMUM
    )


def _build_models(adjacency: np.ndarray, device: torch.device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    action_model = STGCN(NUM_CLASSES, adjacency, spatial_operator="stgcn")
    # The diagnostic head must not advance the historical action/dropout RNG stream.
    cpu_rng_state = torch.get_rng_state()
    subject_head = ClassConditionedSubjectHead()
    torch.set_rng_state(cpu_rng_state)
    return action_model.to(device), subject_head.to(device)


def _contract(
    data: Path,
    out: Path,
    arm: str,
    device: torch.device,
    protocol: dict,
    subject_map: dict[str, int],
    fit_indices: np.ndarray,
    subject_targets: np.ndarray,
    initial_action_digest: str,
    initial_subject_digest: str,
    action_parameter_count: int,
    subject_head_parameter_count: int,
    static_artifact_hashes: dict[str, str],
) -> dict:
    return {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "data": str(data),
        "out": str(out),
        "arm": arm,
        "seed": SEED,
        "device_type": device.type,
        "protocol_id": PROTOCOL_ID,
        "protocol": protocol,
        "optimizer_epochs": OPTIMIZER_EPOCHS,
        "scheduler_horizon_epochs": SCHEDULER_HORIZON_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "momentum": MOMENTUM,
        "nesterov": True,
        "spatial_operator": "stgcn",
        "checkpoint_policy": "fixed_epoch_44",
        "subject_head": {
            "conditioning": "true_endpoint_class",
            "feature_dim": 256,
            "num_classes": NUM_CLASSES,
            "num_subjects": NUM_SUBJECTS,
            "background_included": True,
            "loss": "unweighted_cross_entropy",
        },
        "grl": {
            "control": "zero",
            "treatment": "2/(1+exp(-gamma*progress))-1",
            "gamma": GRL_GAMMA,
            "maximum": 0.0 if arm == "control" else GRL_MAXIMUM,
            "progress": "global_optimizer_step/(45*num_batches-1)",
        },
        "subject_map": subject_map,
        "fit_indices_sha256": _array_sha256(fit_indices),
        "fit_subject_targets_sha256": _array_sha256(subject_targets),
        "initial_action_state_sha256": initial_action_digest,
        "initial_subject_state_sha256": initial_subject_digest,
        "action_parameter_count": action_parameter_count,
        "subject_head_parameter_count": subject_head_parameter_count,
        "static_artifact_hashes": static_artifact_hashes,
        "source_sha256": {
            "train": sha256_file(data / "train.npz"),
            "sequence_index": sha256_file(data / "sequence_index.json"),
            "classes": sha256_file(data / "classes.json"),
            "parents": sha256_file(data / "parents.json"),
        },
        "optimizer_rows": int(len(fit_indices)),
        "selection_rows_used_by_optimizer": False,
        "calibration_rows_used_by_optimizer": False,
        "selection_metrics_used_for_checkpointing": False,
        "protected_final_arrays_opened": False,
    }


def _save_training_state(
    path: Path,
    contract: dict,
    epoch: int,
    action_model: torch.nn.Module,
    subject_head: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    history: list[dict],
    order_generator: torch.Generator,
    device: torch.device,
) -> None:
    state = {
        "contract": contract,
        "epoch": epoch,
        "global_steps": (epoch + 1) * math.ceil(contract["optimizer_rows"] / BATCH_SIZE),
        "action_model": action_model.state_dict(),
        "subject_head": subject_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "order_generator_state": order_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
    }
    if device.type == "mps":
        state["mps_rng_state"] = torch.mps.get_rng_state()
    _atomic_torch_save(state, path)


def _load_training_state(
    path: Path,
    contract: dict,
    action_model: torch.nn.Module,
    subject_head: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    order_generator: torch.Generator,
    device: torch.device,
) -> tuple[int, list[dict]]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("contract") != contract:
        raise ValueError("resume state contract does not match this invocation")
    expected_keys = {
        "contract",
        "epoch",
        "global_steps",
        "action_model",
        "subject_head",
        "optimizer",
        "scheduler",
        "history",
        "order_generator_state",
        "torch_rng_state",
        "numpy_rng_state",
    } | ({"mps_rng_state"} if device.type == "mps" else set())
    if set(state) != expected_keys:
        raise ValueError("resume state fields violate the frozen contract")
    epoch = state["epoch"]
    history = state["history"]
    if epoch != len(history) - 1 or [row.get("epoch") for row in history] != list(
        range(epoch + 1)
    ):
        raise ValueError("resume history is incomplete or out of order")
    batches = math.ceil(contract["optimizer_rows"] / BATCH_SIZE)
    if state["global_steps"] != (epoch + 1) * batches:
        raise ValueError("resume global step drifted")
    action_model.load_state_dict(state["action_model"])
    subject_head.load_state_dict(state["subject_head"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    order_generator.set_state(state["order_generator_state"])
    torch.set_rng_state(state["torch_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps_rng_state"])
    return epoch + 1, history


def train_arm(
    data: Path,
    out: Path,
    arm: str,
    device: torch.device,
    resume_state: Path | None = None,
    epochs_this_invocation: int | None = None,
) -> dict:
    data, out = Path(data).resolve(), Path(out).resolve()
    if arm not in ("control", "adversarial"):
        raise ValueError("arm must be control or adversarial")
    if epochs_this_invocation is not None and epochs_this_invocation < 1:
        raise ValueError("epochs_this_invocation must be positive")
    if resume_state is None and out.exists() and any(out.iterdir()):
        raise ValueError(f"fresh output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    index_path = data / "sequence_index.json"
    train_path = data / "train.npz"
    classes_path = data / "classes.json"
    parents_path = data / "parents.json"
    sequence_index = json.loads(index_path.read_text())
    protocol = protocol_contract(sequence_index)
    fit_indices, subject_targets, subject_map = subject_targets_from_protocol(
        sequence_index
    )
    classes = json.loads(classes_path.read_text())
    if len(classes) != NUM_CLASSES or classes[4]["label"] != "Picking in front" or classes[5]["label"] != "Picking left":
        raise ValueError("directional endpoint class contract drifted")
    with np.load(train_path, allow_pickle=False) as values:
        if "X" not in values or "y" not in values:
            raise ValueError("train archive is missing X or y")
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"], dtype=np.int64)
    expected_rows = int(sequence_index["splits"]["train"][-1]["stop"])
    if windows.shape[0] != expected_rows or labels.shape != (expected_rows,):
        raise ValueError("train arrays do not match the sequence index")
    if labels.min(initial=0) < 0 or labels.max(initial=-1) >= NUM_CLASSES:
        raise ValueError("endpoint labels violate the 14-class contract")

    X_fit = torch.from_numpy(windows[fit_indices])
    y_fit = torch.from_numpy(labels[fit_indices])
    subject_fit = torch.from_numpy(subject_targets)
    dataset = TensorDataset(X_fit, y_fit, subject_fit)
    order_generator = torch.Generator().manual_seed(SEED)
    sampler = AuditedRandomSampler(len(dataset), order_generator)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        generator=order_generator,
    )

    parents = json.loads(parents_path.read_text())
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    action_model, subject_head = _build_models(graph.A, device)
    initial_action = _cpu_state_dict(action_model)
    initial_subject = _cpu_state_dict(subject_head)
    initial_action_digest = _state_dict_sha256(initial_action)
    initial_subject_digest = _state_dict_sha256(initial_subject)
    initial_path = out / "initial.pt"
    if resume_state is None:
        _atomic_torch_save(
            {"action_model": initial_action, "subject_head": initial_subject},
            initial_path,
        )
        _atomic_numpy_save(fit_indices, out / "fit_indices.npy")
        _atomic_numpy_save(subject_targets, out / "fit_subject_targets.npy")
    elif not initial_path.is_file():
        raise ValueError("resume output is missing initial.pt")
    else:
        saved_initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        if (
            set(saved_initial) != {"action_model", "subject_head"}
            or _state_dict_sha256(saved_initial["action_model"])
            != initial_action_digest
            or _state_dict_sha256(saved_initial["subject_head"])
            != initial_subject_digest
        ):
            raise ValueError("resume initial checkpoint drifted")
        if not np.array_equal(
            np.load(out / "fit_indices.npy", allow_pickle=False), fit_indices
        ):
            raise ValueError("resume fit indices drifted")
        if not np.array_equal(
            np.load(out / "fit_subject_targets.npy", allow_pickle=False),
            subject_targets,
        ):
            raise ValueError("resume fit subject targets drifted")
    static_artifact_hashes = {
        "initial_checkpoint": sha256_file(initial_path),
        "fit_indices": sha256_file(out / "fit_indices.npy"),
        "fit_subject_targets": sha256_file(out / "fit_subject_targets.npy"),
    }
    contract = _contract(
        data,
        out,
        arm,
        device,
        protocol,
        subject_map,
        fit_indices,
        subject_targets,
        initial_action_digest,
        initial_subject_digest,
        sum(p.numel() for p in action_model.parameters()),
        sum(p.numel() for p in subject_head.parameters()),
        static_artifact_hashes,
    )

    optimizer = torch.optim.SGD(
        [*action_model.parameters(), *subject_head.parameters()],
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SCHEDULER_HORIZON_EPOCHS
    )
    history: list[dict] = []
    start_epoch = 0
    if resume_state is not None:
        resume_state = Path(resume_state).resolve()
        if resume_state != (out / "train_state.pt"):
            raise ValueError("resume state must be this run's train_state.pt")
        start_epoch, history = _load_training_state(
            resume_state,
            contract,
            action_model,
            subject_head,
            optimizer,
            scheduler,
            order_generator,
            device,
        )
    stop_epoch = OPTIMIZER_EPOCHS
    if epochs_this_invocation is not None:
        stop_epoch = min(stop_epoch, start_epoch + epochs_this_invocation)
    total_steps = OPTIMIZER_EPOCHS * len(loader)

    base_config = {
        **contract,
        "official_recipe": True,
        "promotion_eligible": False,
        "completed_epochs": start_epoch,
        "train_archive_physically_contains_reserved_rows": True,
        "train_npz_keys_accessed": ["X", "y"],
        "provenance": {
            "train_sha256": contract["source_sha256"]["train"],
            "sequence_index_sha256": contract["source_sha256"]["sequence_index"],
            "classes_sha256": contract["source_sha256"]["classes"],
            "parents_sha256": contract["source_sha256"]["parents"],
            "historical_epoch44_checkpoint": str(
                Path("outputs/checkpoints/checkpoint_a_endpoint_smoke/best.pt").resolve()
            ),
            "historical_epoch44_checkpoint_sha256": sha256_file(
                Path("outputs/checkpoints/checkpoint_a_endpoint_smoke/best.pt")
            ),
        },
    }
    atomic_write_json(out / "config.json", base_config)

    for epoch in range(start_epoch, stop_epoch):
        action_model.train()
        subject_head.train()
        t0 = time.time()
        action_loss_sum = subject_loss_sum = 0.0
        action_correct = subject_correct = total = 0
        first_coefficient = last_coefficient = None
        for batch_index, (batch_x, batch_y, batch_subject) in enumerate(loader):
            global_step = epoch * len(loader) + batch_index
            coefficient = grl_coefficient(arm, global_step, total_steps)
            if first_coefficient is None:
                first_coefficient = coefficient
            last_coefficient = coefficient
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_subject = batch_subject.to(device)
            optimizer.zero_grad()
            action_logits, features = action_model.forward_endpoint_with_features(batch_x)
            subject_logits = subject_head(features, batch_y, coefficient)
            action_loss = F.cross_entropy(action_logits, batch_y)
            subject_loss = F.cross_entropy(subject_logits, batch_subject)
            (action_loss + subject_loss).backward()
            optimizer.step()
            size = batch_y.numel()
            action_loss_sum += action_loss.detach().item() * size
            subject_loss_sum += subject_loss.detach().item() * size
            action_correct += int((action_logits.argmax(1) == batch_y).sum().item())
            subject_correct += int(
                (subject_logits.argmax(1) == batch_subject).sum().item()
            )
            total += size
        if total != len(dataset) or sampler.last_order is None:
            raise RuntimeError("epoch did not consume every fit row exactly once")
        scheduler.step()
        row = {
            "epoch": epoch,
            "action_loss": action_loss_sum / total,
            "action_accuracy": action_correct / total,
            "subject_loss": subject_loss_sum / total,
            "subject_accuracy": subject_correct / total,
            "grl_first": first_coefficient,
            "grl_last": last_coefficient,
            "lr": scheduler.get_last_lr()[0],
            "rows": total,
            "fit_order_sha256": _array_sha256(sampler.last_order),
            "seconds": time.time() - t0,
        }
        if not all(
            math.isfinite(float(row[name]))
            for name in (
                "action_loss",
                "action_accuracy",
                "subject_loss",
                "subject_accuracy",
                "grl_first",
                "grl_last",
                "lr",
                "seconds",
            )
        ):
            raise RuntimeError("training history contains a non-finite value")
        history.append(row)
        _save_training_state(
            out / "train_state.pt",
            contract,
            epoch,
            action_model,
            subject_head,
            optimizer,
            scheduler,
            history,
            order_generator,
            device,
        )
        atomic_write_json(out / "history.json", history)
        config = {
            **base_config,
            "completed_epochs": len(history),
            "history_sha256": sha256_file(out / "history.json"),
            "train_state_sha256": sha256_file(out / "train_state.pt"),
        }
        atomic_write_json(out / "config.json", config)
        print(
            f"{arm} epoch {epoch:02d} action {row['action_loss']:.4f} "
            f"acc {row['action_accuracy']:.4f} subject {row['subject_loss']:.4f} "
            f"acc {row['subject_accuracy']:.4f} lambda {row['grl_last']:.4f} "
            f"{row['seconds']:.1f}s",
            flush=True,
        )

    if stop_epoch < OPTIMIZER_EPOCHS:
        return json.loads((out / "config.json").read_text())

    endpoint_state = _cpu_state_dict(action_model)
    final_state = {
        "action_model": endpoint_state,
        "subject_head": _cpu_state_dict(subject_head),
    }
    _atomic_torch_save(endpoint_state, out / "endpoint.pt")
    _atomic_torch_save(final_state, out / "last.pt")
    config = {
        **base_config,
        "promotion_eligible": True,
        "completed_epochs": len(history),
        "history_sha256": sha256_file(out / "history.json"),
        "train_state_sha256": sha256_file(out / "train_state.pt"),
        "initial_checkpoint_sha256": static_artifact_hashes["initial_checkpoint"],
        "last_checkpoint_sha256": sha256_file(out / "last.pt"),
        "endpoint_checkpoint_sha256": sha256_file(out / "endpoint.pt"),
        "final_action_state_sha256": _state_dict_sha256(endpoint_state),
        "final_subject_state_sha256": _state_dict_sha256(final_state["subject_head"]),
    }
    atomic_write_json(out / "config.json", config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", required=True, choices=("control", "adversarial"))
    parser.add_argument("--resume-state")
    parser.add_argument("--epochs-this-invocation", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = (
        torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    try:
        config = train_arm(
            Path(args.data),
            Path(args.out),
            args.arm,
            device,
            None if args.resume_state is None else Path(args.resume_state),
            args.epochs_this_invocation,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "arm": config["arm"],
        "completed_epochs": config["completed_epochs"],
        "promotion_eligible": config["promotion_eligible"],
    }, indent=2))


if __name__ == "__main__":
    main()
