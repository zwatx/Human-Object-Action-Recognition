"""Train ST-GCN on preprocessed InHARD tensors.

Usage: python -m har.train --data data/processed --out outputs/run1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .augment import LEVELS, augment
from .evidence import atomic_write_json
from .graph import Graph
from .model import SPATIAL_OPERATORS, STGCN, load_class_families
from .protocol import (
    clean_protocol_contract,
    protocol_contract,
    protocol_partitions,
    validate_split_array_lengths,
)
from .streams import build_streams


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(value="auto"):
    if value == "auto":
        return get_device()
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def load_split(data_dir, split, with_progress=False):
    z = np.load(Path(data_dir) / f"{split}.npz")
    X = torch.from_numpy(z["X"])
    y = torch.from_numpy(z["y"])
    if not with_progress:
        return X, y
    if "prog" not in z or "prog_mask" not in z:
        raise ValueError(f"{split}.npz is missing prog/prog_mask")
    return X, y, torch.from_numpy(z["prog"]), torch.from_numpy(z["prog_mask"])


def load_training_arrays(
    data_dir,
    with_progress=False,
    development_protocol=False,
    clean_development_protocol=False,
):
    """Load historical train/val arrays or subject-disjoint development folds."""

    if not (development_protocol or clean_development_protocol):
        return (
            load_split(data_dir, "train", with_progress),
            load_split(data_dir, "val", with_progress),
            None,
        )
    sequence_index = json.loads(
        (Path(data_dir) / "sequence_index.json").read_text()
    )
    partitions = protocol_partitions(sequence_index)
    values = load_split(data_dir, "train", with_progress)
    validate_split_array_lengths(
        sequence_index["splits"]["train"], values, "train"
    )
    fit = partitions["fit"]["indices"]
    checkpoint_role = "calibration" if clean_development_protocol else "selection"
    checkpoint = partitions[checkpoint_role]["indices"]
    return (
        tuple(value[fit] for value in values),
        tuple(value[checkpoint] for value in values),
        (
            clean_protocol_contract(sequence_index)
            if clean_development_protocol
            else protocol_contract(sequence_index)
        ),
    )


def load_durations(data_dir, split):
    meta = json.load(open(Path(data_dir) / f"{split}_meta.json"))
    return torch.tensor([row["duration"] for row in meta], dtype=torch.float32)


class ModelEMA:
    """Exponential moving average of model weights (Phase 9 candidate 2)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)


def masked_mse(pred, target, mask):
    se = (pred - target).pow(2) * mask
    denom = mask.sum().clamp(min=1.0)
    return se.sum() / denom, se.sum(), denom


def save_training_state(path, model, optimizer, scheduler, history, best_acc,
                        epoch, sampler_generator, augment_generator, device,
                        contract, ema=None):
    """Atomically save enough state to resume at the next epoch exactly."""
    state = {
        "contract": contract,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "best_acc": best_acc,
        "sampler_generator_state": sampler_generator.get_state(),
        "augment_generator_state": augment_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "ema_shadow": None if ema is None else ema.shadow,
    }
    if device.type == "cuda":
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["mps_rng_state"] = torch.mps.get_rng_state()
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_training_state(path, model, optimizer, scheduler, sampler_generator,
                        augment_generator, device, contract, ema=None):
    """Restore a state written by :func:`save_training_state`."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    stored_contract = dict(state.get("contract") or {})
    expected_contract = dict(contract)
    if not _resume_contracts_match(stored_contract, expected_contract):
        raise ValueError(
            f"resume state contract {stored_contract!r} != {expected_contract!r}"
        )
    if (state.get("ema_shadow") is None) != (ema is None):
        raise ValueError("resume state EMA configuration does not match")
    if device.type == "cuda" and "cuda_rng_state_all" not in state:
        raise ValueError("resume state is missing CUDA RNG state")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    sampler_generator.set_state(state["sampler_generator_state"])
    augment_generator.set_state(state["augment_generator_state"])
    torch.set_rng_state(state["torch_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    elif device.type == "mps" and "mps_rng_state" in state:
        torch.mps.set_rng_state(state["mps_rng_state"])
    if ema is not None:
        for name, shadow in ema.shadow.items():
            shadow.copy_(state["ema_shadow"][name])
    return state["epoch"] + 1, state["history"], state["best_acc"]


def _resume_contracts_match(stored, expected):
    """Accept historical contracts only when every omitted option is default."""

    if stored == expected:
        return True

    # The registered Phase 16 endpoint runs originally bound only these fields.
    # They are safe to resume under the expanded contract only with the exact
    # original default ST-GCN recipe; any newer option or protocol role rejects.
    legacy_keys = {"data", "out", "seed", "epochs"}
    if set(stored) == legacy_keys:
        if any(expected.get(key) != value for key, value in stored.items()):
            return False
        legacy_defaults = {
            "parents_json": str(Path(stored["data"]) / "parents.json"),
            "batch_size": 32,
            "lr": 0.05,
            "weight_decay": 1e-4,
            "warmup_epochs": 0,
            "ema": 0.0,
            "augment": None,
            "augment_format": None,
            "balanced_sampler": False,
            "logit_adjust": 0.0,
            "class_balanced_loss": 0.0,
            "progress_head": False,
            "progress_weight": 0.5,
            "rgb_features": None,
            "factorized_head": False,
            "duration_feature": False,
            "skeleton_streams": None,
            "stream_format": None,
            "adaptive_graph": False,
            "spatial_operator": "stgcn",
            "development_protocol": False,
            "clean_development_protocol": False,
            "device": "auto",
            "min_epochs": 1,
            "early_stopping_patience": 0,
        }
        return expected == {**stored, **legacy_defaults}

    # Expand only fields whose historical behavior is known.
    defaults = {
        "spatial_operator": "stgcn",
        "clean_development_protocol": False,
        "device": "auto",
        "min_epochs": 1,
        "early_stopping_patience": 0,
    }
    return {**defaults, **stored} == {**defaults, **expected}


def invocation_stop_epoch(start_epoch, total_epochs, epochs_this_invocation=None):
    """Return the exclusive stop epoch for an optional checkpointed chunk."""
    if epochs_this_invocation is None:
        return total_epochs
    if epochs_this_invocation < 1:
        raise ValueError("epochs_this_invocation must be at least 1")
    return min(total_epochs, start_epoch + epochs_this_invocation)


def early_stopping_due(epoch, best_epoch, min_epochs, patience):
    """Return whether a completed epoch satisfies the bounded patience rule."""

    if min_epochs < 1 or patience < 0 or best_epoch > epoch:
        raise ValueError("invalid early-stopping state")
    return bool(
        patience
        and epoch + 1 >= min_epochs
        and epoch - best_epoch >= patience
    )


def training_resume_contract(args, out, development_contract=None):
    """Bind a resumable state to every behavior-affecting training option."""

    contract = {
        "data": str(Path(args.data).resolve()),
        "out": str(Path(out).resolve()),
        "parents_json": str(Path(args.parents_json).resolve()),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "ema": args.ema,
        "augment": args.augment,
        "augment_format": args.augment_format,
        "balanced_sampler": args.balanced_sampler,
        "logit_adjust": args.logit_adjust,
        "class_balanced_loss": args.class_balanced_loss,
        "progress_head": args.progress_head,
        "progress_weight": args.progress_weight,
        "rgb_features": (
            None if args.rgb_features is None
            else str(Path(args.rgb_features).resolve())
        ),
        "factorized_head": args.factorized_head,
        "duration_feature": args.duration_feature,
        "skeleton_streams": args.skeleton_streams,
        "stream_format": args.stream_format,
        "adaptive_graph": args.adaptive_graph,
        "spatial_operator": args.spatial_operator,
        "development_protocol": args.development_protocol,
        "clean_development_protocol": getattr(
            args, "clean_development_protocol", False
        ),
        "device": getattr(args, "device", "auto"),
        "min_epochs": getattr(args, "min_epochs", 1),
        "early_stopping_patience": getattr(args, "early_stopping_patience", 0),
    }
    if development_contract is not None:
        contract["protocol_id"] = development_contract["protocol_id"]
    return contract


def evaluate(model, loader, device):
    """Batches are (X, y) or (X, rgb, y); the last element is the target."""
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    preds, targets = [], []
    crit = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for batch in loader:
            *xs, y = (t.to(device) for t in batch)
            logits = model(*xs)
            loss_sum += crit(logits, y).item()
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            total += y.numel()
            preds.append(p.cpu())
            targets.append(y.cpu())
    return correct / total, loss_sum / total, torch.cat(preds).numpy(), torch.cat(targets).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="outputs/run1")
    ap.add_argument("--parents-json", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default="auto",
        help="explicit torch device such as cuda:0; auto prefers CUDA, then MPS",
    )
    ap.add_argument("--min-epochs", type=int, default=1)
    ap.add_argument("--early-stopping-patience", type=int, default=0)
    ap.add_argument("--save-state", action="store_true",
                    help="atomically save train_state.pt after every epoch")
    ap.add_argument("--resume-state", default=None,
                    help="exactly resume from a --save-state train_state.pt")
    ap.add_argument("--epochs-this-invocation", type=int, default=None,
                    help="run at most this many epochs, checkpoint, and exit")
    ap.add_argument(
        "--development-protocol",
        action="store_true",
        help="fit frozen train subjects and checkpoint on P15/P16 without loading val",
    )
    ap.add_argument(
        "--clean-development-protocol",
        action="store_true",
        help="fit frozen subjects and checkpoint on P13/P14 calibration only",
    )
    # Pre-registered class-imbalance control (Phase 1). These are the control that
    # quantifies how much of Gap 1 is imbalance vs. object ambiguity, NOT a Gap-1 fix.
    ap.add_argument("--logit-adjust", type=float, default=0.0,
                    help="tau for logit-adjusted loss (Menon et al. 2020); 0 disables")
    ap.add_argument("--balanced-sampler", action="store_true",
                    help="draw training samples with class-balanced (inverse-frequency) weights")
    ap.add_argument("--progress-head", action="store_true")
    ap.add_argument("--progress-weight", type=float, default=0.5)
    # Phase 3: frozen RGB hand-crop embedding, late-fused (see har.embed align)
    ap.add_argument("--rgb-features", default=None,
                    help="npz with train/val embedding arrays aligned to the split")
    ap.add_argument("--factorized-head", action="store_true")
    # Phase 9 group A recipe levers (docs/post_phase8_execution_plan.md Step B)
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="linear LR warmup epochs before the cosine schedule")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="weight-EMA decay (e.g. 0.999); val/best.pt use EMA weights")
    ap.add_argument("--augment", choices=sorted(LEVELS), default=None,
                    help="on-the-fly skeleton augmentation level")
    ap.add_argument("--augment-format", choices=("3d", "2dconf"), default=None,
                    help="skeleton format for --augment (3d: InHARD BVH; 2dconf: IKEA)")
    ap.add_argument("--duration-feature", action="store_true",
                    help="append the z-scored segment duration at the fusion layer")
    ap.add_argument("--class-balanced-loss", type=float, default=0.0,
                    help="beta for class-balanced CE (Cui et al. 2019); 0 disables")
    # Phase 13 candidates 1/5 and 2 (docs/post_phase9_execution_plan.md Step 2)
    ap.add_argument("--skeleton-streams", default=None,
                    help="derived input streams, comma list starting with 'joint'"
                         " (e.g. joint,bone,vel); channels concatenate at the input")
    ap.add_argument("--stream-format", choices=("3d", "2dconf"), default=None,
                    help="skeleton format for --skeleton-streams")
    ap.add_argument("--adaptive-graph", action="store_true",
                    help="learn a global additive offset on the adjacency stack")
    ap.add_argument(
        "--spatial-operator",
        choices=SPATIAL_OPERATORS,
        default="stgcn",
        help="spatial graph operator; alternatives preserve the temporal stack",
    )
    args = ap.parse_args()
    if args.epochs_this_invocation is not None and not (
        args.save_state or args.resume_state
    ):
        raise SystemExit("--epochs-this-invocation requires --save-state or --resume-state")
    if args.development_protocol and args.clean_development_protocol:
        raise SystemExit("development protocol modes are mutually exclusive")
    if not 1 <= args.min_epochs <= args.epochs:
        raise SystemExit("--min-epochs must be between 1 and --epochs")
    if args.early_stopping_patience < 0:
        raise SystemExit("--early-stopping-patience must be nonnegative")
    try:
        invocation_stop_epoch(0, args.epochs, args.epochs_this_invocation)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.factorized_head and not args.rgb_features:
        raise SystemExit("--factorized-head requires --rgb-features")
    if args.factorized_head and args.progress_head:
        raise SystemExit("--factorized-head and --progress-head are not supported together")
    # NOTE: --factorized-head + --logit-adjust is now allowed (Phase 11.6). The
    # factorized head returns log-probabilities, and logit adjustment adds a
    # per-class constant inside the loss, which is exactly equivalent there.
    if args.rgb_features and args.progress_head:
        raise SystemExit("--rgb-features and --progress-head are not supported together")
    if args.augment and not args.augment_format:
        raise SystemExit("--augment requires --augment-format")
    if args.warmup_epochs and args.warmup_epochs >= args.epochs:
        raise SystemExit("--warmup-epochs must be smaller than --epochs")
    if args.augment and args.progress_head:
        raise SystemExit("--augment and --progress-head are not supported together")
    if args.duration_feature and not args.rgb_features:
        raise SystemExit("--duration-feature requires --rgb-features (fusion layer)")
    if (args.development_protocol or args.clean_development_protocol) and args.rgb_features:
        raise SystemExit("development protocols currently support skeleton-only training")
    if args.class_balanced_loss and (args.balanced_sampler or args.logit_adjust):
        raise SystemExit("--class-balanced-loss conflicts with --balanced-sampler/--logit-adjust")
    if args.skeleton_streams and not args.stream_format:
        raise SystemExit("--skeleton-streams requires --stream-format")
    if args.skeleton_streams and args.augment:
        # augmentation ranges assume the raw (x, y[, z/conf]) channel layout
        raise SystemExit("--skeleton-streams and --augment are not supported together")
    if args.skeleton_streams and args.progress_head:
        raise SystemExit("--skeleton-streams and --progress-head are not supported together")
    if args.adaptive_graph and args.spatial_operator != "stgcn":
        raise SystemExit("--adaptive-graph is not supported with alternative spatial operators")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.parents_json is None:
        args.parents_json = str(Path(args.data) / "parents.json")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        device = resolve_device(args.device)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("device:", device)

    train_values, val_values, development_contract = load_training_arrays(
        args.data,
        with_progress=args.progress_head,
        development_protocol=args.development_protocol,
        clean_development_protocol=args.clean_development_protocol,
    )
    if args.progress_head:
        Xtr, ytr, prog_tr, prog_mask_tr = train_values
        Xva, yva, _, _ = val_values
    else:
        Xtr, ytr = train_values
        Xva, yva = val_values
    num_classes = int(max(ytr.max(), yva.max())) + 1
    if args.skeleton_streams:
        stream_parents = json.load(open(args.parents_json))["parents"]
        Xtr = build_streams(Xtr, args.skeleton_streams, args.stream_format, stream_parents)
        Xva = build_streams(Xva, args.skeleton_streams, args.stream_format, stream_parents)
    print(f"train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  classes {num_classes}")

    rgb_tr = rgb_va = None
    families = None
    if args.rgb_features:
        z = np.load(args.rgb_features)
        rgb_tr, rgb_va = torch.from_numpy(z["train"]), torch.from_numpy(z["val"])
        assert len(rgb_tr) == len(Xtr) and len(rgb_va) == len(Xva), \
            "rgb features not aligned with split (rerun har.embed align)"
        print(f"rgb features {args.rgb_features}: dim {rgb_tr.shape[1]}")
    if args.factorized_head:
        try:
            families = load_class_families(args.data)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc))
    dur_tr = dur_va = None
    dur_stats = {}
    if args.duration_feature:
        dur_tr = load_durations(args.data, "train")
        dur_va = load_durations(args.data, "val")
        assert len(dur_tr) == len(Xtr) and len(dur_va) == len(Xva), \
            "duration metadata not aligned with split"
        d_mean, d_std = dur_tr.mean().item(), max(dur_tr.std().item(), 1e-6)
        dur_tr = ((dur_tr - d_mean) / d_std).unsqueeze(1)
        dur_va = ((dur_va - d_mean) / d_std).unsqueeze(1)
        # stats recorded so evaluation can z-score val durations identically
        dur_stats = {"duration_mean": d_mean, "duration_std": d_std}
    parents = json.load(open(args.parents_json))
    graph = Graph(parents["parents"], center=parents.get("center", 0))

    counts = torch.bincount(ytr, minlength=num_classes).float()
    gen = torch.Generator().manual_seed(args.seed)
    if args.progress_head:
        train_ds = TensorDataset(Xtr, ytr, prog_tr, prog_mask_tr)
    elif rgb_tr is not None:
        # tensor order matches STGCN.forward(x, rgb, dur)
        xs_tr = [Xtr, rgb_tr] + ([dur_tr] if dur_tr is not None else [])
        train_ds = TensorDataset(*xs_tr, ytr)
    else:
        train_ds = TensorDataset(Xtr, ytr)
    if args.balanced_sampler:
        sample_weights = (1.0 / counts.clamp(min=1))[ytr]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(ytr), replacement=True, generator=gen)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen)
    if rgb_va is not None:
        xs_va = [Xva, rgb_va] + ([dur_va] if dur_va is not None else [])
        val_ds = TensorDataset(*xs_va, yva)
    else:
        val_ds = TensorDataset(Xva, yva)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = STGCN(num_classes, graph.A, in_channels=Xtr.shape[1],
                  progress_head=args.progress_head,
                  rgb_dim=rgb_tr.shape[1] if rgb_tr is not None else 0,
                  duration_dim=1 if dur_tr is not None else 0,
                  families=families,
                  adaptive_graph=args.adaptive_graph,
                  spatial_operator=args.spatial_operator).to(device)
    # Record architecture provenance only after construction so the count is exact.
    run_config = {
        **vars(args),
        "rgb_dim": 0 if rgb_tr is None else rgb_tr.shape[1],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        **dur_stats,
    }
    if args.spatial_operator.startswith("ctr_"):
        run_config["ctr_relation_reduction"] = 8
    elif args.spatial_operator.startswith("block_"):
        run_config["block_spd_enabled"] = args.spatial_operator == "block_spd"
        run_config["block_heads"] = [block.gcn.num_heads for block in model.blocks]
    if development_contract is not None:
        run_config["protocol"] = development_contract
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    if args.warmup_epochs > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=args.warmup_epochs),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - args.warmup_epochs),
        ], milestones=[args.warmup_epochs])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    if args.class_balanced_loss:
        beta = args.class_balanced_loss
        eff = 1.0 - torch.pow(torch.tensor(beta), counts.clamp(min=1.0))
        cb_w = (1.0 - beta) / eff
        cb_w = cb_w / cb_w.mean()
        crit = torch.nn.CrossEntropyLoss(weight=cb_w.to(device))
    else:
        crit = torch.nn.CrossEntropyLoss()
    ema = ModelEMA(model, args.ema) if args.ema else None
    # separate stream so augmentation draws don't perturb the sampler RNG
    aug_gen = torch.Generator().manual_seed(args.seed + 1)
    # Logit adjustment adds tau*log(prior) to the logits inside the loss only; the
    # model's raw logits stay calibrated for evaluation (no inference-time change).
    log_prior = (counts / counts.sum()).clamp(min=1e-12).log().to(device) if args.logit_adjust else None

    history, best_acc, start_epoch = [], 0.0, 0
    resume_contract = training_resume_contract(args, out, development_contract)
    if args.resume_state:
        try:
            start_epoch, history, best_acc = load_training_state(
                args.resume_state, model, opt, sched, gen, aug_gen, device,
                resume_contract, ema=ema,
            )
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"cannot resume training: {exc}") from exc
        if start_epoch and not (out / "best.pt").is_file():
            raise SystemExit("cannot resume training: best.pt is missing from the run")
        print(f"resumed {args.resume_state} at epoch {start_epoch}")
    config_path = out / "config.json"
    if not args.resume_state or not config_path.is_file():
        atomic_write_json(config_path, run_config)
    stop_epoch = invocation_stop_epoch(
        start_epoch, args.epochs, args.epochs_this_invocation
    )
    best_epoch = min(
        (row["epoch"] for row in history if row.get("val_acc") == best_acc),
        default=-1,
    )
    early_stopped = False
    if start_epoch and early_stopping_due(
        start_epoch - 1, best_epoch, args.min_epochs, args.early_stopping_patience
    ):
        stop_epoch = start_epoch
        early_stopped = True
    for epoch in range(start_epoch, stop_epoch):
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        prog_se_sum = torch.zeros((), device=device)
        prog_mask_sum = torch.zeros((), device=device)
        total = 0
        for batch in train_loader:
            opt.zero_grad()
            if args.progress_head:
                X, y, prog, prog_mask = (t.to(device) for t in batch)
                logits, prog_pred = model.forward_progress(X)
                ce_loss = crit(logits + args.logit_adjust * log_prior if log_prior is not None else logits, y)
                prog_loss, prog_se, prog_denom = masked_mse(prog_pred, prog, prog_mask)
                loss = ce_loss + args.progress_weight * prog_loss
                prog_se_sum += prog_se.detach()
                prog_mask_sum += prog_denom.detach()
            else:
                *xs, y = (t.to(device) for t in batch)  # (X, y), (X, rgb, y) or (X, rgb, dur, y)
                if args.augment:
                    xs[0] = augment(xs[0], args.augment, args.augment_format, aug_gen)
                logits = model(*xs)
                loss = crit(logits + args.logit_adjust * log_prior if log_prior is not None else logits, y)
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.detach() * y.numel()
            correct += (logits.argmax(1) == y).sum()
            total += y.numel()
        sched.step()
        if ema is not None:
            # validate (and checkpoint) the EMA weights; restore raw weights after
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
        val_acc, val_loss, _, _ = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / total,
            "train_acc": correct.item() / total,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": sched.get_last_lr()[0],
            "sec": time.time() - t0,
        }
        if args.progress_head:
            row["train_prog_loss"] = (
                prog_se_sum / prog_mask_sum.clamp(min=1.0)
            ).item()
        history.append(row)
        if not (out / "best.pt").is_file() or val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), out / "best.pt")
        if ema is not None:
            model.load_state_dict(raw_state)
        print(
            f"epoch {epoch:3d}  train_loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}"
            f"  val_loss {val_loss:.3f} acc {val_acc:.3f}  best {best_acc:.3f}  {row['sec']:.1f}s"
        )
        with open(out / "history.json", "w") as f:
            json.dump(history, f)
        if args.save_state or args.resume_state:
            save_training_state(
                out / "train_state.pt", model, opt, sched, history, best_acc,
                epoch, gen, aug_gen, device, resume_contract, ema=ema,
            )
        if early_stopping_due(
            epoch,
            best_epoch,
            args.min_epochs,
            args.early_stopping_patience,
        ):
            early_stopped = True
            print(
                f"early stopping after epoch {epoch}; "
                f"best validation accuracy was epoch {best_epoch}"
            )
            break
    if not early_stopped and stop_epoch < args.epochs:
        print(
            f"paused after epoch {stop_epoch - 1}; "
            f"exact state saved for epoch {stop_epoch}"
        )
        return
    torch.save(model.state_dict(), out / "last.pt")
    print("best val acc:", best_acc)


if __name__ == "__main__":
    main()
