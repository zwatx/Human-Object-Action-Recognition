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
from .graph import Graph
from .model import STGCN, load_class_families
from .streams import build_streams


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(data_dir, split, with_progress=False):
    z = np.load(Path(data_dir) / f"{split}.npz")
    X = torch.from_numpy(z["X"])
    y = torch.from_numpy(z["y"])
    if not with_progress:
        return X, y
    if "prog" not in z or "prog_mask" not in z:
        raise ValueError(f"{split}.npz is missing prog/prog_mask")
    return X, y, torch.from_numpy(z["prog"]), torch.from_numpy(z["prog_mask"])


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
    args = ap.parse_args()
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
    if args.class_balanced_loss and (args.balanced_sampler or args.logit_adjust):
        raise SystemExit("--class-balanced-loss conflicts with --balanced-sampler/--logit-adjust")
    if args.skeleton_streams and not args.stream_format:
        raise SystemExit("--skeleton-streams requires --stream-format")
    if args.skeleton_streams and args.augment:
        # augmentation ranges assume the raw (x, y[, z/conf]) channel layout
        raise SystemExit("--skeleton-streams and --augment are not supported together")
    if args.skeleton_streams and args.progress_head:
        raise SystemExit("--skeleton-streams and --progress-head are not supported together")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.parents_json is None:
        args.parents_json = str(Path(args.data) / "parents.json")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print("device:", device)

    if args.progress_head:
        Xtr, ytr, prog_tr, prog_mask_tr = load_split(args.data, "train", with_progress=True)
        Xva, yva, _, _ = load_split(args.data, "val", with_progress=True)
    else:
        Xtr, ytr = load_split(args.data, "train")
        Xva, yva = load_split(args.data, "val")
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
    # rgb_dim recorded so checkpoints stay loadable without the feature npz
    with open(out / "config.json", "w") as f:
        json.dump({**vars(args), "rgb_dim": 0 if rgb_tr is None else rgb_tr.shape[1],
                   **dur_stats}, f, indent=2)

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
                  adaptive_graph=args.adaptive_graph).to(device)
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

    history, best_acc = [], 0.0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        loss_sum, prog_se_sum, prog_mask_sum, correct, total = 0.0, 0.0, 0.0, 0, 0
        for batch in train_loader:
            opt.zero_grad()
            if args.progress_head:
                X, y, prog, prog_mask = (t.to(device) for t in batch)
                logits, prog_pred = model.forward_progress(X)
                ce_loss = crit(logits + args.logit_adjust * log_prior if log_prior is not None else logits, y)
                prog_loss, prog_se, prog_denom = masked_mse(prog_pred, prog, prog_mask)
                loss = ce_loss + args.progress_weight * prog_loss
                prog_se_sum += prog_se.item()
                prog_mask_sum += prog_denom.item()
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
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        sched.step()
        if ema is not None:
            # validate (and checkpoint) the EMA weights; restore raw weights after
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
        val_acc, val_loss, _, _ = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / total,
            "train_acc": correct / total,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": sched.get_last_lr()[0],
            "sec": time.time() - t0,
        }
        if args.progress_head:
            row["train_prog_loss"] = prog_se_sum / max(prog_mask_sum, 1.0)
        history.append(row)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), out / "best.pt")
        if ema is not None:
            model.load_state_dict(raw_state)
        print(
            f"epoch {epoch:3d}  train_loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}"
            f"  val_loss {val_loss:.3f} acc {val_acc:.3f}  best {best_acc:.3f}  {row['sec']:.1f}s"
        )
        with open(out / "history.json", "w") as f:
            json.dump(history, f)
    torch.save(model.state_dict(), out / "last.pt")
    print("best val acc:", best_acc)


if __name__ == "__main__":
    main()
