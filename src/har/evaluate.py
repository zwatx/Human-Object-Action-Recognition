"""Evaluate a trained ST-GCN and produce gap-analysis visuals.

Outputs (into <run>/figures and <run>/report.json):
  - training_curves.png
  - confusion_matrix.png
  - per_class_metrics.png / .csv
  - tsne_features.png
  - expert_vs_beginner.png
  - latency.png (clip inference latency, CPU vs MPS)
  - online_delay.png (sliding-window recognition delay simulation)

Usage: python -m har.evaluate --data data/processed --run outputs/run1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score

from .graph import Graph
from .model import STGCN, load_class_families
from .streams import build_streams, parse_spec
from .train import get_device, load_durations, load_split

VERB_GROUPS = {
    "Take": ["Take screwdriver", "Take measuring rod", "Take component", "Take subsystem"],
    "Put down": ["Put down screwdriver", "Put down measuring rod", "Put down component", "Put down subsystem"],
}


def resolve_parents_path(cfg, data):
    """Training records its resolved --parents-json; prefer it so eval
    rebuilds the same graph and derived streams (train/eval symmetry)."""
    return Path(cfg.get("parents_json") or Path(data) / "parents.json")


def load_model(run, data, device):
    cfg_path = Path(run) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    parents = json.loads(resolve_parents_path(cfg, data).read_text())
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    classes = json.loads((Path(data) / "classes.json").read_text())
    rgb_dim = cfg.get("rgb_dim", 0)
    if not rgb_dim and cfg.get("rgb_features"):  # older fusion runs
        rgb_dim = int(np.load(cfg["rgb_features"])["val"].shape[1])
    families = load_class_families(cfg["data"]) if cfg.get("factorized_head") else None
    in_channels = 3
    if cfg.get("skeleton_streams"):
        per = 2 if cfg["stream_format"] == "2dconf" else 3
        in_channels += per * (len(parse_spec(cfg["skeleton_streams"])) - 1)
    model = STGCN(len(classes), graph.A, in_channels=in_channels,
                  progress_head=cfg.get("progress_head", False),
                  rgb_dim=rgb_dim,
                  duration_dim=1 if cfg.get("duration_feature") else 0,
                  families=families,
                  adaptive_graph=cfg.get("adaptive_graph", False),
                  spatial_operator=cfg.get("spatial_operator", "stgcn")).to(device)
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=device))
    model.eval()
    cfg.setdefault("spatial_operator", "stgcn")
    cfg.setdefault(
        "parameter_count",
        sum(parameter.numel() for parameter in model.parameters()),
    )
    return model, classes, cfg


def batched_forward(model, X, device, bs=64, features=False, rgb=None, dur=None):
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i : i + bs].to(device)
            if features:
                o = model.extract_features(xb)
            elif rgb is not None:
                args = [xb, rgb[i : i + bs].to(device)]
                if dur is not None:
                    args.append(dur[i : i + bs].to(device))
                o = model(*args)
            else:
                o = model(xb)
            outs.append(o.cpu())
    return torch.cat(outs)


def tta_logits(model, X, device, rgb=None, dur=None):
    """Average class probabilities over temporal windows of the skeleton
    tensor; the per-segment RGB embedding (and duration) are held fixed, so
    this is skeleton-stream-only TTA (extra classifier forwards only)."""
    N, C, T, V = X.shape
    n90 = max(4, int(round(0.9 * T)))
    windows = [(0, T), (0, n90), (T - n90, T),
               (max(0, (T - n90) // 2), max(0, (T - n90) // 2) + n90)]
    probs = None
    for a, b in windows:
        xw = X[:, :, a:b, :]
        if b - a != T:
            w = xw.permute(0, 1, 3, 2).reshape(N, C * V, b - a)
            w = F.interpolate(w, size=T, mode="linear", align_corners=True)
            xw = w.reshape(N, C, V, T).permute(0, 1, 3, 2).contiguous()
        p = torch.softmax(batched_forward(model, xw, device, rgb=rgb, dur=dur), dim=1)
        probs = p if probs is None else probs + p
    return torch.log((probs / len(windows)).clamp_min(1e-12))


def batched_forward_progress(model, X, device, bs=64):
    logits, prog = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i : i + bs].to(device)
            lo, pr = model.forward_progress(xb)
            logits.append(lo.cpu())
            prog.append(pr.cpu())
    return torch.cat(logits), torch.cat(prog)


def progress_metrics(prog_true, prog_pred, prog_mask):
    valid = prog_mask > 0
    mae = float(np.abs(prog_pred - prog_true)[valid].mean()) if valid.any() else 0.0
    bins = np.array([0.25, 0.75, 0.95], dtype=np.float32)
    state_names = ["starting", "ongoing", "near-complete", "done"]
    true_state = np.digitize(prog_true.clip(0.0, 1.0), bins, right=False)
    pred_state = np.digitize(prog_pred.clip(0.0, 1.0), bins, right=False)
    state_acc = float((true_state[valid] == pred_state[valid]).mean()) if valid.any() else 0.0
    per_state = {}
    for i, name in enumerate(state_names):
        mask_i = valid & (true_state == i)
        per_state[name] = float((pred_state[mask_i] == i).mean()) if mask_i.any() else 0.0
    return mae, state_acc, per_state


def plot_progress_curves(prog_true, prog_pred, prog_mask, meta, fig_dir):
    n = min(6, len(prog_true))
    idx = np.linspace(0, len(prog_true) - 1, n, dtype=int) if n else np.array([], dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, i in zip(axes, idx):
        valid = prog_mask[i] > 0
        last_valid = int(valid.sum()) - 1
        if last_valid + 1 < len(valid):
            ax.axvspan(last_valid, len(valid) - 1, color="#d9d9d9", alpha=0.5)
        ax.plot(prog_true[i], label="true", lw=1.8)
        ax.plot(prog_pred[i], label="pred", lw=1.4)
        ax.set_title(meta[i]["action"], fontsize=9)
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(fig_dir) / "progress_curves.png", dpi=130)
    plt.close(fig)


def object_identity_metrics(y_true, y_pred, labels, groups=None):
    if groups is None:
        groups = VERB_GROUPS
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    groups = {k: [label_to_id[lbl] for lbl in v if lbl in label_to_id] for k, v in groups.items()}
    all_ids = sorted({i for ids in groups.values() for i in ids})
    out = {}
    tot = {"n": 0, "same_verb": 0, "correct": 0, "confused": 0, "cross_verb": 0}
    for name, ids in groups.items():
        true_in = np.isin(y_true, ids)
        pred_in = np.isin(y_pred, ids)
        n = int(true_in.sum())
        same_group = true_in & pred_in
        denom = int(same_group.sum())
        correct = int((same_group & (y_pred == y_true)).sum())
        confused = int((same_group & (y_pred != y_true)).sum())
        out[name] = {
            "n": n,
            "verb_recall": float(denom / n) if n else 0.0,
            "object_acc_given_verb": float(correct / denom) if denom else 0.0,
            "object_confusion_rate": float(confused / n) if n else 0.0,
        }
        tot["n"] += n
        tot["same_verb"] += denom
        tot["correct"] += correct
        tot["confused"] += confused
        tot["cross_verb"] += int((true_in & np.isin(y_pred, all_ids) & ~pred_in).sum())
    # Pooled aggregates the per-verb groups so a Take<->Put-down verb swap counts
    # as a cross-verb error, not object confusion (docs/phase3_metric_fix_proposal.md).
    # The old merged-supergroup number is kept under an explicit name for continuity.
    supergroup = np.isin(y_true, all_ids) & np.isin(y_pred, all_ids)
    supergroup_confused = int((supergroup & (y_pred != y_true)).sum())
    n = tot["n"]
    out["pooled"] = {
        "n": n,
        "verb_recall": float(tot["same_verb"] / n) if n else 0.0,
        "object_acc_given_verb": float(tot["correct"] / tot["same_verb"]) if tot["same_verb"] else 0.0,
        "object_confusion_rate": float(tot["confused"] / n) if n else 0.0,
        "cross_verb_rate": float(tot["cross_verb"] / n) if n else 0.0,
        "takeput_supergroup_confusion_rate": float(supergroup_confused / n) if n else 0.0,
    }
    return out


def plot_training_curves(run, fig_dir):
    hist = json.load(open(Path(run) / "history.json"))
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in hist], label="val")
    ax[1].axhline(max(h["val_acc"] for h in hist), ls="--", c="gray", lw=0.8)
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "training_curves.png", dpi=130); plt.close(fig)


def plot_confusion(y_true, y_pred, labels, fig_dir):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Row-normalized confusion matrix (val)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.5 else "black", fontsize=6)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "confusion_matrix.png", dpi=130); plt.close(fig)
    return cm


def plot_per_class(y_true, y_pred, labels, counts, fig_dir):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    per_acc = cm.diagonal() / cm.sum(1).clip(min=1)
    per_f1 = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=range(len(labels)),
        zero_division=0,
    )
    order = np.argsort(per_acc)
    fig, ax = plt.subplots(figsize=(9, 6))
    yy = np.arange(len(labels))
    ax.barh(yy - 0.2, per_acc[order], height=0.4, label="accuracy")
    ax.barh(yy + 0.2, per_f1[order], height=0.4, label="F1")
    ax.set_yticks(yy); ax.set_yticklabels([f"{labels[i]} (n={counts[i]})" for i in order], fontsize=8)
    ax.set_xlim(0, 1); ax.legend(); ax.set_title("Per-class accuracy & F1 (val, sorted)")
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "per_class_metrics.png", dpi=130); plt.close(fig)
    rows = [{"label": labels[i], "n": int(counts[i]), "accuracy": float(per_acc[i]), "f1": float(per_f1[i])}
            for i in range(len(labels))]
    return rows


def plot_tsne(feats, y_true, labels, fig_dir):
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(feats)
    fig, ax = plt.subplots(figsize=(9, 8))
    cmap = plt.get_cmap("tab20")
    for c in range(len(labels)):
        m = y_true == c
        ax.scatter(emb[m, 0], emb[m, 1], s=8, color=cmap(c % 20), label=labels[c])
    ax.legend(fontsize=7, markerscale=1.5, ncol=2)
    ax.set_title("t-SNE of ST-GCN features (val)")
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "tsne_features.png", dpi=130); plt.close(fig)


def plot_expert_beginner(y_true, y_pred, meta, fig_dir):
    exp = np.array([m["expert"] for m in meta])
    correct = y_true == y_pred
    acc_exp = correct[exp].mean() if exp.any() else 0.0
    acc_beg = correct[~exp].mean() if (~exp).any() else 0.0
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["expert", "beginner"], [acc_exp, acc_beg], color=["#2a9d8f", "#e76f51"])
    for b, v, n in zip(bars, [acc_exp, acc_beg], [exp.sum(), (~exp).sum()]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy"); ax.set_title("Accuracy by subject expertise (val)")
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "expert_vs_beginner.png", dpi=130); plt.close(fig)
    return {"expert_acc": float(acc_exp), "beginner_acc": float(acc_beg),
            "n_expert": int(exp.sum()), "n_beginner": int((~exp).sum())}


def measure_latency(model, X, fig_dir):
    results = {}
    for dev_name in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        dev = torch.device(dev_name)
        m = model.to(dev)
        for bs in [1, 8, 32]:
            xb = X[:bs].to(dev)
            with torch.no_grad():  # warmup
                for _ in range(3):
                    m(xb)
                if dev_name == "mps":
                    torch.mps.synchronize()
                t0 = time.time()
                reps = 20
                for _ in range(reps):
                    m(xb)
                if dev_name == "mps":
                    torch.mps.synchronize()
                dt = (time.time() - t0) / reps
            results[f"{dev_name}_bs{bs}"] = {"total_ms": dt * 1e3, "per_clip_ms": dt * 1e3 / bs}
    model.to(get_device())
    # bar chart of per-clip latency
    keys = list(results)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(keys, [results[k]["per_clip_ms"] for k in keys], color="#457b9d")
    for i, k in enumerate(keys):
        ax.text(i, results[k]["per_clip_ms"], f"{results[k]['per_clip_ms']:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("ms per clip"); ax.set_title("Inference latency (4 s clip, 21 joints)")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "latency.png", dpi=130); plt.close(fig)
    return results


def simulate_online_delay(model, X, y, meta, device, fig_dir, t_full=None):
    """Measure accuracy on growing clip prefixes padded with the latest frame."""
    t_full = X.shape[2] if t_full is None else t_full
    if not 1 <= t_full <= X.shape[2]:
        raise ValueError("clip prefix length must fit the input time axis")
    fracs = np.linspace(0.1, 1.0, 10)
    model.eval()
    n = min(400, len(X))  # subsample for speed
    idx = np.random.default_rng(0).choice(len(X), n, replace=False)
    acc_by_frac = []
    with torch.no_grad():
        for f in fracs:
            k = max(1, int(t_full * f))
            xb = X[idx].clone()
            xb[:, :, k:, :] = xb[:, :, k - 1 : k, :]
            preds = batched_forward(model, xb, device).argmax(1).numpy()
            acc_by_frac.append((preds == y[idx].numpy()).mean())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fracs * 100, acc_by_frac, "o-")
    ax.axhline(acc_by_frac[-1], ls="--", c="gray", lw=0.8, label="full-clip acc")
    ax.set_xlabel("% of action observed"); ax.set_ylabel("accuracy")
    ax.set_title("Early recognition: accuracy vs. observed fraction (val)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(Path(fig_dir) / "online_delay.png", dpi=130); plt.close(fig)
    return {"fracs": fracs.tolist(), "acc": [float(a) for a in acc_by_frac]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--run", default="outputs/run1")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tta", action="store_true",
                    help="temporal-window TTA; writes report_tta.json / "
                         "val_preds_tta.npz so the base report is preserved")
    args = ap.parse_args()
    device = get_device()
    suffix = "_tta" if args.tta else ""
    fig_dir = Path(args.run) / ("figures" + suffix)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model, classes, cfg = load_model(args.run, args.data, device)
    labels = [c["label"] for c in classes]
    Xva, yva = load_split(args.data, "val")
    if cfg.get("skeleton_streams"):
        if args.tta:
            # TTA windows/interpolates the input; derive-then-window is not
            # equivalent to window-then-derive for the velocity stream
            raise SystemExit("--tta is not supported with --skeleton-streams")
        parents = json.load(open(resolve_parents_path(cfg, args.data)))["parents"]
        Xva = build_streams(Xva, cfg["skeleton_streams"], cfg["stream_format"], parents)
    meta = json.load(open(Path(args.data) / "val_meta.json"))
    groups_path = Path(args.data) / "verb_groups.json"
    verb_groups = json.load(open(groups_path)) if groups_path.exists() else None

    rgb_va = None
    if cfg.get("rgb_features"):
        rgb_va = torch.from_numpy(np.load(cfg["rgb_features"])["val"])
    dur_va = None
    if cfg.get("duration_feature"):
        dur_va = load_durations(args.data, "val")
        dur_va = ((dur_va - cfg["duration_mean"]) / cfg["duration_std"]).unsqueeze(1)

    if cfg.get("progress_head", False):
        Xva, yva, prog_va, prog_mask_va = load_split(args.data, "val", with_progress=True)
        logits, prog_pred = batched_forward_progress(model, Xva, device)
        prog_true = prog_va.numpy()
        prog_mask = prog_mask_va.numpy()
    elif args.tta:
        logits = tta_logits(model, Xva, device, rgb=rgb_va, dur=dur_va)
    else:
        logits = batched_forward(model, Xva, device, rgb=rgb_va, dur=dur_va)
    y_pred = logits.argmax(1).numpy()
    y_true = yva.numpy()
    np.savez(Path(args.run) / f"val_preds{suffix}.npz", y_true=y_true, y_pred=y_pred, logits=logits.numpy())
    counts = np.bincount(y_true, minlength=len(labels))
    overall_acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    print(f"val accuracy {overall_acc:.4f}  macro-F1 {macro_f1:.4f}")

    plot_training_curves(args.run, fig_dir)
    plot_confusion(y_true, y_pred, labels, fig_dir)
    per_class = plot_per_class(y_true, y_pred, labels, counts, fig_dir)
    exp_beg = plot_expert_beginner(y_true, y_pred, meta, fig_dir)
    object_identity = object_identity_metrics(y_true, y_pred, labels, groups=verb_groups)
    pooled = object_identity["pooled"]
    print(
        "object_identity pooled:"
        f" n {pooled['n']} verb_recall {pooled['verb_recall']:.4f}"
        f" object_acc_given_verb {pooled['object_acc_given_verb']:.4f}"
        f" object_confusion_rate {pooled['object_confusion_rate']:.4f}"
        f" cross_verb_rate {pooled['cross_verb_rate']:.4f}"
    )

    report = {
        "val_accuracy": overall_acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "expert_vs_beginner": exp_beg,
        "object_identity": object_identity,
    }
    if cfg.get("progress_head", False):
        prog_pred_np = prog_pred.numpy()
        mae, state_acc, per_state = progress_metrics(prog_true, prog_pred_np, prog_mask)
        plot_progress_curves(prog_true, prog_pred_np, prog_mask, meta, fig_dir)
        report["progress"] = {
            "mae": mae,
            "state_accuracy": state_acc,
            "per_state_accuracy": per_state,
        }
        print(f"progress mae {mae:.4f}  state_acc {state_acc:.4f}")
    for k in ("seed", "data", "progress_head", "progress_weight", "balanced_sampler",
              "logit_adjust", "rgb_features", "factorized_head", "warmup_epochs",
              "ema", "augment", "duration_feature", "class_balanced_loss",
              "spatial_operator", "parameter_count"):
        if k in cfg:
            report[k] = cfg[k]
    if args.tta:
        report["tta"] = True
    if not args.quick and rgb_va is None:
        # these analyses run the skeleton-only pathway and would misrepresent
        # a fusion model (t-SNE of pre-fusion features, rgb-less forward)
        feats = batched_forward(model, Xva, device, features=True).numpy()
        plot_tsne(feats, y_true, labels, fig_dir)
        latency = measure_latency(model, Xva, fig_dir)
        report["latency"] = latency
        if cfg.get("skeleton_streams"):
            # prefix-padding a derived tensor leaves stale velocity at the
            # boundary; skip rather than plot a wrong curve
            print("skipping online_delay: not defined on derived-stream inputs")
        else:
            online = simulate_online_delay(model, Xva, yva, meta, device, fig_dir)
            report["online_delay"] = online
    json.dump(report, open(Path(args.run) / f"report{suffix}.json", "w"), indent=2)
    print("wrote figures to", fig_dir)
    if "latency" in report:
        print("latency (per clip):", {k: round(v["per_clip_ms"], 1) for k, v in report["latency"].items()})


if __name__ == "__main__":
    main()
