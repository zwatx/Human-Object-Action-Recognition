"""Compare causal body cues with or without wrist rotation on InHARD-DT only."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import scipy
from scipy.special import softmax
import torch
import torch.nn.functional as F

import cache_inhard_dt_updates as cache
from har.evidence import sha256_file, write_once_json
from train_causal_benchmark_heads import chunk_tensors, make_model


ARMS = ("body", "body_wrist")
SEEDS = (26501, 26513, 26539)
PLAN = {"hidden_dim": 128, "dropout": .2}
EPOCHS, BATCH = 40, 32
CLASSES = len(cache.TARGETS) + 1
WIDTH = cache.BODY_WIDTH + cache.WRIST_WIDTH
DESIGN = "docs/research/har_inhard_dt_wrist_20261201.md"
SOURCE = "scripts/train_inhard_dt_wrist.py"


def read_role(root, data, role):
    records, source_receipts, registration = data
    batches, receipts, rows = [], {}, []
    start = 0
    for name, entry in sorted(records.items()):
        if entry["role"] != role:
            continue
        binding = cache.identity(name, entry, source_receipts, registration)
        receipt, path, receipts[name] = cache.read_cache(root / "updates" / name, binding)
        count = receipt["updates"]
        with np.load(path, allow_pickle=False) as values:
            frames, body, wrist, labels = (values[key] for key in ("frames", "body", "wrist", "labels"))
            if (set(values.files) != {"frames", "body", "wrist", "labels"}
                    or not np.array_equal(frames, np.arange(count) * cache.STRIDE)
                    or body.shape != (count, cache.BODY_WIDTH) or wrist.shape != (count, cache.WRIST_WIDTH)
                    or any(value.dtype != np.float32 or not np.isfinite(value).all() for value in (body, wrist))
                    or labels.shape != (count,) or labels.dtype != np.int64
                    or np.any((labels < 0) | (labels > CLASSES))):
                raise ValueError("invalid digital-twin recording arrays")
        valid = labels < CLASSES
        changes = np.r_[False, (labels[1:] != labels[:-1]) & valid[1:] & valid[:-1]]
        batches.append((body, wrist, labels, changes))
        rows.append({"recording": name, "subject": entry["subject"], "start": start, "stop": start + count})
        start += count
    return (*[np.concatenate(values) for values in zip(*batches, strict=True)], rows), receipts


def inputs(data, arm):
    body, wrist, _, _, _ = data
    return np.concatenate((body, wrist if arm == "body_wrist" else np.zeros_like(wrist)), axis=1)


def normalizer(values):
    mean = values.mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(values.std(0, dtype=np.float64), 1e-4).astype(np.float32)
    return mean, std


def head():
    return make_model({"history": "long"}, PLAN, WIDTH, CLASSES)


def training_targets(labels, records):
    known = np.zeros(len(labels), dtype=np.bool_)
    valid = labels < CLASSES
    for row in records:
        start, stop = row["start"], row["stop"]
        known[start + 1:stop] = valid[start:stop - 1] & valid[start + 1:stop]
    # One integer preserves the two masks through the standard chunker.
    return labels * 2 + known.astype(np.int64), known


def criterion(model, batch, weights, boundary_weight):
    x, packed, change, mask = batch
    y = packed // 2
    mask = mask & (y < CLASSES)
    boundary_mask = mask & (packed % 2 == 1)
    logits, boundary = model(x)
    if not bool(mask.any()):
        return logits.sum() * 0, 0
    loss = F.cross_entropy(logits[mask], y[mask], weight=weights)
    if bool(boundary_mask.any()):
        loss = loss + .25 * F.binary_cross_entropy_with_logits(
            boundary[boundary_mask], change[boundary_mask], pos_weight=boundary_weight,
        )
    return loss, int(mask.sum())


def fit(gradient, checkpoint, arm, seed):
    torch.manual_seed(seed)
    model = head()
    values = inputs(gradient, arm)
    mean, std = normalizer(values)
    labels, changes, rows = gradient[2:]
    packed, known = training_targets(labels, rows)
    training, draw_weights = chunk_tensors((values - mean) / std, packed, changes, rows, model.memory_updates)
    checkpoint_labels, checkpoint_changes, checkpoint_rows = checkpoint[2:]
    checkpoint_targets, _ = training_targets(checkpoint_labels, checkpoint_rows)
    validation, _ = chunk_tensors((inputs(checkpoint, arm) - mean) / std, checkpoint_targets,
                                 checkpoint_changes, checkpoint_rows, model.memory_updates)
    valid = labels < CLASSES
    support = np.bincount(labels[valid], minlength=CLASSES)
    if not (support > 0).all() or not changes.any():
        raise ValueError("digital-twin gradient labels lack a required target or transition")
    weights = torch.from_numpy(np.minimum(np.sqrt(support.max() / support), 4).astype(np.float32))
    if np.any(changes & ~known):
        raise ValueError("positive transition has an unknown preceding class")
    boundary_weight = torch.tensor((int(known.sum()) - int(changes.sum())) / int(changes.sum()), dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best, best_state, history = float("inf"), None, []
    for _ in range(EPOCHS):
        model.train()
        draw = torch.multinomial(draw_weights, len(draw_weights), replacement=True, generator=rng)
        for batch in draw.split(BATCH):
            loss, count = criterion(model, tuple(v[batch] for v in training), weights, boundary_weight)
            if count:
                if not torch.isfinite(loss):
                    raise ValueError("digital-twin nonfinite train loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        model.eval()
        loss_sum, count = 0., 0
        with torch.inference_mode():
            for start in range(0, len(validation[0]), BATCH):
                loss, rows = criterion(model, tuple(v[start:start + BATCH] for v in validation), weights, boundary_weight)
                loss_sum += loss.item() * rows
                count += rows
        score = loss_sum / count
        if not np.isfinite(score):
            raise ValueError("digital-twin nonfinite checkpoint loss")
        history.append(score)
        if score < best:
            best = score
            best_state = {key: v.clone() for key, v in model.state_dict().items()}
    return best_state, mean, std, history


def read_fit(output, arm, seed, binding):
    path = output / f"{arm}_s{seed}"
    receipt_path = path / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if (path.is_symlink() or receipt_path.is_symlink() or receipt["arm"] != arm or receipt["seed"] != seed
            or receipt["registration_sha256"] != binding or set(receipt["sha256"]) != {"head.pt", "norm.npz"}
            or len(receipt["validation_loss"]) != EPOCHS or not np.isfinite(receipt["validation_loss"]).all()
            or int(np.argmin(receipt["validation_loss"])) != receipt["best_epoch"]):
        raise ValueError("digital-twin fit artifact changed")
    for file, digest in receipt["sha256"].items():
        cache.verified(path / file, digest)
    return path, sha256_file(receipt_path)


def train(output, binding, gradient, checkpoint):
    for arm, seed in product(ARMS, SEEDS):
        target = output / f"{arm}_s{seed}"
        if not target.exists():
            state, mean, std, history = fit(gradient, checkpoint, arm, seed)
            with tempfile.TemporaryDirectory(dir=output) as temp:
                ready = Path(temp) / "ready"
                ready.mkdir()
                torch.save(state, ready / "head.pt")
                np.savez_compressed(ready / "norm.npz", mean=mean, std=std)
                write_once_json(ready / "receipt.json", {
                    "arm": arm, "seed": seed, "registration_sha256": binding,
                    "validation_loss": history, "best_epoch": int(np.argmin(history)),
                    "sha256": {file: sha256_file(ready / file) for file in ("head.pt", "norm.npz")},
                })
                ready.rename(target)
        read_fit(output, arm, seed, binding)
        print(f"{arm} seed {seed}: fit verified", flush=True)


@torch.inference_mode()
def infer(model, values, records, stream):
    predictions = []
    for row in records:
        x = torch.from_numpy(values[row["start"]:row["stop"]]).unsqueeze(0)
        if stream:
            state = None
            for update in x.split(1, dim=1):
                logits, _, state = model.forward_stream(update, state)
                predictions.append(logits[0])
        else:
            predictions.append(model(x)[0][0])
    return torch.cat(predictions).numpy()


def evaluate(gradient, held, fits, stream):
    predictions = {}
    for arm in ARMS:
        values = inputs(held, arm)
        mean, std = normalizer(inputs(gradient, arm))
        members = []
        for seed in SEEDS:
            key = f"{arm}_s{seed}"
            path, _ = fits[key]
            with np.load(path / "norm.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(mean, saved["mean"])
                np.testing.assert_array_equal(std, saved["std"])
            model = head().eval()
            model.load_state_dict(torch.load(path / "head.pt", map_location="cpu", weights_only=True))
            probability = softmax(infer(model, (values - mean) / std, held[4], stream), axis=1)
            if not np.isfinite(probability).all():
                raise ValueError("invalid digital-twin probabilities")
            members.append(probability)
            predictions[key] = probability.argmax(1)
        predictions[arm] = np.mean(members, axis=0, dtype=np.float64).argmax(1)
    return predictions


def metrics(truth, predicted, records):
    valid = truth < CLASSES
    matrix = np.bincount(CLASSES * truth[valid] + predicted[valid],
                        minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    count = matrix.sum(1)
    denominator = count + matrix.sum(0)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(CLASSES), where=denominator > 0)
    recall = np.divide(matrix.diagonal(), count, out=np.zeros(CLASSES), where=count > 0)
    workers = {}
    for row in records:
        section = slice(row["start"], row["stop"])
        score = workers.setdefault(row["subject"], [0, 0])
        score[0] += int(((truth == predicted) & valid)[section].sum())
        score[1] += int(valid[section].sum())
    return {
        "update_accuracy": float(matrix.trace() / matrix.sum()),
        "target_macro_f1": float(f1[1:][count[1:] > 0].mean()),
        "other_false_positive_rate": float(matrix[0, 1:].sum() / count[0]),
        "class_support": count.tolist(), "confusion": matrix.tolist(), "recall": recall.tolist(),
        "worker_counts": workers, "ambiguous_updates_masked": int((~valid).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, output = args.root, args.output
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    data = cache.registered_data(root)
    gradient, gradient_receipts = read_role(root, data, "gradient")
    checkpoint, checkpoint_receipts = read_role(root, data, "checkpoint")
    design = {
        "feature_registration_sha256": data[-1], "gradient_receipts": gradient_receipts,
        "checkpoint_receipts": checkpoint_receipts, "arms": list(ARMS), "seeds": list(SEEDS), "epochs": EPOCHS,
        "batch": BATCH, "model": PLAN, "width": WIDTH, "classes": ["other", *cache.TARGETS],
        "optimizer": {"name": "AdamW", "learning_rate": .001, "weight_decay": .0001, "clip_norm": 5},
        "sources": {name: sha256_file(cache.PROJECT / name) for name in (
            SOURCE, DESIGN, cache.SOURCE, "scripts/train_causal_benchmark_heads.py", "src/har/causal_seg.py",
        )},
        "runtime": {"torch": str(torch.__version__), "python": platform.python_version(), "arch": platform.machine(),
                    "macos": platform.mac_ver()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                    "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads()},
        "scope": "external digital twin only", "promotion": "none",
    }
    registration = output / "registration.json"
    if args.stage == "train" and not registration.exists():
        write_once_json(registration, design)
    if registration.is_symlink() or json.loads(registration.read_text()) != design:
        raise ValueError("digital-twin model registration changed")
    bound = sha256_file(registration)
    if args.stage == "train":
        train(output, bound, gradient, checkpoint)
        return
    fits = {f"{arm}_s{seed}": read_fit(output, arm, seed, bound) for arm, seed in product(ARMS, SEEDS)}
    held, held_receipts = read_role(root, data, "held")
    evidence = output / "evidence"
    create = args.stage == "score" and not evidence.exists()
    predictions = evaluate(gradient, held, fits, stream=not create)
    expected = {"labels": held[2], **predictions}

    def report(archive):
        return {"registration_sha256": bound, "predictions_sha256": sha256_file(archive),
                "fit_receipts_sha256": {key: digest for key, (_, digest) in fits.items()},
                "held_feature_receipts": held_receipts, "held_updates": len(held[2]),
                "lanes": {name: metrics(held[2], value, held[4]) for name, value in predictions.items()}}

    if create:
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            ready = Path(temporary) / "ready"
            ready.mkdir()
            archive = ready / "predictions.npz"
            np.savez_compressed(archive, **expected)
            write_once_json(ready / "report.json", report(archive))
            ready.rename(evidence)
    else:
        archive, path = (evidence / key for key in ("predictions.npz", "report.json"))
        if evidence.is_symlink() or archive.is_symlink() or path.is_symlink():
            raise ValueError("unexpected digital-twin evidence symlink")
        with np.load(archive, allow_pickle=False) as saved:
            if set(saved.files) != set(expected):
                raise ValueError("digital-twin prediction arrays changed")
            for key, value in expected.items():
                np.testing.assert_array_equal(saved[key], value)
        if json.loads(path.read_text()) != report(archive):
            raise ValueError("digital-twin replay metrics changed")
        if args.stage == "verify":
            certificate = {"report_sha256": sha256_file(path), "all_streamed_predictions_exact": True, "models": len(fits)}
            target = evidence / "verification.json"
            if not target.exists():
                write_once_json(target, certificate)
            if target.is_symlink() or json.loads(target.read_text()) != certificate:
                raise ValueError("digital-twin verification changed")
    for arm in ARMS:
        print(arm, metrics(held[2], predictions[arm], held[4]), flush=True)


if __name__ == "__main__":
    main()
