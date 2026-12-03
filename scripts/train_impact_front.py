"""Train and verify an external worker-disjoint IMPACT causal verb comparison."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.special import softmax
import torch
import torch.nn.functional as F

from cache_impact_front_features import HAND_WIDTH, RGB_WIDTH, STRIDE, WEIGHTS, WEIGHTS_SHA
from har.evidence import sha256_file, write_once_json
from har.stream_eval import f1_overlap_counts, timeline_to_segments
from prepare_impact_front import ANNOTATIONS_SHA, REVISION, choose_recordings
from train_causal_benchmark_heads import chunk_tensors, make_model


PROJECT = Path(__file__).resolve().parents[1]
CLASSES = 23
WIDTH = RGB_WIDTH + HAND_WIDTH
SEEDS = (12803, 12809, 12821)
EPOCHS = 40
BATCH = 32
ARMS = {
    "rgb_snapshot": ("none", "zero"),
    "rgb_temporal": ("long", "zero"),
    "rgb_hand_temporal": ("long", "current"),
    "rgb_delayed_hand_temporal": ("long", "delayed"),
}
ROLES = ("gradient", "checkpoint", "held")
PLAN = {"hidden_dim": 128, "dropout": .2}
DELAY = 12
SOURCES = (
    "scripts/train_impact_front.py", "scripts/cache_impact_front_features.py",
    "scripts/prepare_impact_front.py", "scripts/impact/SampleFront.swift",
    "scripts/train_causal_benchmark_heads.py", "src/har/causal_seg.py",
    "src/har/stream_eval.py", "src/har/evidence.py",
)


def verified(path, digest):
    if path.is_symlink() or sha256_file(path) != digest:
        raise ValueError(f"input receipt changed: {path}")
    return path


def model_for(arm):
    return make_model({"history": ARMS[arm][0]}, PLAN, WIDTH, CLASSES * 2)


def registered_roles(root, cache):
    with ZipFile(verified(root / "annotations.zip", ANNOTATIONS_SHA)) as archive:
        selection = choose_recordings(archive)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["git_revision"] != REVISION or manifest["annotations_sha256"] != ANNOTATIONS_SHA
            or manifest["stride"] != STRIDE or len(manifest["verbs"]) != CLASSES
            or set(selection) != set(manifest["recordings"])):
        raise ValueError("unexpected feature cohort")
    bindings = {
        "python_source_sha256": sha256_file(PROJECT / "scripts/cache_impact_front_features.py"),
        "vision_source_sha256": sha256_file(PROJECT / "scripts/impact/SampleFront.swift"),
        "rgb_weights_sha256": WEIGHTS_SHA,
        "media_receipt_sha256": sha256_file(root / "front_receipt.json"),
    }
    verified(root / WEIGHTS, WEIGHTS_SHA)
    if any(manifest[key] != digest for key, digest in bindings.items()):
        raise ValueError("feature producer sources or inputs changed")
    workers = {role: {name.split("_")[0] for name, assigned in selection.items() if assigned == role}
               for role in ROLES}
    if any(left & right for i, left in enumerate(workers.values()) for right in list(workers.values())[i + 1:]):
        raise ValueError("participant crosses fit roles")
    common_bindings = {key: manifest[key] for key in (
        *bindings, "annotations_sha256", "vision_binary_sha256", "vision_macos", "torch_version",
    )}
    return manifest, manifest_path, selection, common_bindings


def load_role(cache, manifest, selection, bindings, role):
    appearance, geometry, labels, boundaries, records = [], [], [], [], []
    start = 0
    for name, assigned in sorted(selection.items()):
        if assigned != role:
            continue
        folder = cache / name
        receipt = json.loads(verified(folder / "receipt.json", manifest["recordings"][name]).read_text())
        count = receipt["updates"]
        if (folder.is_symlink() or receipt["role"] != role or receipt["recording"] != name
                or count <= 0 or receipt["bindings"] != bindings
                or set(receipt["sha256"]) != {"features.npz", "machine_landmarks.json"}):
            raise ValueError("feature role or identity changed")
        verified(folder / "machine_landmarks.json", receipt["sha256"]["machine_landmarks.json"])
        with np.load(verified(folder / "features.npz", receipt["sha256"]["features.npz"]), allow_pickle=False) as file:
            rgb, hand, targets = (file[key] for key in ("rgb", "hands", "labels"))
            if (not np.array_equal(file["frames"], np.arange(count) * STRIDE)
                    or rgb.shape != (count, RGB_WIDTH) or hand.shape != (count, HAND_WIDTH)
                    or rgb.dtype != np.float32 or hand.dtype != np.float32
                    or targets.dtype != np.int64 or targets.shape != (count, 2)
                    or targets.min() < 0 or targets.max() >= CLASSES
                    or not np.isfinite(rgb).all() or not np.isfinite(hand).all()):
                raise ValueError(f"invalid feature layout or label in {name}")
        boundary = np.concatenate(([False], np.any(targets[1:] != targets[:-1], axis=1)))
        records.append({"recording": name, "subject": name.split("_")[0], "start": start, "stop": start + count})
        start += count
        appearance.append(rgb)
        geometry.append(hand)
        labels.append(targets)
        boundaries.append(boundary)
    return tuple(np.concatenate(values) for values in (appearance, geometry, labels, boundaries)) + (records,)


def features(data, arm):
    rgb, hand, _, _, records = data
    variant = ARMS[arm][1]
    if variant == "zero":
        hand = np.zeros_like(hand)
    elif variant == "delayed":
        lagged = np.zeros_like(hand)
        for row in records:
            start, stop = row["start"], row["stop"]
            if stop - start > DELAY:
                lagged[start + DELAY:stop] = hand[start:stop - DELAY]
        hand = lagged
    return np.concatenate([rgb, hand], axis=1)


def normalize(gradient):
    return {"mean": gradient.mean(0, dtype=np.float64).astype(np.float32),
            "scale": np.maximum(gradient.std(0, dtype=np.float64), 1e-4).astype(np.float32)}


def train_tensors(data, inputs, mean, scale, memory):
    _, _, labels, boundaries, records = data
    combined = labels[:, 0] * CLASSES + labels[:, 1]
    return chunk_tensors((inputs - mean) / scale, combined, boundaries, records, memory)


def criterion(model, batch, class_weight):
    inputs, labels, boundaries, mask = batch
    verb, boundary = model(inputs)
    logits = verb[mask].reshape(-1, 2, CLASSES)
    ids = labels[mask]
    left = F.cross_entropy(logits[:, 0], ids // CLASSES, weight=class_weight[0])
    right = F.cross_entropy(logits[:, 1], ids % CLASSES, weight=class_weight[1])
    return (left + right) / 2 + .25 * F.binary_cross_entropy_with_logits(boundary[mask], boundaries[mask])


def fit(gradient, checkpoint, arm, seed):
    torch.manual_seed(seed)
    model = model_for(arm)
    train_values = features(gradient, arm)
    norm = normalize(train_values)
    training, weights = train_tensors(gradient, train_values, **norm, memory=model.memory_updates)
    validation, _ = train_tensors(checkpoint, features(checkpoint, arm), **norm, memory=model.memory_updates)
    support = np.stack([np.bincount(rows, minlength=CLASSES) for rows in gradient[2].T])
    square_root_inverse = np.sqrt(support.max(axis=1, keepdims=True) / np.maximum(support, 1))
    class_weight = torch.from_numpy(np.minimum(square_root_inverse, 4).astype(np.float32))
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best_score, best_state = float("inf"), None
    history = []
    for _ in range(EPOCHS):
        model.train()
        draw = torch.multinomial(weights, len(weights), replacement=True, generator=rng)
        for batch in draw.split(BATCH):
            loss = criterion(model, tuple(v[batch] for v in training), class_weight)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            score = 0.
            count = 0
            for start in range(0, len(validation[0]), BATCH):
                batch = tuple(v[start:start + BATCH] for v in validation)
                rows = int(batch[-1].sum())
                score += rows * criterion(model, batch, class_weight).item()
                count += rows
        score /= count
        if not np.isfinite(score):
            raise ValueError("nonfinite checkpoint loss")
        history.append(score)
        if score < best_score:
            best_score = score
            best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    return best_state, norm, history


def read_fit(folder, identity):
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if ({key: receipt[key] for key in identity} != identity
            or len(receipt["history"]) != EPOCHS or not np.isfinite(receipt["history"]).all()
            or receipt["best_epoch"] != int(np.argmin(receipt["history"]))
            or set(receipt["hashes"]) != {"head.pt", "normalization.npz"}):
        raise ValueError("invalid external fit receipt")
    for name, digest in receipt["hashes"].items():
        verified(folder / name, digest)
    return sha256_file(receipt_path)


def train_all(output, registration, gradient, checkpoint):
    for arm, seed in product(ARMS, SEEDS):
        folder = output / f"{arm}_s{seed}"
        identity = {"arm": arm, "seed": seed, "registration_sha256": registration}
        if not folder.exists():
            state, norm, history = fit(gradient, checkpoint, arm, seed)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                ready = Path(tmp) / "fit"
                ready.mkdir()
                torch.save(state, ready / "head.pt")
                np.savez_compressed(ready / "normalization.npz", **norm)
                write_once_json(ready / "receipt.json", {
                    **identity, "history": history, "best_epoch": int(np.argmin(history)),
                    "hashes": {name: sha256_file(ready / name) for name in ("head.pt", "normalization.npz")},
                })
                ready.rename(folder)
        read_fit(folder, identity)
        print(f"{arm} seed {seed}: fit verified", flush=True)


@torch.inference_mode()
def infer(model, inputs, records, *, stream):
    outputs = []
    for row in records:
        data = torch.from_numpy(inputs[row["start"]:row["stop"]]).unsqueeze(0)
        if not stream:
            logits, _ = model(data)
            outputs.append(logits[0])
            continue
        state = None
        for sample in data.split(1, dim=1):
            logits, _, state = model.forward_stream(sample, state)
            outputs.append(logits[0])
    return torch.cat(outputs).numpy().reshape(len(inputs), 2, CLASSES)


def measures(labels, predictions, records):
    def counts(true, predicted):
        return np.bincount(CLASSES * true.ravel() + predicted.ravel(), minlength=CLASSES**2).reshape(CLASSES, CLASSES)

    matrix = counts(labels, predictions)
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(CLASSES), where=denominator > 0)
    supports = matrix.sum(1)
    subject = defaultdict(lambda: [0, 0])
    overlap = np.zeros(3, dtype=np.int64)
    for row in records:
        true, predicted = (arr[row["start"]:row["stop"]] for arr in (labels, predictions))
        worker = subject[row["subject"]]
        worker[0] += int(np.sum(true == predicted))
        worker[1] += true.size
        for side in range(2):
            true_segments = timeline_to_segments(true[:, side] - 1)
            predicted_segments = timeline_to_segments(predicted[:, side] - 1)
            overlap += f1_overlap_counts(true_segments, predicted_segments, .5)
    tp, fp, fn = overlap
    return {
        "accuracy": float(np.trace(matrix) / matrix.sum()), "correct": int(np.trace(matrix)),
        "hand_updates": int(matrix.sum()), "foreground_verb_macro_f1": float(f1[1:][supports[1:] > 0].mean()),
        "segment_f1_at_50": float(2 * tp / (2 * tp + fp + fn)),
        "null_false_positive_rate": float(matrix[0, 1:].sum() / matrix[0].sum()),
        "per_worker_counts": dict(subject), "equal_worker_accuracy": fmean(a / b for a, b in subject.values()),
        "per_verb_support": supports.tolist(), "confusion": matrix.tolist(),
    }


def evaluate(output, registration, gradient, held, receipts, stream):
    predictions = {}
    for arm in ARMS:
        inputs = features(held, arm)
        expected_norm = normalize(features(gradient, arm))
        probabilities = []
        for seed in SEEDS:
            key = f"{arm}_s{seed}"
            folder = output / key
            if read_fit(folder, {"arm": arm, "seed": seed, "registration_sha256": registration}) != receipts[key]:
                raise ValueError("fit changed after collection")
            with np.load(folder / "normalization.npz", allow_pickle=False) as norm:
                for name, expected in expected_norm.items():
                    np.testing.assert_array_equal(norm[name], expected)
                values = (inputs - norm["mean"]) / norm["scale"]
            model = model_for(arm).eval()
            model.load_state_dict(torch.load(folder / "head.pt", weights_only=True))
            logits = infer(model, values, held[4], stream=stream)
            probabilities.append(softmax(logits, axis=-1))
            predictions[key] = logits.argmax(-1)
        predictions[arm] = np.mean(probabilities, axis=0, dtype=np.float64).argmax(-1)
    majority = np.stack([np.bincount(values, minlength=CLASSES) for values in gradient[2].T]).argmax(1)
    predictions["gradient_majority"] = np.broadcast_to(majority, held[2].shape)
    return predictions


def result_report(archive, registration, receipts, held, predictions, verbs):
    return {
        "registration_sha256": registration, "predictions_sha256": sha256_file(archive),
        "fits": receipts, "recordings": len(held[4]), "verbs": verbs,
        "lanes": {key: measures(held[2], values, held[4]) for key, values in predictions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "score", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cache = args.root / "cache"
    output = args.output
    manifest, path, selection, bindings = registered_roles(args.root, cache)
    specification = {
        "feature_manifest_sha256": sha256_file(path), "epochs": EPOCHS, "seeds": list(SEEDS),
        "recipes": {name: list(recipe) for name, recipe in ARMS.items()}, "batch_chunks": BATCH,
        "model": PLAN, "hands": ["left", "right"], "roles": selection, "device": "cpu",
        "threads": 3, "delay_updates": DELAY, "learning_rate": .001, "weight_decay": .0001,
        "sources_sha256": {name: sha256_file(PROJECT / name) for name in SOURCES},
        "selection": "earliest minimum checkpoint objective; gradients, normalizers and class weights use gradient workers",
        "scope": "external exploratory split within common IMPACT training; official validation and test closed",
        "promotion": "none",
    }
    registration = output / "registration.json"
    if args.command == "train" and not registration.exists():
        output.mkdir(parents=True, exist_ok=True)
        write_once_json(registration, specification)
    if json.loads(registration.read_text()) != specification:
        raise ValueError("external training registration changed")
    binding = sha256_file(registration)
    gradient = load_role(cache, manifest, selection, bindings, "gradient")
    if args.command == "train":
        checkpoint = load_role(cache, manifest, selection, bindings, "checkpoint")
        train_all(output, binding, gradient, checkpoint)
        return

    receipts = {}
    for arm, seed in product(ARMS, SEEDS):
        key = f"{arm}_s{seed}"
        receipts[key] = read_fit(output / key, {"arm": arm, "seed": seed, "registration_sha256": binding})
    held = load_role(cache, manifest, selection, bindings, "held")
    result = output / "evidence"
    if result.is_symlink():
        raise ValueError("unexpected evidence symlink")
    create = args.command == "score" and not result.exists()
    predictions = evaluate(output, binding, gradient, held, receipts, stream=not create)
    if create:
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            ready = Path(temporary) / "evidence"
            ready.mkdir()
            archive = ready / "predictions.npz"
            np.savez_compressed(archive, labels=held[2], **predictions)
            report = result_report(archive, binding, receipts, held, predictions, manifest["verbs"])
            write_once_json(ready / "report.json", report)
            ready.rename(result)
    else:
        archive = result / "predictions.npz"
        with np.load(archive, allow_pickle=False) as saved:
            if set(saved.files) != set(predictions) | {"labels"}:
                raise ValueError("held prediction keys changed")
            np.testing.assert_array_equal(held[2], saved["labels"])
            for key, classes in predictions.items():
                np.testing.assert_array_equal(classes, saved[key])
        report_path = result / "report.json"
        report = result_report(archive, binding, receipts, held, predictions, manifest["verbs"])
        if json.loads(report_path.read_text()) != report:
            raise ValueError("replayed metrics differ from the saved report")
        if args.command == "verify":
            receipt = {"report_sha256": sha256_file(report_path), "predictions_sha256": report["predictions_sha256"],
                       "models": len(receipts), "all_streamed_predictions_exact": True}
            target = result / "verification.json"
            if not target.exists():
                write_once_json(target, receipt)
            if json.loads(target.read_text()) != receipt:
                raise ValueError("verification receipt changed")
    for key in (*ARMS, "gradient_majority"):
        lane = report["lanes"][key]
        print(f"{key}: accuracy {lane['accuracy']:.2%}, foreground macro F1 {lane['foreground_verb_macro_f1']:.2%}", flush=True)


if __name__ == "__main__":
    main()
