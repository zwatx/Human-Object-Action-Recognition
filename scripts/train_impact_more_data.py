"""Match optimizer work while adding real training recordings to IMPACT."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
import tempfile
from unittest.mock import patch

import numpy as np
import scipy
import torch

import extend_impact_gradient as extension
from har.evidence import sha256_file, write_once_json
import train_impact_front as pilot
from train_impact_hand_regions import adjusted_infer, criterion


ARMS = ("original_gradient", "extended_gradient")
SEEDS = (24107, 24121, 24133)
SOURCE = "scripts/train_impact_more_data.py"
DESIGN = "docs/research/har_impact_more_data_20261201.md"


def combine(original, more):
    offset = len(original[2])
    ids = {row["recording"] for row in original[4]}
    workers = {row["subject"] for row in original[4]}
    if any(row["recording"] in ids or row["subject"] not in workers for row in more[4]):
        raise ValueError("IMPACT gradient extension overlaps rows or crosses workers")
    rows = [*original[4], *({**row, "start": row["start"] + offset, "stop": row["stop"] + offset}
                            for row in more[4])]
    return tuple(np.concatenate((a, b)) for a, b in zip(original[:4], more[:4], strict=True)) + (rows,)


def chunk_budget(gradient):
    arm = ARMS[0]
    values = pilot.features(gradient, arm)
    model = pilot.model_for(arm)
    _, weights = pilot.train_tensors(gradient, values, **pilot.normalize(values), memory=model.memory_updates)
    return len(weights)


def fixed_budget_fit(gradient, checkpoint, arm, seed, budget):
    torch.manual_seed(seed)
    model = pilot.model_for(arm)
    values = pilot.features(gradient, arm)
    norm = pilot.normalize(values)
    training, weights = pilot.train_tensors(gradient, values, **norm, memory=model.memory_updates)
    validation, _ = pilot.train_tensors(checkpoint, pilot.features(checkpoint, arm),
                                        **norm, memory=model.memory_updates)
    support = np.stack([np.bincount(rows, minlength=pilot.CLASSES) for rows in gradient[2].T])
    ratio = support.max(axis=1, keepdims=True) / np.maximum(support, 1)
    class_weight = torch.from_numpy(np.minimum(np.sqrt(ratio), 4).astype(np.float32))
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best_score, best_state, history = float("inf"), None, []
    for _ in range(pilot.EPOCHS):
        model.train()
        draw = torch.multinomial(weights, budget, replacement=True, generator=rng)
        for batch in draw.split(pilot.BATCH):
            loss = criterion(model, tuple(v[batch] for v in training), class_weight)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite IMPACT extension training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        score = 0.
        count = 0
        with torch.inference_mode():
            for start in range(0, len(validation[0]), pilot.BATCH):
                batch = tuple(v[start:start + pilot.BATCH] for v in validation)
                rows = int(batch[-1].sum())
                score += rows * criterion(model, batch, class_weight).item()
                count += rows
        score /= count
        if not np.isfinite(score):
            raise ValueError("nonfinite IMPACT extension checkpoint loss")
        history.append(score)
        if score < best_score:
            best_score = score
            best_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    return best_state, norm, history


def score_arms(output, binding, gradients, held, fits, stream):
    predictions = {}
    for arm, data in gradients.items():
        recipes = {arm: ("long", "current")}
        with patch.object(pilot, "ARMS", recipes), patch.object(pilot, "infer", adjusted_infer(data)):
            values = pilot.evaluate(output, binding, data, held, fits, stream=stream)
        values.pop("gradient_majority")
        predictions.update(values)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    base, extra, output = (path.resolve() for path in (args.base, args.extra, args.output))
    cache = base / "cache"
    manifest, path, selection, bindings = pilot.registered_roles(base, cache)
    original = pilot.load_role(cache, manifest, selection, bindings, "gradient")
    additional, receipts, vocabulary = extension.load_extension(base, extra)
    extra_manifest = json.loads(pilot.verified(extra / "cache/manifest.json",
                                              receipts["feature_manifest_sha256"]).read_text())
    if (vocabulary != manifest["verbs"] or any(extra_manifest[key] != manifest[key] for key in (
            "vision_binary_sha256", "vision_macos", "torch_version"))):
        raise ValueError("IMPACT vocabulary or feature runtime changed in extension")
    gradients = dict(zip(ARMS, (original, combine(original, additional)), strict=True))
    pilot.SEEDS = SEEDS
    with patch.object(pilot, "ARMS", {ARMS[0]: ("long", "current")}):
        budget = chunk_budget(original)
    design = {
        "base_feature_manifest_sha256": sha256_file(path), **receipts,
        "arms": list(ARMS), "seeds": list(SEEDS), "epochs": pilot.EPOCHS, "batch_chunks": pilot.BATCH,
        "chunks_per_epoch": budget, "optimizer_steps_per_fit": pilot.EPOCHS * ((budget + pilot.BATCH - 1) // pilot.BATCH),
        "optimizer": {"name": "AdamW", "learning_rate": .001, "weight_decay": .0001, "clip_norm": 5},
        "checkpoint": "earliest minimum corrected unweighted NLL plus boundary BCE",
        "gradient_counts": {arm: {"recordings": len(data[4]), "updates": len(data[2])}
                            for arm, data in gradients.items()},
        "model": pilot.PLAN, "device": "cpu", "scope": "external exploration", "promotion": "none",
        "runtime": {
            "python": platform.python_version(), "architecture": platform.machine(),
            "macos": platform.mac_ver()[0], "torch": str(torch.__version__),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        },
        "sources": {name: sha256_file(pilot.PROJECT / name) for name in (
            *pilot.SOURCES, SOURCE, extension.SOURCE, DESIGN, "scripts/train_impact_hand_regions.py",
        )},
    }
    registration = output / "registration.json"
    if args.stage == "train" and not registration.exists():
        write_once_json(registration, design)
    if registration.is_symlink() or json.loads(registration.read_text()) != design:
        raise ValueError("IMPACT more-data registration changed")
    binding = sha256_file(registration)
    if args.stage == "train":
        checkpoint = pilot.load_role(cache, manifest, selection, bindings, "checkpoint")

        def fit(gradient, checkpoint, arm, seed):
            return fixed_budget_fit(gradient, checkpoint, arm, seed, budget)

        for arm, data in gradients.items():
            with patch.object(pilot, "ARMS", {arm: ("long", "current")}), patch.object(pilot, "fit", fit):
                pilot.train_all(output, binding, data, checkpoint)
        return
    fits = {}
    for arm, seed in product(ARMS, SEEDS):
        key = f"{arm}_s{seed}"
        fits[key] = pilot.read_fit(output / key, {"arm": arm, "seed": seed, "registration_sha256": binding})
    held = pilot.load_role(cache, manifest, selection, bindings, "held")
    evidence = output / "evidence"
    create = args.stage == "score" and not evidence.exists()
    predictions = score_arms(output, binding, gradients, held, fits, stream=not create)
    expected = {"labels": held[2], **predictions}

    def report(archive):
        return {**pilot.result_report(archive, binding, fits, held, predictions, vocabulary),
                "optimizer_steps_per_fit": design["optimizer_steps_per_fit"],
                "gradient_counts": design["gradient_counts"], "promotion": "none"}

    if create:
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            ready = Path(temporary) / "evidence"
            ready.mkdir()
            archive = ready / "predictions.npz"
            np.savez_compressed(archive, **expected)
            write_once_json(ready / "report.json", report(archive))
            ready.rename(evidence)
    else:
        archive, path = (evidence / key for key in ("predictions.npz", "report.json"))
        if evidence.is_symlink() or archive.is_symlink() or path.is_symlink():
            raise ValueError("unexpected IMPACT extension evidence symlink")
        with np.load(archive, allow_pickle=False) as saved:
            if set(saved.files) != set(expected):
                raise ValueError("IMPACT extension prediction keys changed")
            for key, value in expected.items():
                np.testing.assert_array_equal(saved[key], value)
        if json.loads(path.read_text()) != report(archive):
            raise ValueError("IMPACT extension replay metrics changed")
        if args.stage == "verify":
            target = evidence / "verification.json"
            certificate = {"report_sha256": sha256_file(path), "predictions_sha256": sha256_file(archive),
                           "models": len(fits), "all_streamed_predictions_exact": True}
            if not target.exists():
                write_once_json(target, certificate)
            if target.is_symlink() or json.loads(target.read_text()) != certificate:
                raise ValueError("IMPACT extension verification changed")
    lanes = json.loads((evidence / "report.json").read_text())["lanes"]
    for arm in ARMS:
        print(f"{arm}: accuracy {lanes[arm]['accuracy']:.2%}, "
              f"foreground macro F1 {lanes[arm]['foreground_verb_macro_f1']:.2%}", flush=True)


if __name__ == "__main__":
    main()
