#!/usr/bin/env python3
"""Fit and verify the matched causal-head regularization campaign in separate stages."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import platform
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn import functional as F

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import (
    BACKGROUND, CLASS_COUNT, checked_hash, class_summary, score_recording, source_recordings, summarize_rows,
)
from har.causal_seg import CHUNK_BODY_UPDATES, endpoint_targets, stable_segment_consistency_loss
from har.causal_step import cached_tcn_update
from har.evidence import capture_run_environment, confined_path, sha256_file, write_once_json
from summarize_causal_benchmark import METRICS, aggregate, require_grid, verify_pooled, verify_recording
from train_causal_benchmark_heads import chunk_tensors, make_model, recording_split, select_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = Path("configs/causal_regularization_20261128.json")
PARENT_PLAN = Path("configs/causal_temporal_benchmark_20261125.json")
PAYLOAD = Path("outputs/backbone_ablation_20260904/payload")
EMBEDDINGS = Path("outputs/causal_benchmark_20261125/embeddings")
STREAMS = Path("data/processed_xsubject_phase16/streams")
OUTPUT = Path("outputs/causal_regularization_20261128")
VARIANTS = ("raw", "ema")
BASELINE = "transition_raw"
CLASSES = list(range(CLASS_COUNT))
FEATURE_DIM = 256
CONDITION = {"name": "tcn", "history": "long", "features": "current", "prior_strength": 0}
SOURCE_FILES = (
    "requirements.txt", "scripts/build_backbone_ablation_cache.py",
    "scripts/cache_causal_benchmark_embeddings.py", "scripts/evaluate_causal_benchmark.py",
    "scripts/run_causal_regularization.py", "scripts/s3_campaign.py",
    "scripts/summarize_causal_benchmark.py", "scripts/train_causal_benchmark_heads.py",
    "src/har/causal_seg.py", "src/har/causal_step.py", "src/har/evidence.py",
    "src/har/stream_eval.py",
)


def names(rows):
    return [row["recording"] for row in rows]


def num_chunks(rows):
    return sum(ceil(len(row["labels"]) / CHUNK_BODY_UPDATES) for row in rows)


def row_indices(rows):
    return np.concatenate([np.arange(row["start"], row["stop"]) for row in rows])


def read_json(path):
    return json.loads(path.read_text())


def require_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"immutable receipt changed: {path}")
    else:
        write_once_json(path, value)


@contextmanager
def new_bundle(destination):
    """Publish a whole directory at once after all artifacts are written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".staging-") as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        yield staging
        # A concurrently published nonempty destination cannot be replaced by rename.
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(staging, destination)


def publish_report(staging, report, files):
    write_once_json(staging / "report.json", {
        **report, "artifacts": {name: sha256_file(staging / name) for name in files},
    })


def read_bundle(root, relative, files):
    directory = confined_path(root, relative, kind="directory")
    path = confined_path(directory, "report.json", kind="file")
    report = read_json(path)
    require_grid(report["artifacts"], files, f"{relative} artifacts")
    for name, digest in report["artifacts"].items():
        checked_hash(confined_path(directory, name, kind="file"), digest)
    return directory, report, sha256_file(path)


def load_npz(path, keys):
    with np.load(path, allow_pickle=False) as source:
        require_grid(source.files, keys, str(path))
        return {key: source[key] for key in keys}


def load_weights(directory, variant):
    return torch.load(directory / f"{variant}.pt", map_location="cpu", weights_only=True)


def runtime():
    processor = platform.processor()
    if platform.system() == "Darwin":
        processor = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True,
        ).strip()
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                processor = line.partition(":")[2].strip()
                break
    return {
        **capture_run_environment(), "device": "cpu", "processor": processor,
        "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


@dataclass(frozen=True)
class Run:
    backbone: int
    recipe: str
    seed: int
    fold: int | None

    @property
    def key(self):
        return f"backbone{self.backbone}_{self.recipe}_seed{self.seed}"

    @property
    def path(self):
        root = "full" if self.fold is None else f"crossfit/fold{self.fold}"
        return Path(root) / self.key


def normalization(embedding, gradient):
    features = select_rows(embedding, gradient)
    return {
        "mean": features.mean(axis=0, dtype=np.float64).astype(np.float32),
        "scale": np.maximum(features.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32),
    }


def training_stats(gradient):
    labels = np.concatenate([row["labels"] for row in gradient])
    counts = np.bincount(labels, minlength=CLASS_COUNT)
    prior = (counts + 1) / (counts.sum() + CLASS_COUNT)
    positives = sum(int(row["boundary_targets"].sum()) for row in gradient)
    if not 0 < positives < len(labels):
        raise ValueError("gradient split needs both transition and stable updates")
    return {
        "gradient_class_counts": counts.tolist(), "gradient_class_prior": prior.tolist(),
        "gradient_boundary_positives": positives,
        "boundary_positive_weight": (len(labels) - positives) / positives,
    }


def build_chunks(embedding, rows, norm, memory):
    # Pack only the named split before normalization or chunk construction.
    counts = np.array([row["stop"] - row["start"] for row in rows])
    cuts = np.r_[0, counts.cumsum()]
    local = [{"start": start, "stop": stop} for start, stop in zip(cuts[:-1], cuts[1:], strict=True)]
    return chunk_tensors(
        (select_rows(embedding, rows) - norm["mean"]) / norm["scale"],
        np.concatenate([row["labels"] for row in rows]),
        np.concatenate([row["boundary_targets"] for row in rows]),
        local, memory,
    )


def sampler_weights(transition_weights, sampler):
    if sampler == "transition2x":
        return transition_weights
    if sampler == "uniform":
        return torch.ones_like(transition_weights)
    raise ValueError(f"unknown sampler: {sampler}")


def batch_loss(model, batch, boundary_weight, consistency_weight=0.0):
    features, labels, boundaries, mask = batch
    logits, boundary_logits = model(features)
    loss = F.cross_entropy(logits[mask], labels[mask]) + F.binary_cross_entropy_with_logits(
        boundary_logits[mask], boundaries[mask], pos_weight=boundary_weight,
    )
    if consistency_weight:
        loss = loss + consistency_weight * stable_segment_consistency_loss(logits, labels, boundaries, mask)
    return loss


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, current in zip(ema.parameters(), model.parameters(), strict=True):
        average.lerp_(current, 1 - decay)


@torch.inference_mode()
def checkpoint_loss(model, tensors, boundary_weight, batch_size):
    model.eval()
    total_loss = 0.0
    total_rows = 0
    for start in range(0, len(tensors[0]), batch_size):
        batch = tuple(tensor[start:start + batch_size] for tensor in tensors)
        rows = int(batch[-1].sum())
        total_loss += batch_loss(model, batch, boundary_weight).item() * rows
        total_rows += rows
    return total_loss / total_rows


def fit_head(parent, recipe, decay, seed, inputs):
    """Fit one head, selecting the live and shadow states independently."""
    started = time.monotonic()
    train, transition_weights, validate, stats = inputs
    torch.manual_seed(seed)
    model = make_model(CONDITION, parent, train[0].shape[-1], CLASS_COUNT)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=parent["learning_rate"], weight_decay=parent["weight_decay"],
    )
    boundary_weight = torch.tensor(stats["boundary_positive_weight"], dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    weights = sampler_weights(transition_weights, recipe["sampler"])
    batch_size = parent["batch_size"]
    history, states, selected = [], {}, {}
    for epoch in range(parent["epochs"]):
        model.train()
        draw = torch.multinomial(weights, len(weights), replacement=True, generator=generator)
        total_loss = 0.0
        for ids in draw.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, tuple(tensor[ids] for tensor in train), boundary_weight,
                              recipe["consistency_weight"])
            loss.backward()
            optimizer.step()
            update_ema(ema, model, decay)
            total_loss += loss.item() * len(ids)
        losses = {
            key: checkpoint_loss(head, validate, boundary_weight, batch_size)
            for key, head in (("raw", model), ("ema", ema))
        }
        if not np.isfinite([total_loss, *losses.values()]).all():
            raise ValueError(f"nonfinite loss at epoch {epoch}")
        for key, head in (("raw", model), ("ema", ema)):
            if key not in selected or losses[key] < selected[key]["loss"]:
                selected[key] = {"epoch": epoch, "loss": losses[key]}
                states[key] = {name: value.detach().clone() for name, value in head.state_dict().items()}
        history.append({
            "train_loss": total_loss / len(weights), "checkpoint_loss": losses,
            "transition_chunks_drawn": int((transition_weights[draw] > 1).sum()),
        })
    return states, {
        "history": history, "selected": selected, "gradient_chunks": len(weights),
        "checkpoint_chunks": len(validate[0]), "transition_chunks": int((transition_weights > 1).sum()),
        "parameters": sum(value.numel() for value in model.parameters()),
        "memory_updates": model.memory_updates, "feature_dimensions": model.input_dim,
        "elapsed_seconds": time.monotonic() - started,
    }


def verify_causal_prefix(model, features, expected):
    """Compare batched, forward_stream, and cached inference at recording start."""
    prefix = features[:, :2 * model.memory_updates + 3]
    count = prefix.shape[1]
    torch.testing.assert_close(model(prefix), tuple(value[:, :count] for value in expected),
                               atol=2e-5, rtol=1e-5)
    state = None
    streamed = []
    for block in prefix.split(7, dim=1):
        logits, boundary, state = model.forward_stream(block, state)
        streamed.append((logits, boundary))
    torch.testing.assert_close(tuple(torch.cat(column, 1) for column in zip(*streamed)),
                               tuple(value[:, :count] for value in expected), atol=2e-5, rtol=1e-5)
    state = None
    cached = []
    for update in prefix.unbind(1):
        logits, boundary, state = cached_tcn_update(model, update, state)
        cached.append((logits, boundary))
    torch.testing.assert_close(tuple(torch.stack(column, 1) for column in zip(*cached)),
                               tuple(value[:, :count] for value in expected), atol=2e-5, rtol=1e-5)


@torch.inference_mode()
def predict(parent, state, embedding, rows, norm, *, check_prefix=False):
    model = make_model(CONDITION, parent, embedding.shape[1], CLASS_COUNT).eval()
    model.load_state_dict(state, strict=True)
    logits, boundaries = [], []
    for row in rows:
        features = (embedding[row["start"]:row["stop"]] - norm["mean"]) / norm["scale"]
        features = torch.from_numpy(features).unsqueeze(0)
        output = model(features)
        if check_prefix:
            verify_causal_prefix(model, features, output)
        logits.append(output[0][0].numpy())
        boundaries.append(output[1][0].sigmoid().numpy())
    result = np.concatenate(logits), np.concatenate(boundaries)
    if not all(np.isfinite(values).all() for values in result):
        raise ValueError("nonfinite prediction scores")
    return result


def stamps(rows):
    return {
        "recording": np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in rows]),
        "ends": np.concatenate([row["ends"] for row in rows]),
        "labels": np.concatenate([row["labels"] for row in rows]),
    }


def verify_stamps(data, rows):
    for key, expected in stamps(rows).items():
        np.testing.assert_array_equal(data[key], expected, err_msg=key)


def check_scores(logits, boundary, updates):
    if (logits.shape != (updates, CLASS_COUNT) or logits.dtype != np.float32
            or boundary.shape != (updates,) or boundary.dtype != np.float32
            or not np.isfinite(logits).all() or not np.isfinite(boundary).all()
            or np.any((boundary < 0) | (boundary > 1))):
        raise ValueError("invalid causal score shape, dtype or values")


def metric_block(recording_scores, targets):
    matrix = np.sum([row["update_confusion"] for row in recording_scores], axis=0)
    return {
        **summarize_rows(recording_scores, targets),
        "per_class": class_summary(matrix, CLASSES)["per_target_class"],
    }


def score_predictions(rows, predictions, targets):
    split = np.split(predictions, np.cumsum([len(row["labels"]) for row in rows])[:-1])
    evidence = [score_recording(row, values, targets) for row, values in zip(rows, split, strict=True)]
    return {
        "metrics": metric_block(evidence, targets), "per_recording": evidence,
        "by_subject": {
            subject: metric_block([row for row in evidence if row["subject"] == subject], targets)
            for subject in sorted({row["subject"] for row in rows})
        },
        "leave_one_recording_out": {
            name: metric_block([row for row in evidence if row["recording"] != name], targets)
            for name in names(rows) if len(rows) > 1
        },
    }


def verify_predictions(rows, predictions, evidence, targets):
    total = sum(len(row["labels"]) for row in rows)
    if predictions.shape != (total,) or predictions.dtype.kind not in "iu" or np.any(
        (predictions < 0) | (predictions >= CLASS_COUNT)
    ):
        raise ValueError("invalid argmax prediction timeline")
    split = np.split(predictions, np.cumsum([len(row["labels"]) for row in rows])[:-1])
    per_recording = evidence["per_recording"]
    if names(per_recording) != names(rows):
        raise ValueError("metric recording order or coverage changed")
    for row, predicted, saved in zip(rows, split, per_recording, strict=True):
        verify_recording(row, predicted, saved, targets)

    def pooled(indices, metrics):
        ev = [per_recording[i] for i in indices]
        truth = np.concatenate([rows[i]["labels"] for i in indices])
        predicted = np.concatenate([split[i] for i in indices])
        require_grid(metrics["per_target_class"], map(str, targets), "target classes")
        require_grid(metrics["per_class"], map(str, CLASSES), "all classes")
        verify_pooled(metrics, ev, truth, predicted, targets)
        class_rows = [metrics["per_class"][str(class_id)] for class_id in CLASSES]
        matrix = confusion_matrix(truth, predicted, labels=CLASSES)
        for key, counts in (("support", matrix.sum(1)), ("predicted", matrix.sum(0)), ("correct", matrix.diagonal())):
            np.testing.assert_array_equal([row[key] for row in class_rows], counts)
        np.testing.assert_allclose(
            [row["f1"] for row in class_rows],
            f1_score(truth, predicted, labels=CLASSES, average=None, zero_division=0), rtol=0, atol=1e-12,
        )

    pooled(list(range(len(rows))), evidence["metrics"])
    subjects = {row["subject"] for row in rows}
    require_grid(evidence["by_subject"], subjects, "subject metrics")
    for subject in subjects:
        pooled([i for i, row in enumerate(rows) if row["subject"] == subject], evidence["by_subject"][subject])
    omissions = evidence["leave_one_recording_out"]
    require_grid(omissions, names(rows) if len(rows) > 1 else [], "recording omissions")
    for i, name in enumerate(names(rows)):
        if len(rows) > 1:
            pooled([j for j in range(len(rows)) if j != i], omissions[name])


def metric_means(rows):
    return {
        key: fmean(values) if (values := [row[key] for row in rows if row[key] is not None]) else None
        for key in METRICS
    }


def lead_selection(plan, pooled, folds):
    """Rank fixed candidates by pooled backbone means after fit-only guardrails."""
    means = {arm: metric_means(list(metrics.values())) for arm, metrics in pooled.items()}
    gates = [*plan["min_metric_deltas"], "background_fpr", "update_accuracy"]
    if any(row[key] is None or not np.isfinite(row[key]) for row in means.values() for key in gates):
        raise ValueError("fit selection requires observed, finite guardrail metrics")
    order = plan["candidate_order"]
    baseline = means[BASELINE]
    candidates = {}
    for arm in order:
        deltas = {key: value - baseline[key] for key, value in means[arm].items()
                  if value is not None and baseline[key] is not None}
        fold_deltas = [
            fmean(folds[arm][backbone][fold] - folds[BASELINE][backbone][fold] for backbone in pooled[arm])
            for fold in range(len(plan["fit_subject_folds"]))
        ]
        positives = sum(delta > 0 for delta in fold_deltas)
        passes = (
            deltas["update_accuracy"] >= plan["min_accuracy_gain"]
            and positives >= plan["minimum_positive_folds"]
            and all(deltas[key] >= lower for key, lower in plan["min_metric_deltas"].items())
            and deltas["background_fpr"] <= plan["max_background_fpr_delta"]
        )
        candidates[arm] = {
            "mean_metrics": means[arm], "paired_deltas": deltas,
            "fold_accuracy_deltas": fold_deltas, "positive_folds": positives, "eligible": passes,
        }
    eligible = [arm for arm in order if candidates[arm]["eligible"]]
    lead = max(eligible, key=lambda arm: means[arm]["update_accuracy"], default=BASELINE)
    return lead, candidates


class Experiment:
    def __init__(self, plan_path, output, *, parent_path=PARENT_PLAN, payload=PAYLOAD,
                 embeddings=EMBEDDINGS, streams=STREAMS):
        self.plan = read_json(plan_path)
        self.output, self.streams = output, streams
        self.payload = payload
        parent_hash = checked_hash(parent_path, self.plan["parent_plan_sha256"])
        self.parent = read_json(parent_path)
        self.targets = self.parent["target_classes"]
        self.backbones = self.parent["backbones"]
        self.recipes = self.plan["recipes"]
        self.folds = self.plan["fit_subject_folds"]
        self.order = self.plan["candidate_order"]
        if (self.plan["schema"] != "har_causal_regularization_v1" or self.plan["promotion"] != "none"
                or CONDITION not in self.parent["conditions"]
                or self.plan["crossfit_head_seed"] not in self.parent["head_seeds"]):
            raise ValueError("matched long-TCN campaign contract changed")
        require_grid(self.recipes, ("transition", "uniform", "stable"), "training recipes")
        require_grid(self.order, (f"{recipe}_{variant}" for recipe, variant in
                                  itertools.product(self.recipes, VARIANTS)), "fixed candidates")
        if not 0 < self.plan["ema_decay"] < 1:
            raise ValueError("EMA decay must be strictly between zero and one")

        receipt_path = confined_path(payload, "payload_receipt.json", kind="file")
        payload_hash = checked_hash(receipt_path, self.parent["payload_receipt_sha256"])
        payload_receipt = read_json(receipt_path)
        manifest_path = confined_path(payload, "reference/manifest.json", kind="file")
        manifest_hash = checked_hash(manifest_path, payload_receipt["files"]["reference/manifest.json"])
        self.manifest = read_json(manifest_path)
        validate_recordings(self.manifest)
        if (payload_receipt["protected_final_opened"] is not False
                or payload_receipt["recordings"] != names(self.manifest["recordings"])
                or payload_receipt["rows"] != self.manifest["rows"]
                or self.manifest["class_count"] != CLASS_COUNT
                or self.manifest["background_id"] != BACKGROUND):
            raise ValueError("payload receipt or class protocol changed")
        gradient, checkpoint, self.calibration = recording_split(self.manifest["recordings"])
        self.fit = [row for row in self.manifest["recordings"] if row["role"] == "fit"]
        self.fit_stop = self.fit[-1]["stop"]
        self.gradient_names, self.checkpoint_names = names(gradient), names(checkpoint)
        if (len(gradient), len(checkpoint), len(self.calibration)) != (14, 8, 3) or (
            self.manifest["recordings"] != self.fit + self.calibration
        ):
            raise ValueError("expected 14 gradient, 8 checkpoint and 3 calibration recordings in a fit-first manifest")
        require_grid(itertools.chain.from_iterable(self.folds), {row["subject"] for row in self.fit}, "fit folds")
        if [len(fold) for fold in self.folds] != [2, 2, 2, 2]:
            raise ValueError("expected four two-subject fit folds")
        self.source_receipts = self.manifest["provenance"]["source_receipts"]
        require_grid(self.source_receipts, names(self.manifest["recordings"]), "stream provenance")
        self.label_hash = payload_receipt["files"]["reference/labels.i32"]
        if self.label_hash != self.manifest["receipts"]["labels.i32"]:
            raise ValueError("payload and manifest disagree on the reference labels")

        path = confined_path(embeddings, "receipt.json", kind="file")
        embedding_receipt_hash = checked_hash(path, self.plan["embedding_receipt_sha256"])
        receipt = read_json(path)
        if (receipt["protected_final_opened"] is not False or receipt["plan_sha256"] != parent_hash
                or receipt["payload_receipt_sha256"] != payload_hash):
            raise ValueError("embedding receipt protocol changed")
        self.embedding_paths = {
            backbone: confined_path(embeddings, f"embeddings_s{backbone}.npy", kind="file")
            for backbone in self.backbones
        }
        require_grid(receipt["embedding_sha256"], (path.name for path in self.embedding_paths.values()),
                     "embedding receipts")
        self.contract = {
            "plan_sha256": sha256_file(plan_path), "parent_plan_sha256": parent_hash,
            "payload_receipt_sha256": payload_hash, "manifest_sha256": manifest_hash,
            "embedding_receipt_sha256": embedding_receipt_hash,
            # Hash the combined files as opaque bytes. Only fit slices are exposed to fit stages.
            "embedding_sha256": {
                path.name: checked_hash(path, receipt["embedding_sha256"][path.name])
                for path in self.embedding_paths.values()
            },
            "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCE_FILES},
            "selection_opened": False, "protected_final_opened": False,
        }

    def _recordings(self, selected):
        receipts = {name: self.source_receipts[name] for name in names(selected)}
        for name in receipts:
            confined_path(self.streams, f"{name}.npz", kind="file")
        rows = source_recordings(
            {"recordings": selected, "provenance": {"source_receipts": receipts}},
            self.streams,
        )
        for row in rows:
            receipt = receipts[row["recording"]]
            ends, labels = row["ends"], row["labels"]
            fps = 1 / (receipt["bvh_frame_time_seconds"] * receipt["bvh_decimation_step"])
            if (len(ends) != receipt["updates"] or np.any(np.diff(ends) != 15)
                    or ends.dtype.kind not in "iu" or row["fps"] != fps
                    or np.any((labels < 0) | (labels >= CLASS_COUNT))):
                raise ValueError(f"source stream stamps or targets changed: {row['recording']}")
            _, row["boundary_targets"] = endpoint_targets(row["truth"], ends, BACKGROUND)
        return rows

    def _embedding(self, backbone, stop):
        path = self.embedding_paths[backbone]
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if array.shape != (self.manifest["rows"], FEATURE_DIM) or array.dtype != np.float32:
            raise ValueError(f"invalid frozen embedding shape or dtype: {path.name}")
        selected = array[:stop]
        if not np.isfinite(selected).all():
            raise ValueError(f"nonfinite permitted rows in {path.name}")
        return selected

    def splits(self, rows, fold):
        held = [] if fold is None else self.folds[fold]
        gradient = [row for row in rows if row["recording"] in self.gradient_names and row["subject"] not in held]
        checkpoint = [row for row in rows if row["recording"] in self.checkpoint_names and row["subject"] not in held]
        holdout = [row for row in rows if row["subject"] in held]
        require_grid(names(gradient + checkpoint + holdout), names(rows), "head split")
        return gradient, checkpoint, holdout

    def runs(self, lane, backbone=None):
        fold_ids = range(len(self.folds)) if lane == "crossfit" else [None]
        backbones = self.backbones if backbone is None else [backbone]
        seeds = [self.plan["crossfit_head_seed"]] if lane == "crossfit" else self.parent["head_seeds"]
        for fold, bb in itertools.product(fold_ids, backbones):
            yield [Run(bb, recipe, seed, fold) for recipe, seed in itertools.product(self.recipes, seeds)]

    def require_runs(self, lane):
        groups = list(self.runs(lane))
        root = confined_path(self.output, lane, kind="directory")
        if lane == "crossfit":
            require_grid((entry.name for entry in root.iterdir() if not entry.name.startswith(".")),
                         {group[0].path.parent.name for group in groups}, "crossfit folds")
        folders = {group[0].path.parent for group in groups}
        for relative in folders:
            folder = confined_path(self.output, relative, kind="directory")
            require_grid((entry.name for entry in folder.iterdir() if not entry.name.startswith(".")),
                         (run.key for group in groups for run in group if run.path.parent == relative),
                         str(relative))
        return [run for group in groups for run in group]

    def fit_contract(self, run, split):
        gradient, checkpoint, held = split
        return {
            "source_contract": self.contract, "backbone": run.backbone, "seed": run.seed,
            "recipe": run.recipe, "training_recipe": self.recipes[run.recipe],
            "ema_decay": self.plan["ema_decay"], "fold": run.fold,
            "held_subjects": [] if run.fold is None else self.folds[run.fold],
            "gradient_recordings": names(gradient), "checkpoint_recordings": names(checkpoint),
            "held_fit_recordings": names(held), "calibration_opened": False,
        }

    def read_run(self, run, split, embedding, *, reproduce_checkpoint=False):
        filenames = ["raw.pt", "ema.pt", "normalization.npz"]
        if run.fold is not None:
            filenames.append("held_scores.npz")
        directory, report, digest = read_bundle(self.output, run.path, filenames)
        gradient, checkpoint, _ = split
        if report["contract"] != self.fit_contract(run, split):
            raise ValueError(f"fit receipt changed: {run.path}")
        stats = training_stats(gradient)
        if any(report[key] != value for key, value in stats.items()):
            raise ValueError(f"gradient statistics changed: {run.path}")
        history = report["history"]
        if len(history) != self.parent["epochs"] or not np.isfinite([row["train_loss"] for row in history]).all():
            raise ValueError(f"fit epoch coverage changed: {run.path}")
        require_grid(report["selected"], VARIANTS, "checkpoint variants")
        for variant in VARIANTS:
            losses = [row["checkpoint_loss"][variant] for row in history]
            if not np.isfinite(losses).all():
                raise ValueError(f"nonfinite checkpoint history: {run.path}")
            epoch = int(np.argmin(losses))
            if report["selected"][variant] != {"epoch": epoch, "loss": losses[epoch]}:
                raise ValueError(f"checkpoint selection changed: {run.path}")
        norm = load_npz(directory / "normalization.npz", ("mean", "scale"))
        for key, value in normalization(embedding, gradient).items():
            np.testing.assert_array_equal(norm[key], value, err_msg=f"{run.path}: {key}")
            if norm[key].dtype != np.float32:
                raise ValueError(f"invalid feature normalization dtype: {run.path}")
        if (report["gradient_chunks"] != num_chunks(gradient) or report["checkpoint_chunks"] != num_chunks(checkpoint)
                or report["feature_dimensions"] != FEATURE_DIM or report["runtime"]["device"] != "cpu"
                or report["runtime"]["torch_threads"] != self.plan["torch_threads"]
                or report["runtime"]["torch_interop_threads"] != 1):
            raise ValueError(f"fit geometry or runtime contract changed: {run.path}")
        if reproduce_checkpoint:
            model = make_model(CONDITION, self.parent, FEATURE_DIM, CLASS_COUNT)
            validate, _ = build_chunks(embedding, checkpoint, norm, model.memory_updates)
            boundary_weight = torch.tensor(stats["boundary_positive_weight"], dtype=torch.float32)
            for variant in VARIANTS:
                model.load_state_dict(load_weights(directory, variant), strict=True)
                actual = checkpoint_loss(model, validate, boundary_weight, self.parent["batch_size"])
                np.testing.assert_allclose(actual, report["selected"][variant]["loss"], atol=2e-5, rtol=1e-5)
        return directory, report, digest, norm

    def preflight(self):
        rows = self._recordings(self.fit)
        for backbone in self.backbones:
            self._embedding(backbone, self.fit_stop)
        workload = {}
        for lane in ("crossfit", "full"):
            runs, training_steps, checkpoint_batches = 0, 0, 0
            for group in self.runs(lane):
                gradient, checkpoint, _ = self.splits(rows, group[0].fold)
                repeats = len(group) * self.parent["epochs"]
                batch = self.parent["batch_size"]
                runs += len(group)
                training_steps += repeats * ceil(num_chunks(gradient) / batch)
                checkpoint_batches += repeats * len(VARIANTS) * ceil(num_chunks(checkpoint) / batch)
            workload[lane] = {"fits": runs, "optimizer_steps": training_steps,
                              "checkpoint_forward_batches": checkpoint_batches}
        print(json.dumps({
            "fit_recordings": len(rows), "fit_updates": self.fit_stop,
            "closed_calibration_recordings": len(self.calibration),
            "workload": workload,
            "epochs_each": self.parent["epochs"], "checkpoint_passes_per_epoch": len(VARIANTS),
            "cpu_threads_per_worker": self.plan["torch_threads"],
            "contract": self.contract,
        }, indent=2))

    def train(self, lane, backbone):
        rows = self._recordings(self.fit)
        env = runtime()
        for group in self.runs(lane, backbone):
            split = self.splits(rows, group[0].fold)
            gradient, checkpoint, held = split
            embedding = self._embedding(group[0].backbone, self.fit_stop)
            pending = []
            for run in group:
                if (self.output / run.path).exists():
                    _, report, _, _ = self.read_run(run, split, embedding)
                    if report["runtime"] != env:
                        raise ValueError(f"runtime changed since completed fit: {run.path}")
                else:
                    pending.append(run)
            if not pending:
                continue
            norm = normalization(embedding, gradient)
            model = make_model(CONDITION, self.parent, FEATURE_DIM, CLASS_COUNT)
            train, weights = build_chunks(embedding, gradient, norm, model.memory_updates)
            validate, _ = build_chunks(embedding, checkpoint, norm, model.memory_updates)
            stats = training_stats(gradient)
            for run in pending:
                print(f"start {run.path}", flush=True)
                states, result = fit_head(self.parent, self.recipes[run.recipe], self.plan["ema_decay"], run.seed,
                                          (train, weights, validate, stats))
                with new_bundle(confined_path(self.output, run.path, must_exist=False)) as staging:
                    files = ["raw.pt", "ema.pt", "normalization.npz"]
                    for variant, state in states.items():
                        torch.save(state, staging / f"{variant}.pt")
                    np.savez_compressed(staging / "normalization.npz", **norm)
                    if held:
                        scores = stamps(held)
                        for variant, state in states.items():
                            scores[f"{variant}_logits"], scores[f"{variant}_boundary"] = predict(
                                self.parent, state, embedding, held, norm, check_prefix=True,
                            )
                        np.savez_compressed(staging / "held_scores.npz", **scores)
                        files.append("held_scores.npz")
                    publish_report(staging, {
                        **result, **stats, "contract": self.fit_contract(run, split), "runtime": env,
                    }, files)
                print(f"finish {run.path} ({result['elapsed_seconds']:.1f}s)", flush=True)

    def predict_weights(self, directory, variant, embedding, rows, norm, *, check_prefix=True):
        state = load_weights(directory, variant)
        return predict(self.parent, state, embedding, rows, norm, check_prefix=check_prefix)

    def lock_receipt(self, rows, *, reproduce=False):
        grid = self.require_runs("crossfit")
        crossfit_hashes = {}
        pooled = {arm: {} for arm in self.order}
        folds = {arm: {} for arm in self.order}
        breakdown = {arm: {} for arm in self.order}
        labels = stamps(rows)["labels"]
        fold_indices = [row_indices(self.splits(rows, fold)[-1]) for fold in range(len(self.folds))]
        keys = ["recording", "ends", "labels", *(f"{v}_{key}" for v in VARIANTS for key in ("logits", "boundary"))]
        for backbone in self.backbones:
            embedding = self._embedding(backbone, self.fit_stop)
            by_arm = {arm: np.full(self.fit_stop, -1, dtype=np.int64) for arm in self.order}
            for run in (item for item in grid if item.backbone == backbone):
                split = self.splits(rows, run.fold)
                held = split[-1]
                directory, _, digest, norm = self.read_run(run, split, embedding, reproduce_checkpoint=reproduce)
                crossfit_hashes[run.path.as_posix()] = digest
                saved = load_npz(directory / "held_scores.npz", keys)
                verify_stamps(saved, held)
                indices = row_indices(held)
                for variant in VARIANTS:
                    logits, boundary = saved[f"{variant}_logits"], saved[f"{variant}_boundary"]
                    check_scores(logits, boundary, len(indices))
                    if reproduce:
                        actual = self.predict_weights(directory, variant, embedding, held, norm)
                        np.testing.assert_allclose(logits, actual[0], atol=2e-5, rtol=1e-5)
                        np.testing.assert_allclose(boundary, actual[1], atol=2e-5, rtol=1e-5)
                        np.testing.assert_array_equal(logits.argmax(1), actual[0].argmax(1))
                    predictions = by_arm[f"{run.recipe}_{variant}"]
                    if np.any(predictions[indices] != -1):
                        raise ValueError("fit rows were scored by more than one held fold")
                    predictions[indices] = logits.argmax(axis=1)
            for arm, predictions in by_arm.items():
                if np.any(predictions == -1):
                    raise ValueError("fit crossfit predictions omit rows")
                evidence = score_predictions(rows, predictions, self.targets)
                if reproduce:
                    verify_predictions(rows, predictions, evidence, self.targets)
                key = str(backbone)
                pooled[arm][key] = evidence["metrics"]
                breakdown[arm][key] = {
                    "by_subject": evidence["by_subject"],
                    "leave_one_recording_out": evidence["leave_one_recording_out"],
                }
                folds[arm][key] = [
                    float(np.mean(predictions[index] == labels[index]))
                    for index in fold_indices
                ]
        lead, candidates = lead_selection(self.plan, pooled, folds)
        return {
            "source_contract": self.contract, "crossfit_reports_sha256": crossfit_hashes,
            "fit_subject_folds": self.folds, "fit_target_classes": self.targets,
            "fit_candidate_metrics": candidates, "pooled_fit_metrics_by_backbone": pooled,
            "fit_breakdown_by_backbone": breakdown,
            "fit_fold_accuracy_by_backbone": folds, "matched_baseline": BASELINE,
            "lead": lead, "calibration_opened": False, "promotion": "none",
        }

    def lock(self):
        receipt = self.lock_receipt(self._recordings(self.fit), reproduce=True)
        require_json(confined_path(self.output, "lock.json", must_exist=False), receipt)
        print(f"fit-only lead: {receipt['lead']}")

    def _locked_runs(self, *, reproduce=False):
        # Require and validate the lock and every full checkpoint receipt before any evaluation read.
        lock_path = confined_path(self.output, "lock.json", kind="file")
        lock = read_json(lock_path)
        fit_rows = self._recordings(self.fit)
        if lock != self.lock_receipt(fit_rows, reproduce=reproduce):
            raise ValueError("fit-only lock changed")
        split = self.splits(fit_rows, None)
        grid = self.require_runs("full")
        result = {}
        for backbone in self.backbones:
            embedding = self._embedding(backbone, self.fit_stop)
            for run in (item for item in grid if item.backbone == backbone):
                result[run] = self.read_run(run, split, embedding, reproduce_checkpoint=reproduce)
        return lock, sha256_file(lock_path), result

    def _replay_recordings(self):
        rows = self._recordings(self.calibration)
        label_path = confined_path(self.payload, "reference/labels.i32", kind="file")
        checked_hash(label_path, self.label_hash)
        labels = np.memmap(label_path, dtype="<i4", mode="r")
        if labels.shape != (self.manifest["rows"],):
            raise ValueError("reference label shape changed")
        np.testing.assert_array_equal(select_rows(labels, rows), stamps(rows)["labels"])
        return rows

    def replay_contract(self, lock, lock_hash, runs):
        return {
            "source_contract": self.contract, "fit_lock_sha256": lock_hash, "lead": lock["lead"],
            "matched_baseline": BASELINE, "reused_calibration": names(self.calibration),
            "calibration_stream_sha256": {
                name: self.source_receipts[name]["stream_sha256"] for name in names(self.calibration)
            },
            "training_reports_sha256": {run.path.as_posix(): info[2] for run, info in runs.items()},
            "target_classes": self.targets, "selection_opened": False, "protected_final_opened": False,
            "promotion": "none",
        }

    def report_summaries(self, singles, ensembles):
        return {
            "single_head_arm_means": aggregate(list(singles.values()), lambda row: row["arm"],
                                               lambda row: (row["backbone"], row["seed"]),
                                               lambda _: BASELINE, self.targets),
            "ensemble_arm_comparisons": aggregate(list(ensembles.values()), lambda row: row["arm"],
                                                  lambda _: None, lambda _: BASELINE, self.targets),
        }

    def replay(self):
        lock, lock_hash, runs = self._locked_runs()
        contract = self.replay_contract(lock, lock_hash, runs)
        if (self.output / "replay").exists():
            _, report, _ = read_bundle(self.output, "replay", ("predictions.npz",))
            if report["contract"] != contract:
                raise ValueError("calibration replay receipt changed")
            print("calibration replay already exists")
            return
        rows = self._replay_recordings()
        saved = stamps(rows)
        singles, ensembles = {}, {}
        member_probs = {arm: {} for arm in self.order}
        for backbone in self.backbones:
            embedding = self._embedding(backbone, self.manifest["rows"])
            for run, (directory, _, _, norm) in runs.items():
                if run.backbone != backbone:
                    continue
                for variant in VARIANTS:
                    arm = f"{run.recipe}_{variant}"
                    key = f"{run.key}_{variant}"
                    logits, boundary = self.predict_weights(directory, variant, embedding, rows, norm)
                    predicted = logits.argmax(axis=1)
                    saved.update({key: predicted, f"{key}_logits": logits, f"{key}_boundary": boundary})
                    member_probs[arm][key] = softmax(logits.astype(np.float64), axis=1)
                    singles[key] = {
                        "arm": arm, "backbone": backbone, "seed": run.seed,
                        **score_predictions(rows, predicted, self.targets),
                    }
        for arm, members in member_probs.items():
            key = f"ensemble_{arm}"
            predicted = np.mean(list(members.values()), axis=0).argmax(axis=1)
            saved[key] = predicted
            ensembles[key] = {
                "arm": arm, "members": list(members), "rule": "mean_probability_argmax",
                **score_predictions(rows, predicted, self.targets),
            }
        with new_bundle(confined_path(self.output, "replay", must_exist=False)) as staging:
            np.savez_compressed(staging / "predictions.npz", **saved)
            publish_report(staging, {
                "contract": contract, "runtime": runtime(), "units": "causal recording updates",
                "single_heads": singles, "ensembles": ensembles,
                **self.report_summaries(singles, ensembles),
            }, ["predictions.npz"])
        print(f"saved {len(singles)} single heads and {len(ensembles)} fixed ensembles")

    def verify(self):
        lock, lock_hash, runs = self._locked_runs(reproduce=True)
        directory, report, digest = read_bundle(self.output, "replay", ("predictions.npz",))
        if report["contract"] != self.replay_contract(lock, lock_hash, runs):
            raise ValueError("calibration replay provenance changed")
        singles, ensembles = report["single_heads"], report["ensembles"]
        expected = {f"{run.key}_{variant}": (run, variant) for run in runs for variant in VARIANTS}
        require_grid(singles, expected, "single calibration heads")
        require_grid(ensembles, (f"ensemble_{arm}" for arm in self.order), "calibration ensembles")
        rows = self._replay_recordings()
        updates = sum(len(row["labels"]) for row in rows)
        keys = ["recording", "ends", "labels", *ensembles,
                *(f"{key}{suffix}" for key in expected for suffix in ("", "_logits", "_boundary"))]
        saved = load_npz(directory / "predictions.npz", keys)
        verify_stamps(saved, rows)
        probs = {arm: {} for arm in self.order}
        for backbone in self.backbones:
            embedding = self._embedding(backbone, self.manifest["rows"])
            for key, (run, variant) in expected.items():
                if run.backbone != backbone:
                    continue
                arm = f"{run.recipe}_{variant}"
                evidence = singles[key]
                if (evidence["arm"], evidence["backbone"], evidence["seed"]) != (arm, backbone, run.seed):
                    raise ValueError(f"single-head identity changed: {key}")
                logits, boundary = saved[f"{key}_logits"], saved[f"{key}_boundary"]
                check_scores(logits, boundary, updates)
                run_dir, _, _, norm = runs[run]
                actual = self.predict_weights(run_dir, variant, embedding, rows, norm)
                np.testing.assert_allclose(logits, actual[0], atol=2e-5, rtol=1e-5)
                np.testing.assert_allclose(boundary, actual[1], atol=2e-5, rtol=1e-5)
                np.testing.assert_array_equal(saved[key], logits.argmax(1))
                np.testing.assert_array_equal(saved[key], actual[0].argmax(1))
                probs[arm][key] = softmax(logits.astype(np.float64), axis=1)
                verify_predictions(rows, saved[key], evidence, self.targets)
        for arm, members in probs.items():
            key = f"ensemble_{arm}"
            evidence = ensembles[key]
            if (evidence["arm"] != arm or evidence["members"] != list(members)
                    or evidence["rule"] != "mean_probability_argmax"):
                raise ValueError(f"fixed ensemble membership changed: {key}")
            np.testing.assert_array_equal(saved[key], np.stack(list(members.values())).mean(axis=0).argmax(1))
            verify_predictions(rows, saved[key], evidence, self.targets)
        if any(report[key] != value for key, value in self.report_summaries(singles, ensembles).items()):
            raise ValueError("paired calibration summaries changed")
        receipt = {
            "source_contract": self.contract, "replay_report_sha256": digest,
            "fit_lock_sha256": lock_hash, "lead": lock["lead"], "verified_crossfit_fits": len(lock["crossfit_reports_sha256"]),
            "verified_full_fits": len(runs), "verified_single_heads": len(singles),
            "verified_ensembles": len(ensembles), "protected_final_opened": False, "promotion": "none",
        }
        require_json(confined_path(self.output, "verification.json", must_exist=False), receipt)
        print(f"verified {len(singles)} single heads and {len(ensembles)} fixed ensembles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "crossfit", "lock", "train", "replay", "verify"))
    for option, default in (("plan", DEFAULT_PLAN), ("parent-plan", PARENT_PLAN), ("payload", PAYLOAD),
                            ("embeddings", EMBEDDINGS), ("streams", STREAMS), ("out", OUTPUT)):
        parser.add_argument(f"--{option}", type=Path, default=default)
    parser.add_argument("--backbone", type=int, help="limit a training stage to this registered backbone")
    args = parser.parse_args()
    if args.backbone is not None and args.stage not in ("crossfit", "train"):
        parser.error("--backbone is only available for crossfit and train")
    experiment = Experiment(args.plan, args.out, parent_path=args.parent_plan, payload=args.payload,
                            embeddings=args.embeddings, streams=args.streams)
    if args.backbone is not None and args.backbone not in experiment.backbones:
        parser.error("--backbone must belong to the frozen plan")
    torch.set_num_threads(experiment.plan["torch_threads"])
    torch.set_num_interop_threads(1)
    if args.stage in ("crossfit", "train"):
        experiment.train("crossfit" if args.stage == "crossfit" else "full", args.backbone)
    else:
        getattr(experiment, args.stage)()


if __name__ == "__main__":
    main()
