#!/usr/bin/env python3
"""Compare matched temporal heads on the fit-internal November endpoint refits."""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy
import sklearn
import torch
from scipy.special import softmax

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import (
    BACKGROUND,
    CLASS_COUNT,
    checked_hash,
    score,
    summarize_rows,
)
from har.causal_seg import CHUNK_BODY_UPDATES, MEMORY_UPDATES, UPDATE_STRIDE, WINDOW_FRAMES, endpoint_targets
from har.evidence import EvidenceError, confined_path, sha256_file, write_once_json
from har.graph import Graph
from har.model import STGCN
from har.stream_eval import timeline_to_segments
from har.streams import build_streams
from har.train import ModelEMA, resolve_device
from s3_campaign import CALIBRATION_RECORDINGS, CHECKPOINT_RECORDINGS, FIT_RECORDINGS
from summarize_causal_benchmark import METRICS, cluster_delta, verify_bundle, verify_pooled
from train_causal_benchmark_heads import chunk_tensors, loss_batch, make_model, select_rows

ROOT = Path(__file__).resolve().parents[1]
PLAN = "configs/fresh_encoder_temporal_20261128.json"
ENDPOINT_PLAN = "configs/causal_endpoint_benchmark_20261125.json"
TEMPORAL_PLAN = "configs/causal_temporal_benchmark_20261125.json"
PAYLOAD = "outputs/backbone_ablation_20260904/payload"
MANIFEST = f"{PAYLOAD}/reference/manifest.json"
WINDOWS = "work/har-research-20261125/payload/windows.npy"
PREPARED = "work/har-research-20261125/endpoint-data/contract.json"
ENDPOINTS = "outputs/causal_benchmark_20261125/endpoints"
ARCHIVE = "outputs/causal_benchmark_20261125/endpoint_eval"
STREAM_DIRECTORY = "data/processed_xsubject_phase16/streams"
FAMILIES = {"joint": None, "joint_bone_velocity": "joint,bone,vel"}
ENCODER_SEEDS = (0, 1, 2)
HEAD_SEEDS = (177, 241, 307)
VARIANTS = ("raw", "ema")
EMBEDDING_DIM = 256
TOLERANCE = 1e-5
FIT_ROWS = 18156
CALIBRATION_ROWS = 2090
GRADIENT_RECORDINGS = tuple(name for name in FIT_RECORDINGS if name not in CHECKPOINT_RECORDINGS)
ENCODER_KEYS = tuple(f"{family}_s{seed}" for family, seed in product(FAMILIES, ENCODER_SEEDS))
SOURCE_FILES = (
    "scripts/run_fresh_encoder_temporal.py",
    "scripts/train_causal_benchmark_heads.py",
    "scripts/build_backbone_ablation_cache.py",
    "scripts/s3_campaign.py",
    "scripts/evaluate_causal_benchmark.py",
    "scripts/summarize_causal_benchmark.py",
    "src/har/causal_seg.py",
    "src/har/evidence.py",
    "src/har/stream_eval.py",
    "src/har/model.py",
    "src/har/graph.py",
    "src/har/streams.py",
    "src/har/train.py",
    "requirements.txt",
)


@dataclass
class Sources:
    plan: dict
    manifest: dict
    parents: dict
    endpoints: dict
    hashes: dict


def input_path(relative):
    path = confined_path(ROOT, relative, kind="file")
    if path != ROOT / relative:
        raise ValueError(f"unexpected input alias: {relative}")
    return path


def read_json(path):
    return json.loads(path.read_text())


def load_bound_json(relative, digest):
    path = input_path(relative)
    checked_hash(path, digest)
    return read_json(path)


def validate_manifest(manifest, prepared):
    validate_recordings(manifest)
    if (
        manifest["rows"] != FIT_ROWS + CALIBRATION_ROWS
        or manifest["class_count"] != CLASS_COUNT
        or manifest["background_id"] != BACKGROUND
        or manifest["provenance"]["protected_final_arrays_opened"] is not False
        or manifest["provenance"]["protected_final_media_opened"] is not False
        or prepared["checkpoint_is_fit_internal"] is not True
        or prepared["calibration_used_for_training_or_selection"] is not False
        or prepared["stride_frames"] != UPDATE_STRIDE
    ):
        raise ValueError("parent dataset scope or cadence changed")
    streams = manifest["provenance"]["source_receipts"]
    by_name = {row["recording"]: row for row in manifest["recordings"]}
    if set(streams) != set(by_name):
        raise ValueError("stream receipts do not match manifest coverage")
    for role, names, total in (
        ("fit", GRADIENT_RECORDINGS, 12227),
        ("checkpoint", CHECKPOINT_RECORDINGS, 5929),
        ("calibration", CALIBRATION_RECORDINGS, CALIBRATION_ROWS),
    ):
        if prepared[f"{role}_recordings"] != list(names):
            raise ValueError(f"endpoint {role} recording roles changed")
        expected = []
        cursor = 0
        for name in names:
            row = by_name[name]
            count = row["stop"] - row["start"]
            stream = f"streams/{name}.npz"
            if (
                streams[name]["updates"] != count
                or prepared["receipts"][f"source_data/{stream}"]["sha256"] != streams[name]["stream_sha256"]
            ):
                raise ValueError(f"parent stream receipts disagree for {name}")
            expected.append({"recording": name, "subject": row["subject"], "stream": stream,
                             "start": cursor, "stop": cursor + count})
            cursor += count
        if cursor != total or prepared["slices"][role] != expected:
            raise ValueError(f"endpoint {role} recording slices changed")


def validate_endpoint(key, plan, launch, complete):
    family, seed = key.rsplit("_s", 1)
    seed = int(seed)
    if (
        complete["plan_sha256"] != launch["plan_sha256"]
        or complete["condition"] != family
        or complete["seed"] != seed
        or complete["epochs_completed"] != plan["epochs"]
        or complete["protected_final_opened"] is not False
    ):
        raise ValueError(f"endpoint completion receipt changed for {key}")
    folder = f"{ENDPOINTS}/{key}"
    artifacts = complete["artifact_sha256"]
    config = load_bound_json(f"{folder}/config.json", artifacts["config.json"])
    history = load_bound_json(f"{folder}/history.json", artifacts["history.json"])
    expected = {
        "data": str(Path(PREPARED).parent / "training"),
        "parents_json": str(Path(PREPARED).parent / "training/parents.json"),
        "seed": seed,
        "epochs": plan["epochs"],
        "min_epochs": plan["epochs"],
        "batch_size": plan["batch_size"],
        "lr": plan["learning_rate"],
        "device": launch["device"],
        "skeleton_streams": FAMILIES[family],
        "stream_format": "3d" if FAMILIES[family] else None,
        "spatial_operator": "stgcn",
        "adaptive_graph": False,
        "logit_adjust": 0.0,
        "rgb_features": None,
        "rgb_dim": 0,
        "duration_feature": False,
        "progress_head": False,
    }
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError(f"endpoint trainer configuration changed for {key}")
    if (
        [row["epoch"] for row in history] != list(range(plan["epochs"]))
        or any(not 0 <= row["val_acc"] <= 1 for row in history)
        or max(history, key=lambda row: row["val_acc"])["epoch"] != complete["best_epoch"]
    ):
        raise ValueError(f"endpoint checkpoint selection changed for {key}")
    checked_hash(input_path(f"{folder}/best.pt"), artifacts["best.pt"])
    return {"family": family, "seed": seed, "best_epoch": complete["best_epoch"],
            "artifacts": {name: artifacts[name] for name in ("best.pt", "config.json", "history.json")}}


def inspect_sources():
    plan_path = input_path(PLAN)
    plan = read_json(plan_path)
    if (
        plan["schema"] != "har_fresh_encoder_temporal_v1"
        or plan["scope"] != "exploratory_reused_inhard_calibration"
        or plan["families"] != list(FAMILIES)
        or plan["encoder_seeds"] != list(ENCODER_SEEDS)
        or plan["head_seeds"] != list(HEAD_SEEDS)
        or plan["ema_decay"] != 0.99
        or plan["feature_batch_size"] != 32
        or plan["target_classes"] != [2, 3, 8, 9]
        or plan["promotion"] != "none"
    ):
        raise ValueError("fresh-encoder plan changed")
    hashes = plan["source_sha256"]
    bound = (
        ENDPOINT_PLAN, TEMPORAL_PLAN, f"{PAYLOAD}/payload_receipt.json", PREPARED,
        f"{ENDPOINTS}/launch.json",
        *(f"{ENDPOINTS}/{key}/benchmark_complete.json" for key in ENCODER_KEYS),
    )
    if set(hashes) != {*bound, f"{ARCHIVE}/report.json"}:
        raise ValueError("source receipt coverage changed")
    metadata = {name: load_bound_json(name, hashes[name]) for name in bound}
    endpoint_plan = metadata[ENDPOINT_PLAN]
    temporal_plan = metadata[TEMPORAL_PLAN]
    prepared = metadata[PREPARED]
    launch = metadata[f"{ENDPOINTS}/launch.json"]
    payload = metadata[f"{PAYLOAD}/payload_receipt.json"]
    recipe = plan["fit_recipe"]
    if (
        recipe != {name: temporal_plan[name] for name in (
            "epochs", "batch_size", "hidden_dim", "dropout", "learning_rate", "weight_decay"
        )}
        or {"name": "tcn", "history": "long", "features": "current", "prior_strength": 0}
        not in temporal_plan["conditions"]
        or endpoint_plan["seeds"] != list(ENCODER_SEEDS)
        or launch["plan_sha256"] != hashes[ENDPOINT_PLAN]
        or launch["dataset_contract_sha256"] != hashes[PREPARED]
        or endpoint_plan["prepared_contract_sha256"] != hashes[PREPARED]
        or launch["protected_final_opened"] is not False
        or temporal_plan["payload_receipt_sha256"] != hashes[f"{PAYLOAD}/payload_receipt.json"]
        or payload["protected_final_opened"] is not False
    ):
        raise ValueError("parent launch or temporal recipe changed")
    trainer_sources = {"train.py", "model.py", "graph.py", "augment.py", "streams.py"}
    if set(launch["trainer_source_sha256"]) != trainer_sources:
        raise ValueError("endpoint launch source coverage changed")
    for filename, digest in launch["trainer_source_sha256"].items():
        checked_hash(input_path(f"src/har/{filename}"), digest)

    files = payload["files"]
    manifest = load_bound_json(MANIFEST, files["reference/manifest.json"])
    validate_manifest(manifest, prepared)
    if payload["recordings"] != [row["recording"] for row in manifest["recordings"]] or payload["rows"] != manifest["rows"]:
        raise ValueError("payload manifest coverage changed")
    classes = load_bound_json(f"{PAYLOAD}/classes.json", files["classes.json"])
    parents = load_bound_json(f"{PAYLOAD}/parents.json", files["parents.json"])
    if (
        [row["id"] for row in classes] != list(range(CLASS_COUNT))
        or classes[BACKGROUND]["label"] != "background"
        or len(parents["parents"]) != 21
        or any(prepared["receipts"][f"training/{name}"]["sha256"] != files[name]
               for name in ("classes.json", "parents.json"))
    ):
        raise ValueError("class order or graph disagrees with endpoint fit")
    endpoints = {
        key: validate_endpoint(key, endpoint_plan, launch, metadata[f"{ENDPOINTS}/{key}/benchmark_complete.json"])
        for key in ENCODER_KEYS
    }
    return Sources(plan, manifest, parents, endpoints, {
        **hashes,
        PLAN: sha256_file(plan_path),
        MANIFEST: files["reference/manifest.json"],
        WINDOWS: files["windows.npy"],
        f"{PAYLOAD}/parents.json": files["parents.json"],
        f"{PAYLOAD}/classes.json": files["classes.json"],
        **{f"src/har/{name}": digest for name, digest in launch["trainer_source_sha256"].items()},
        **{name: sha256_file(input_path(name)) for name in SOURCE_FILES},
    })


def partition_rows(sources, partition):
    if partition not in ("fit", "evaluation"):
        raise ValueError(f"unknown cache partition: {partition}")
    allowed = FIT_RECORDINGS if partition == "fit" else CALIBRATION_RECORDINGS
    rows = [row for row in sources.manifest["recordings"] if row["recording"] in allowed]
    if tuple(row["recording"] for row in rows) != allowed:
        raise ValueError(f"{partition} partition order changed")
    return rows


def binding(sources, partition):
    return [{
        **row,
        "stream_sha256": sources.manifest["provenance"]["source_receipts"][row["recording"]]["stream_sha256"],
        "first_end_frame": UPDATE_STRIDE,
        "last_end_frame": UPDATE_STRIDE * (row["stop"] - row["start"]),
        "update_stride_frames": UPDATE_STRIDE,
    } for row in partition_rows(sources, partition)]


def load_recordings(sources, partition):
    recordings = []
    cursor = 0
    for row in binding(sources, partition):
        name = row["recording"]
        source = sources.manifest["provenance"]["source_receipts"][name]
        path = input_path(f"{STREAM_DIRECTORY}/{name}.npz")
        checked_hash(path, row["stream_sha256"])
        with np.load(path, allow_pickle=False) as values:
            scalars = {
                "artifact_version": (np.int64, 1),
                "window": (np.int64, WINDOW_FRAMES),
                "stride": (np.int64, UPDATE_STRIDE),
                "bvh_frame_time_seconds": (np.float64, source["bvh_frame_time_seconds"]),
                "bvh_decimation_step": (np.int64, source["bvh_decimation_step"]),
            }
            for field, (dtype, expected) in scalars.items():
                value = values[field]
                if value.dtype != dtype or value.shape != () or value.item() != expected:
                    raise ValueError(f"stream {field} changed for {name}")
            if any(values[key].shape != () or values[key].dtype.kind != "U" or values[key].item() != expected
                   for key, expected in (("recording", name), ("split", "train"))):
                raise ValueError(f"stream identity changed for {name}")
            truth, ends = values["gt"], values["ends"]
        fps = 1.0 / (source["bvh_frame_time_seconds"] * source["bvh_decimation_step"])
        count = row["stop"] - row["start"]
        if (
            truth.ndim != 1 or truth.dtype != np.int64
            or np.any((truth < -1) | (truth >= BACKGROUND))
            or ends.shape != (count,) or ends.dtype != np.int64
            or not np.array_equal(ends, np.arange(UPDATE_STRIDE, len(truth), UPDATE_STRIDE))
            or not 0 < fps < 120
        ):
            raise ValueError(f"stream truth or update grid changed for {name}")
        labels, boundaries = endpoint_targets(truth, ends, BACKGROUND)
        recordings.append({
            **row, "start": cursor, "stop": cursor + count,
            "truth": truth, "ends": ends, "fps": fps, "labels": labels, "boundaries": boundaries,
            "segments": timeline_to_segments(truth),
        })
        cursor += count
    return recordings


def open_windows(sources):
    path = input_path(WINDOWS)
    checked_hash(path, sources.hashes[WINDOWS])
    windows = np.load(path, mmap_mode="r", allow_pickle=False)
    if windows.shape != (FIT_ROWS + CALIBRATION_ROWS, 3, WINDOW_FRAMES, 21) or windows.dtype != np.float32:
        raise ValueError("trailing window shape or dtype changed")
    return windows


def runtime(device):
    hardware = platform.machine()
    if sys.platform == "darwin":
        hardware = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    return {
        "device": str(device), "hardware": hardware, "cpu_count": os.cpu_count(),
        "platform": platform.platform(), "python": sys.version,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "environment": {name: os.environ[name] for name in (
            "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        ) if name in os.environ},
    }


def ensure_json(path, value):
    if path.resolve() != path:
        raise ValueError(f"unexpected receipt alias: {path}")
    if not path.exists():
        try:
            write_once_json(path, value)
        except EvidenceError:
            if not path.exists():
                raise
    if read_json(path) != value:
        raise ValueError(f"frozen contract changed: {path}")


@contextmanager
def publish(directory):
    """Expose a complete unit together with its receipt, with no partial reuse."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as temp:
        staging = Path(temp)
        yield staging
        if directory.exists():
            raise FileExistsError(f"another process published {directory}; rerun to validate it")
        staging.rename(directory)


def read_unit(directory, expected, filenames):
    path = directory / "receipt.json"
    if path.resolve() != path:
        raise ValueError(f"unexpected receipt alias: {path}")
    receipt = read_json(path)
    if receipt["contract"] != expected or set(receipt["artifacts"]) != set(filenames):
        raise ValueError(f"artifact coverage or provenance changed: {directory}")
    if {path.name for path in directory.iterdir()} != {*filenames, "receipt.json"}:
        raise ValueError(f"unexpected files in completed unit: {directory}")
    for name, digest in receipt["artifacts"].items():
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"artifact alias: {path}")
        checked_hash(path, digest)
    return receipt


def write_unit(directory, contract, filenames, **observations):
    write_once_json(directory / "receipt.json", {
        "contract": contract,
        "artifacts": {name: sha256_file(directory / name) for name in filenames},
        **observations,
    })


def load_encoder(sources, key, device):
    endpoint = sources.endpoints[key]
    graph = Graph(sources.parents["parents"], center=sources.parents["center"])
    model = STGCN(CLASS_COUNT, graph.A, in_channels=9 if FAMILIES[endpoint["family"]] else 3)
    weights = input_path(f"{ENDPOINTS}/{key}/best.pt")
    checked_hash(weights, endpoint["artifacts"]["best.pt"])
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if any(value.is_floating_point() and (value.dtype != torch.float32 or not torch.isfinite(value).all())
           for value in state.values()):
        raise ValueError(f"endpoint weights must be finite float32: {key}")
    if not torch.equal(model.A, state["A"]):
        raise ValueError(f"endpoint graph differs from the pinned graph: {key}")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def endpoint_input(windows, family, parents, device):
    if windows.dtype != np.float32 or not np.isfinite(windows).all():
        raise ValueError("endpoint windows must contain finite float32 values")
    batch = torch.from_numpy(np.array(windows, copy=True))
    streams = FAMILIES[family]
    if streams:
        batch = build_streams(batch, streams, "3d", parents)
    return batch.to(device)


def sample_indices(rows):
    selected = (rows[0], rows[len(rows) // 2], rows[-1])
    return np.array(sorted({index for row in selected for index in (
        row["start"], (row["start"] + row["stop"]) // 2, row["stop"] - 1,
    )}))


def assert_logits(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=False)
    np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))
    return float(np.max(np.abs(actual - expected)))


def local_indices(rows, selected):
    ordered = np.concatenate([np.arange(row["start"], row["stop"]) for row in rows])
    return np.searchsorted(ordered, selected)


@torch.inference_mode()
def check_endpoint_samples(model, windows, features, rows, family, parents, device):
    selected = sample_indices(rows)
    inputs = endpoint_input(windows[selected], family, parents, device)
    observed = torch.from_numpy(features[local_indices(rows, selected)]).to(device)
    logits = model.fc(observed[:, :, None, None]).flatten(1).cpu().numpy()
    reference = model(inputs).cpu().numpy()
    return {"global_rows": selected.tolist(), "count": len(selected), "labels_equal": True,
            "max_abs_logit_difference": assert_logits(logits, reference)}


CACHE_FILES = ("features.npy",)
HEAD_FILES = ("raw.pt", "ema.pt", "normalization.npz", "history.json")


def cache_contract(sources, key, partition, plan_hash, lock_hash):
    rows = binding(sources, partition)
    return {
        "schema": "har_fresh_encoder_features_v1", "partition": partition, "encoder": sources.endpoints[key],
        "plan_receipt_sha256": plan_hash, "fit_lock_sha256": lock_hash,
        "rows": rows, "shape": [sum(row["stop"] - row["start"] for row in rows), EMBEDDING_DIM],
        "dtype": "float32",
    }


def read_cache(out, sources, key, partition, plan_hash, lock_hash):
    directory = out / f"cache-{partition}" / key
    contract = cache_contract(sources, key, partition, plan_hash, lock_hash)
    receipt = read_unit(directory, contract, CACHE_FILES)
    values = np.load(directory / "features.npy", allow_pickle=False)
    if values.shape != tuple(contract["shape"]) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"invalid embedding matrix: {directory}")
    sample_rows = sample_indices(contract["rows"]).tolist()
    reconstruction = receipt["endpoint_reconstruction"]
    if (reconstruction["global_rows"] != sample_rows or reconstruction["count"] != len(sample_rows)
            or reconstruction["labels_equal"] is not True
            or not np.isfinite(reconstruction["max_abs_logit_difference"])
            or reconstruction["max_abs_logit_difference"] < 0):
        raise ValueError(f"endpoint sample reconstruction receipt changed: {directory}")
    return values, receipt, sha256_file(directory / "receipt.json")


@torch.inference_mode()
def cache_partition(args, sources, keys, partition, plan_hash, lock_hash):
    windows = None
    device = resolve_device(args.device)
    environment = runtime(device)
    rows = partition_rows(sources, partition)
    for key in keys:
        if partition == "evaluation":
            _, fit_receipt, _ = read_cache(args.out, sources, key, "fit", plan_hash, None)
            if fit_receipt["runtime"] != environment:
                raise ValueError("evaluation extraction must use the frozen fit extraction runtime")
        directory = args.out / f"cache-{partition}" / key
        if directory.exists():
            _, receipt, _ = read_cache(args.out, sources, key, partition, plan_hash, lock_hash)
            if receipt["runtime"] != environment:
                raise ValueError(f"completed cache runtime differs: {directory}")
            print(f"verified {partition} cache {key}", flush=True)
            continue
        started = time.monotonic()
        if windows is None:
            windows = open_windows(sources)
        model = load_encoder(sources, key, device)
        family = sources.endpoints[key]["family"]
        parents = sources.parents["parents"]
        contract = cache_contract(sources, key, partition, plan_hash, lock_hash)
        features = np.empty(contract["shape"], dtype=np.float32)
        cursor = 0
        batch_size = sources.plan["feature_batch_size"]
        for row in rows:
            for start in range(row["start"], row["stop"], batch_size):
                stop = min(start + batch_size, row["stop"])
                inputs = endpoint_input(windows[start:stop], family, parents, device)
                features[cursor:cursor + stop - start] = model.extract_features(inputs).cpu().numpy()
                cursor += stop - start
            print(f"cached {partition} {key} {row['recording']} ({cursor}/{len(features)} rows)", flush=True)
        if cursor != len(features) or not np.isfinite(features).all():
            raise ValueError(f"invalid feature extraction coverage: {key}")
        reconstruction = check_endpoint_samples(model, windows, features, rows, family, parents, device)
        with publish(directory) as staging:
            np.save(staging / "features.npy", features, allow_pickle=False)
            write_unit(staging, contract, CACHE_FILES, runtime=environment,
                       endpoint_reconstruction=reconstruction, elapsed_seconds=time.monotonic() - started)


def head_identity(key, seed):
    return f"{key}_h{seed}"


def head_contract(key, seed, plan_hash, cache_hash):
    return {
        "schema": "har_fresh_encoder_head_v1", "encoder_key": key, "head_seed": seed,
        "plan_receipt_sha256": plan_hash, "fit_cache_receipt_sha256": cache_hash,
        "gradient_recordings": list(GRADIENT_RECORDINGS),
        "checkpoint_recordings": list(CHECKPOINT_RECORDINGS),
        "calibration_used_for_fit": False,
    }


def normalize_fit(features, gradient):
    fit_features = select_rows(features, gradient)
    return (
        fit_features.mean(0, dtype=np.float64).astype(np.float32),
        np.maximum(fit_features.std(0, dtype=np.float64), 1e-4).astype(np.float32),
    )


@torch.inference_mode()
def checkpoint_loss(model, tensors, batch_size, boundary_weight):
    model.eval()
    total_loss, total_rows = 0.0, 0
    for start in range(0, len(tensors[0]), batch_size):
        batch = tuple(value[start:start + batch_size] for value in tensors)
        rows = int(batch[-1].sum())
        total_loss += loss_batch(model, batch, boundary_weight).item() * rows
        total_rows += rows
    return total_loss / total_rows


def fit_head(recipe, seed, features, recordings, device, decay):
    torch.manual_seed(seed)
    gradient = [row for row in recordings if row["recording"] in GRADIENT_RECORDINGS]
    checkpoint = [row for row in recordings if row["recording"] in CHECKPOINT_RECORDINGS]
    if (
        tuple(row["recording"] for row in gradient) != GRADIENT_RECORDINGS
        or tuple(row["recording"] for row in checkpoint) != CHECKPOINT_RECORDINGS
        or len(recordings) != len(gradient) + len(checkpoint)
        or len(features) != sum(len(row["labels"]) for row in recordings)
    ):
        raise ValueError("unexpected head fit recording scope")
    labels = np.concatenate([row["labels"] for row in recordings])
    boundaries = np.concatenate([row["boundaries"] for row in recordings])
    mean, scale = normalize_fit(features, gradient)
    normalized = (features - mean) / scale
    model = make_model({"history": "long"}, recipe, EMBEDDING_DIM, CLASS_COUNT).to(device)
    ema = ModelEMA(model, decay)
    ema_model = copy.deepcopy(model)
    train, weights = chunk_tensors(normalized, labels, boundaries, gradient, model.memory_updates)
    validate, _ = chunk_tensors(normalized, labels, boundaries, checkpoint, model.memory_updates)
    validate = tuple(value.to(device) for value in validate)
    gradient_boundaries = select_rows(boundaries, gradient)
    positives = int(gradient_boundaries.sum())
    if not 0 < positives < len(gradient_boundaries):
        raise ValueError("head fit requires positive and negative gradient boundary targets")
    boundary_weight = torch.tensor((len(gradient_boundaries) - positives) / positives, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best_loss = dict.fromkeys(VARIANTS, float("inf"))
    best_epoch, best_state, history = {}, {}, []
    batch_size = recipe["batch_size"]
    for epoch in range(recipe["epochs"]):
        model.train()
        draw = torch.multinomial(weights, len(weights), replacement=True, generator=generator)
        train_loss = 0.0
        for ids in draw.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch = tuple(value[ids].to(device) for value in train)
            loss = loss_batch(model, batch, boundary_weight)
            loss.backward()
            optimizer.step()
            ema.update(model)
            train_loss += loss.item() * len(ids)
        ema_model.load_state_dict(ema.shadow)
        losses = {"train_loss": train_loss / len(weights)}
        for variant, candidate in (("raw", model), ("ema", ema_model)):
            val_loss = checkpoint_loss(candidate, validate, batch_size, boundary_weight)
            losses[f"{variant}_checkpoint_loss"] = val_loss
            if val_loss < best_loss[variant]:
                best_loss[variant], best_epoch[variant] = val_loss, epoch
                best_state[variant] = {
                    name: value.detach().cpu().clone() for name, value in candidate.state_dict().items()
                }
        if not all(np.isfinite(value) for value in losses.values()):
            raise ValueError(f"nonfinite head loss at epoch {epoch}")
        history.append({"epoch": epoch, **losses})
    return best_state, history, {
        "best_epoch": best_epoch,
        "gradient_class_counts": np.bincount(select_rows(labels, gradient), minlength=CLASS_COUNT).tolist(),
        "gradient_boundary_positives": positives,
        "boundary_pos_weight": boundary_weight.item(),
        "optimizer_steps": recipe["epochs"] * len(draw.split(batch_size)),
        "parameters": sum(value.numel() for value in model.parameters()),
    }, mean, scale


def load_normalization(path):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"mean", "scale"}:
            raise ValueError(f"normalization coverage changed: {path}")
        mean, scale = saved["mean"], saved["scale"]
    if (any(value.shape != (EMBEDDING_DIM,) or value.dtype != np.float32 or not np.isfinite(value).all()
            for value in (mean, scale)) or np.any(scale < np.float32(1e-4))):
        raise ValueError(f"invalid normalization: {path}")
    return mean, scale


def load_head(path, recipe, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f"head weights must be finite float32: {path}")
    head = make_model({"history": "long"}, recipe, EMBEDDING_DIM, CLASS_COUNT)
    head.load_state_dict(state, strict=True)
    return head.to(device).eval()


def read_head(out, key, seed, plan_hash, cache_hash, recipe):
    directory = out / "heads" / head_identity(key, seed)
    receipt = read_unit(directory, head_contract(key, seed, plan_hash, cache_hash), HEAD_FILES)
    history = read_json(directory / "history.json")
    if (
        [row["epoch"] for row in history] != list(range(recipe["epochs"]))
        or any(set(row) != {"epoch", "train_loss", "raw_checkpoint_loss", "ema_checkpoint_loss"}
               or not all(np.isfinite(value) for value in row.values()) for row in history)
    ):
        raise ValueError(f"incomplete or invalid head history: {directory}")
    expected = {
        variant: min(history, key=lambda row: row[f"{variant}_checkpoint_loss"])["epoch"]
        for variant in VARIANTS
    }
    if receipt["best_epoch"] != expected:
        raise ValueError(f"head checkpoint selection changed: {directory}")
    load_normalization(directory / "normalization.npz")
    return directory, receipt


def train_heads(args, sources, keys, plan_hash):
    device = resolve_device(args.device)
    environment = runtime(device)
    recordings = load_recordings(sources, "fit")
    recipe = sources.plan["fit_recipe"]
    for key in keys:
        features, _, cache_hash = read_cache(args.out, sources, key, "fit", plan_hash, None)
        gradient = [row for row in recordings if row["recording"] in GRADIENT_RECORDINGS]
        expected_normalization = normalize_fit(features, gradient)
        for seed in HEAD_SEEDS:
            directory = args.out / "heads" / head_identity(key, seed)
            if directory.exists():
                _, receipt = read_head(args.out, key, seed, plan_hash, cache_hash, recipe)
                if receipt["runtime"] != environment:
                    raise ValueError(f"completed head runtime differs: {directory}")
                for observed, expected in zip(load_normalization(directory / "normalization.npz"), expected_normalization, strict=True):
                    np.testing.assert_array_equal(observed, expected)
                print(f"verified {directory.name}", flush=True)
                continue
            print(f"fitting {directory.name}", flush=True)
            started = time.monotonic()
            states, history, fit_info, mean, scale = fit_head(
                recipe, seed, features, recordings, device, sources.plan["ema_decay"],
            )
            with publish(directory) as staging:
                for variant in VARIANTS:
                    torch.save(states[variant], staging / f"{variant}.pt")
                np.savez(staging / "normalization.npz", mean=mean, scale=scale)
                write_once_json(staging / "history.json", history)
                write_unit(staging, head_contract(key, seed, plan_hash, cache_hash), HEAD_FILES,
                           runtime=environment, elapsed_seconds=time.monotonic() - started, **fit_info)
            print(f"finished {directory.name} in {time.monotonic() - started:.1f}s", flush=True)


def require_coverage(directory, keys):
    expected = set(keys)
    observed = {item.name for item in directory.iterdir() if not item.name.startswith(".")} if directory.exists() else set()
    if observed != expected:
        raise ValueError(
            f"incomplete matrix in {directory}; missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}"
        )


def fit_matrix(out, sources, plan_hash, inspect_normalization=False):
    require_coverage(out / "cache-fit", ENCODER_KEYS)
    require_coverage(out / "heads", [head_identity(key, seed) for key in ENCODER_KEYS for seed in HEAD_SEEDS])
    cache_hashes, head_hashes = {}, {}
    cache_runtime, head_runtime = None, None
    recipe = sources.plan["fit_recipe"]
    gradient = [
        row for row in partition_rows(sources, "fit") if row["recording"] in GRADIENT_RECORDINGS
    ]
    for key in ENCODER_KEYS:
        features, receipt, cache_hash = read_cache(out, sources, key, "fit", plan_hash, None)
        if cache_runtime is None:
            cache_runtime = receipt["runtime"]
        if cache_runtime != receipt["runtime"]:
            raise ValueError("all fit caches must use the same recorded runtime")
        cache_hashes[key] = cache_hash
        expected = normalize_fit(features, gradient) if inspect_normalization else None
        for seed in HEAD_SEEDS:
            directory, receipt = read_head(out, key, seed, plan_hash, cache_hash, recipe)
            if head_runtime is None:
                head_runtime = receipt["runtime"]
            if head_runtime != receipt["runtime"]:
                raise ValueError("all paired heads must use the same recorded runtime")
            if expected is not None:
                for actual, reference in zip(load_normalization(directory / "normalization.npz"), expected, strict=True):
                    np.testing.assert_array_equal(actual, reference)
                for variant in VARIANTS:
                    load_head(directory / f"{variant}.pt", recipe, "cpu")
            head_hashes[directory.name] = sha256_file(directory / "receipt.json")
    return {
        "schema": "har_fresh_encoder_fit_lock_v1", "plan_receipt_sha256": plan_hash,
        "fit_cache_receipts": cache_hashes, "head_receipts": head_hashes,
        "fit_cache_runtime": cache_runtime, "head_runtime": head_runtime,
        "calibration_used_for_fit": False,
    }


def get_fit_lock(out, sources, plan_hash):
    path = out / "fit-lock.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("calibration requires the complete frozen fit lock")
    if read_json(path) != fit_matrix(out, sources, plan_hash):
        raise ValueError("frozen fit lock no longer matches the complete fit matrix")
    return sha256_file(path)


def evaluation_caches(out, sources, plan_hash, lock_hash):
    require_coverage(out / "cache-evaluation", ENCODER_KEYS)
    caches = {
        key: read_cache(out, sources, key, "evaluation", plan_hash, lock_hash)
        for key in ENCODER_KEYS
    }
    expected_runtime = read_json(out / "fit-lock.json")["fit_cache_runtime"]
    if any(receipt["runtime"] != expected_runtime for _, receipt, _ in caches.values()):
        raise ValueError("evaluation cache runtime differs from the frozen fit extraction runtime")
    return caches


def split_predictions(array, recordings):
    return [array[row["start"]:row["stop"]] for row in recordings]


def row_coordinates(recordings):
    return {
        "labels": np.concatenate([row["labels"] for row in recordings]),
        "recording": np.repeat([row["recording"] for row in recordings], [len(row["ends"]) for row in recordings]),
        "ends": np.concatenate([row["ends"] for row in recordings]),
    }


@torch.inference_mode()
def head_outputs(model, normalized, recordings, device, *, streaming=False):
    class_parts, boundary_parts = [], []
    for values in split_predictions(normalized, recordings):
        inputs = torch.from_numpy(values).to(device).unsqueeze(0)
        if not streaming:
            logits, boundary = model(inputs)
        else:
            state = None
            updates, boundaries = [], []
            for update in inputs.split(1, dim=1):
                logits, boundary, state = model.forward_stream(update, state)
                updates.append(logits)
                boundaries.append(boundary)
            logits, boundary = torch.cat(updates, dim=1), torch.cat(boundaries, dim=1)
        class_parts.append(logits[0].cpu().numpy())
        boundary_parts.append(boundary[0].cpu().numpy())
    return np.concatenate(class_parts), np.concatenate(boundary_parts)


def score_labels(recordings, labels, targets):
    result = score(recordings, split_predictions(labels, recordings), targets)
    result["recording_metrics"] = {
        row["recording"]: summarize_rows([row], targets) for row in result["per_recording"]
    }
    return result


def comparison(candidate, reference, targets):
    def deltas(left, right):
        return {
            metric: left[metric] - right[metric] if left[metric] is not None and right[metric] is not None else None
            for metric in METRICS
        }

    return {
        "global": deltas(candidate["metrics"], reference["metrics"]),
        "by_subject": {name: deltas(rows, reference["by_subject"][name])
                       for name, rows in candidate["by_subject"].items()},
        "by_recording": {name: deltas(rows, reference["recording_metrics"][name])
                         for name, rows in candidate["recording_metrics"].items()},
        "leave_one_recording_out_target_macro_f1": cluster_delta(candidate, reference, targets),
    }


def comparisons(results, targets):
    def matched(left, right, left_variant, right_variant):
        rows = []
        for encoder_seed, head_seed in product(ENCODER_SEEDS, HEAD_SEEDS):
            keys = [f"{family}_s{encoder_seed}_h{head_seed}_{variant}" for family, variant in (
                (left, left_variant), (right, right_variant),
            )]
            rows.append({"encoder_seed": encoder_seed, "head_seed": head_seed,
                         **comparison(results[keys[0]], results[keys[1]], targets)})
        return {
            "paired_differences": rows,
            "mean_paired_target_macro_f1": fmean(row["global"]["target_macro_f1"] for row in rows),
            "encoder_seed_means": {
                str(seed): fmean(row["global"]["target_macro_f1"] for row in rows if row["encoder_seed"] == seed)
                for seed in ENCODER_SEEDS
            },
            "mean_leave_one_recording_out_target_macro_f1": {
                name: fmean(row["leave_one_recording_out_target_macro_f1"][name] for row in rows)
                for name in rows[0]["leave_one_recording_out_target_macro_f1"]
            },
        }

    return {
        "primary_motion_minus_joint_raw": matched("joint_bone_velocity", "joint", "raw", "raw"),
        "ema_minus_raw": {family: matched(family, family, "ema", "raw") for family in FAMILIES},
        "motion_minus_joint_ema": matched("joint_bone_velocity", "joint", "ema", "ema"),
        "nine_member_ensemble_motion_minus_joint": {
            variant: comparison(results[f"joint_bone_velocity_{variant}_ensemble"],
                                results[f"joint_{variant}_ensemble"], targets)
            for variant in VARIANTS
        },
    }


def ensemble_keys():
    return {
        f"{family}_{variant}_ensemble": [
            f"{family}_s{encoder_seed}_h{head_seed}_{variant}" for encoder_seed, head_seed in product(ENCODER_SEEDS, HEAD_SEEDS)
        ] for family, variant in product(FAMILIES, VARIANTS)
    }


def mean_probability(outputs, members):
    return np.mean([softmax(outputs[f"{key}_logits"].astype(np.float64), axis=1) for key in members], axis=0)


def replay_contract(plan_hash, lock_hash, caches, environment):
    return {
        "schema": "har_fresh_encoder_replay_v1", "plan_receipt_sha256": plan_hash,
        "fit_lock_sha256": lock_hash, "evaluation_caches": {key: item[2] for key, item in caches.items()},
        "runtime": environment,
    }


def check_observability(results):
    for name, row in results.items():
        metrics = row["metrics"]
        if (metrics["target_segments"], metrics["grid_unobservable_onsets"]) != (119, 25):
            raise ValueError(f"target onset observability changed for {name}")
        expected_supports = {2: 105, 3: 109, 8: 65, 9: 18}
        if any(metrics["per_target_class"][str(key)]["support"] != expected
               for key, expected in expected_supports.items()):
            raise ValueError(f"calibration action supports changed for {name}")


def replay(args, sources, plan_hash, lock_hash):
    caches = evaluation_caches(args.out, sources, plan_hash, lock_hash)
    recordings = load_recordings(sources, "evaluation")
    device = resolve_device(args.device)
    contract = replay_contract(plan_hash, lock_hash, caches, runtime(device))
    directory = args.out / "replay"
    if directory.exists():
        read_unit(directory, contract, ("predictions.npz", "report.json"))
        print(f"verified existing replay receipt {directory}", flush=True)
        return
    targets = sources.plan["target_classes"]
    outputs = row_coordinates(recordings)
    results = {}
    for key, (features, _, _) in caches.items():
        for seed in HEAD_SEEDS:
            identity = head_identity(key, seed)
            folder = args.out / "heads" / identity
            mean, scale = load_normalization(folder / "normalization.npz")
            normalized = (features - mean) / scale
            for variant in VARIANTS:
                name = f"{identity}_{variant}"
                model = load_head(folder / f"{variant}.pt", sources.plan["fit_recipe"], device)
                logits, boundary = head_outputs(model, normalized, recordings, device)
                if not np.isfinite(logits).all() or not np.isfinite(boundary).all():
                    raise ValueError(f"nonfinite head outputs: {name}")
                outputs[f"{name}_logits"] = logits
                outputs[f"{name}_boundary_logits"] = boundary
                outputs[f"{name}_labels"] = logits.argmax(axis=1)
                results[name] = score_labels(recordings, outputs[f"{name}_labels"], targets)
        print(f"replayed heads on {key}", flush=True)
    members = ensemble_keys()
    for name, keys in members.items():
        probabilities = mean_probability(outputs, keys)
        outputs[f"{name}_probabilities"] = probabilities
        outputs[f"{name}_labels"] = probabilities.argmax(axis=1)
        results[name] = score_labels(recordings, outputs[f"{name}_labels"], targets)
    check_observability(results)
    with publish(directory) as staging:
        predictions = staging / "predictions.npz"
        np.savez_compressed(predictions, **outputs)
        write_once_json(staging / "report.json", {
            "scope": sources.plan["scope"], "promotion": "none",
            "protected_final_opened": False, "target_classes": targets,
            "predictions_sha256": sha256_file(predictions), "results": results,
            "ensemble_members": members, "comparisons": comparisons(results, targets),
            "target_onset_observability": {"segments": 119, "unobservable": 25, "observable": 94},
        })
        write_unit(staging, contract, ("predictions.npz", "report.json"))


@torch.inference_mode()
def verify_endpoint_archive(out, sources, caches, plan_hash, recordings):
    report_path = f"{ARCHIVE}/report.json"
    report = load_bound_json(report_path, sources.hashes[report_path])
    expected = {
        "schema": "har_causal_endpoint_results_v1",
        "plan_sha256": sources.hashes[ENDPOINT_PLAN],
        "temporal_plan_sha256": sources.hashes[TEMPORAL_PLAN],
        "manifest_sha256": sources.hashes[MANIFEST],
        "payload_receipt_sha256": sources.hashes[f"{PAYLOAD}/payload_receipt.json"],
        "launch_sha256": sources.hashes[f"{ENDPOINTS}/launch.json"],
        "protected_final_opened": False,
    }
    if any(report[name] != value for name, value in expected.items()):
        raise ValueError("historical endpoint replay provenance changed")
    by_key = {f"{row['name']}_s{row['seed']}": row for row in report["runs"]}
    archive_path = input_path(f"{ARCHIVE}/predictions.npz")
    checked_hash(archive_path, report["predictions_sha256"])
    windows = open_windows(sources)
    fit_rows = partition_rows(sources, "fit")
    evaluation_rows = partition_rows(sources, "evaluation")
    parents = sources.parents["parents"]
    coordinates = row_coordinates(recordings)
    diagnostics = {}
    with np.load(archive_path, allow_pickle=False) as archive:
        for field in ("recording", "labels"):
            np.testing.assert_array_equal(archive[field], coordinates[field])
        for key, (evaluation, cache_receipt, _) in caches.items():
            endpoint = sources.endpoints[key]
            family = endpoint["family"]
            history_row = by_key[key]
            if (
                history_row["model_sha256"] != endpoint["artifacts"]["best.pt"]
                or history_row["fit_receipt_sha256"] != sources.hashes[f"{ENDPOINTS}/{key}/benchmark_complete.json"]
                or history_row["best_epoch"] != endpoint["best_epoch"]
            ):
                raise ValueError(f"historical endpoint model identity changed: {key}")
            device = resolve_device(cache_receipt["runtime"]["device"])
            model = load_encoder(sources, key, device)
            fit, _, _ = read_cache(out, sources, key, "fit", plan_hash, None)
            fit_sample = check_endpoint_samples(model, windows, fit, fit_rows, family, parents, device)
            evaluation_sample = check_endpoint_samples(model, windows, evaluation, evaluation_rows, family, parents, device)
            observed = []
            for row in recordings:
                for start in range(row["start"], row["stop"], sources.plan["feature_batch_size"]):
                    stop = min(start + sources.plan["feature_batch_size"], row["stop"])
                    inputs = torch.from_numpy(evaluation[start:stop]).to(device)
                    observed.append(model.fc(inputs[:, :, None, None]).flatten(1).cpu().numpy())
            observed = np.concatenate(observed)
            prefix = f"{family}_{endpoint['seed']}"
            archived = archive[f"{prefix}_logits"]
            if archived.shape != (CALIBRATION_ROWS, CLASS_COUNT) or archived.dtype != np.float32 or not np.isfinite(archived).all():
                raise ValueError(f"historical endpoint logit dimensions changed: {key}")
            np.testing.assert_array_equal(archived.argmax(axis=1), archive[f"{prefix}_labels"])
            np.testing.assert_array_equal(observed.argmax(axis=1), archive[f"{prefix}_labels"])
            same_backend = str(device) == report["evaluation_device"]
            difference = assert_logits(observed, archived) if same_backend else float(np.max(np.abs(observed - archived)))
            diagnostics[key] = {
                "fit_sample": fit_sample, "evaluation_sample": evaluation_sample,
                "archive_rows": len(archived), "archive_labels_equal": True,
                "archive_same_backend_tolerance_checked": same_backend,
                "archive_max_abs_logit_difference": difference,
            }
    return diagnostics


def verify_pairwise(report, outputs, recordings, targets):
    from sklearn.metrics import f1_score

    labels = outputs["labels"]
    row_names = outputs["recording"]

    def verify_group(group, left, right, left_variant, right_variant):
        values, exclusions = [], {row["recording"]: [] for row in recordings}
        pairs = list(product(ENCODER_SEEDS, HEAD_SEEDS))
        for (encoder, head), evidence in zip(pairs, group["paired_differences"], strict=True):
            if (evidence["encoder_seed"], evidence["head_seed"]) != (encoder, head):
                raise ValueError("paired comparison order changed")
            candidate = outputs[f"{left}_s{encoder}_h{head}_{left_variant}_labels"]
            reference = outputs[f"{right}_s{encoder}_h{head}_{right_variant}_labels"]

            def delta(mask):
                return f1_score(labels[mask], candidate[mask], labels=targets, average="macro", zero_division=0) - f1_score(
                    labels[mask], reference[mask], labels=targets, average="macro", zero_division=0,
                )

            values.append(delta(slice(None)))
            np.testing.assert_allclose(values[-1], evidence["global"]["target_macro_f1"], rtol=0, atol=1e-12)
            for recording in exclusions:
                exclusions[recording].append(delta(row_names != recording))
                np.testing.assert_allclose(
                    exclusions[recording][-1], evidence["leave_one_recording_out_target_macro_f1"][recording],
                    rtol=0, atol=1e-12,
                )
        np.testing.assert_allclose(fmean(values), group["mean_paired_target_macro_f1"], rtol=0, atol=1e-12)
        for seed in ENCODER_SEEDS:
            selected = [value for (encoder, _), value in zip(pairs, values, strict=True) if encoder == seed]
            np.testing.assert_allclose(fmean(selected), group["encoder_seed_means"][str(seed)], rtol=0, atol=1e-12)
        for recording, values_by_pair in exclusions.items():
            np.testing.assert_allclose(
                fmean(values_by_pair), group["mean_leave_one_recording_out_target_macro_f1"][recording],
                rtol=0, atol=1e-12,
            )

    results = report["comparisons"]
    verify_group(results["primary_motion_minus_joint_raw"], "joint_bone_velocity", "joint", "raw", "raw")
    verify_group(results["motion_minus_joint_ema"], "joint_bone_velocity", "joint", "ema", "ema")
    for family in FAMILIES:
        verify_group(results["ema_minus_raw"][family], family, family, "ema", "raw")


def verify(args, sources, plan_hash, lock_hash):
    caches = evaluation_caches(args.out, sources, plan_hash, lock_hash)
    recordings = load_recordings(sources, "evaluation")
    device = resolve_device(args.device)
    environment = runtime(device)
    directory = args.out / "replay"
    replay_receipt = read_unit(directory, replay_contract(plan_hash, lock_hash, caches, environment),
                               ("predictions.npz", "report.json"))
    report = read_json(directory / "report.json")
    targets = sources.plan["target_classes"]
    members = ensemble_keys()
    results = report["results"]
    if (
        report["predictions_sha256"] != replay_receipt["artifacts"]["predictions.npz"]
        or report["ensemble_members"] != members
        or set(results) != {*members, *(key for keys in members.values() for key in keys)}
        or report["target_classes"] != targets
        or report["promotion"] != "none"
        or report["scope"] != sources.plan["scope"]
        or report["target_onset_observability"] != {"segments": 119, "unobservable": 25, "observable": 94}
    ):
        raise ValueError("evaluation report coverage or scope changed")
    check_observability(results)
    verify_bundle(directory, [(f"{key}_labels", value) for key, value in results.items()], recordings, targets)
    replay_hash = sha256_file(directory / "receipt.json")
    verification_path = args.out / "verification.json"

    started = time.monotonic()
    coordinates = row_coordinates(recordings)
    expected_files = {
        *coordinates, *(f"{key}_labels" for key in results),
        *(f"{key}_probabilities" for key in members),
        *(f"{key}_{field}" for keys in members.values() for key in keys for field in ("logits", "boundary_logits")),
    }
    cached_outputs, diagnostics = {}, {}
    with np.load(directory / "predictions.npz", allow_pickle=False) as outputs:
        if set(outputs.files) != expected_files or len(outputs.files) != len(expected_files):
            raise ValueError("persisted prediction matrix coverage changed")
        for name, expected in coordinates.items():
            actual = outputs[name]
            if actual.dtype != expected.dtype:
                raise ValueError(f"prediction coordinate dtype changed: {name}")
            np.testing.assert_array_equal(actual, expected)
        for key, result in results.items():
            labels = outputs[f"{key}_labels"]
            if labels.shape != (CALIBRATION_ROWS,) or labels.dtype != np.int64 or np.any((labels < 0) | (labels >= CLASS_COUNT)):
                raise ValueError(f"invalid persisted prediction labels: {key}")
            if set(result["recording_metrics"]) != {row["recording"] for row in recordings}:
                raise ValueError(f"invalid per-recording metric coverage: {key}")
            for row, evidence in zip(recordings, result["per_recording"], strict=True):
                if row["recording"] != evidence["recording"]:
                    raise ValueError(f"recording order changed: {key}")
                verify_pooled(result["recording_metrics"][row["recording"]], [evidence], row["labels"],
                              labels[row["start"]:row["stop"]], targets)
        verify_pairwise(report, outputs, recordings, targets)
        if report["comparisons"] != comparisons(results, targets):
            raise ValueError("saved comparison statistics changed")
        for key, (features, _, _) in caches.items():
            for seed in HEAD_SEEDS:
                identity = head_identity(key, seed)
                folder = args.out / "heads" / identity
                mean, scale = load_normalization(folder / "normalization.npz")
                normalized = (features - mean) / scale
                for variant in VARIANTS:
                    name = f"{identity}_{variant}"
                    model = load_head(folder / f"{variant}.pt", sources.plan["fit_recipe"], device)
                    logits, boundary = head_outputs(model, normalized, recordings, device, streaming=True)
                    expected = outputs[f"{name}_logits"]
                    expected_boundary = outputs[f"{name}_boundary_logits"]
                    if (
                        expected.shape != (CALIBRATION_ROWS, CLASS_COUNT) or expected.dtype != np.float32
                        or expected_boundary.shape != (CALIBRATION_ROWS,) or expected_boundary.dtype != np.float32
                        or not np.isfinite(expected).all() or not np.isfinite(expected_boundary).all()
                    ):
                        raise ValueError(f"invalid persisted head output: {name}")
                    np.testing.assert_array_equal(expected.argmax(axis=1), outputs[f"{name}_labels"])
                    np.testing.assert_allclose(boundary, expected_boundary, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=False)
                    diagnostics[name] = {
                        "rows": len(logits), "labels_equal": True,
                        "max_abs_class_logit_difference": assert_logits(logits, expected),
                        "max_abs_boundary_logit_difference": float(np.max(np.abs(boundary - expected_boundary))),
                    }
                    cached_outputs[f"{name}_logits"] = logits
            print(f"verified update-by-update heads on {key}", flush=True)
        ensemble_diagnostics = {}
        for name, keys in members.items():
            expected = mean_probability(outputs, keys)
            observed = outputs[f"{name}_probabilities"]
            if observed.shape != (CALIBRATION_ROWS, CLASS_COUNT) or observed.dtype != np.float64:
                raise ValueError(f"invalid persisted ensemble probabilities: {name}")
            np.testing.assert_array_equal(observed, expected)
            np.testing.assert_array_equal(expected.argmax(axis=1), outputs[f"{name}_labels"])
            deployed = mean_probability(cached_outputs, keys)
            ensemble_diagnostics[name] = {
                "rows": len(deployed), "labels_equal": True,
                "max_abs_probability_difference": assert_logits(deployed, expected),
            }
    endpoint_diagnostics = verify_endpoint_archive(args.out, sources, caches, plan_hash, recordings)
    receipt = {
        "schema": "har_fresh_encoder_verification_v1", "plan_receipt_sha256": plan_hash,
        "fit_lock_sha256": lock_hash, "replay_receipt_sha256": replay_hash,
        "runtime": environment, "verified_heads": diagnostics, "verified_ensembles": ensemble_diagnostics,
        "verified_endpoints": endpoint_diagnostics, "verified_independent_metrics": True,
        "protected_final_opened": False, "promotion": "none",
    }
    ensure_json(verification_path, receipt)
    print(f"verified all saved predictions and metrics in {time.monotonic() - started:.1f}s", flush=True)


def verify_stream_hashes(sources, partition):
    for row in binding(sources, partition):
        checked_hash(input_path(f"{STREAM_DIRECTORY}/{row['recording']}.npz"), row["stream_sha256"])


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "cache-fit", "train", "lock", "cache-evaluation", "replay", "verify"))
    parser.add_argument("--out", default="outputs/fresh_encoder_temporal_20261128")
    parser.add_argument("--family", choices=tuple(FAMILIES))
    parser.add_argument("--encoder-seed", type=int, choices=ENCODER_SEEDS)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if (args.family or args.encoder_seed is not None) and args.stage not in ("cache-fit", "train", "cache-evaluation"):
        parser.error("filters apply to cache-fit, train, and cache-evaluation")
    out = confined_path(ROOT, args.out, must_exist=False)
    if ROOT / "outputs" not in out.parents or out != ROOT / args.out:
        parser.error("--out must be a direct repository-relative path under outputs/")
    args.out = out
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sources = inspect_sources()
    keys = [
        key for key, row in sources.endpoints.items()
        if args.family in (None, row["family"]) and args.encoder_seed in (None, row["seed"])
    ]
    plan_receipt = {
        "schema": "har_fresh_encoder_plan_lock_v1",
        "plan": sources.plan,
        "source_sha256": sources.hashes,
        "endpoint_artifacts": sources.endpoints,
        "fit_rows": binding(sources, "fit"),
        "evaluation_rows": binding(sources, "evaluation"),
        "head_matrix": [head_identity(key, seed) for key in ENCODER_KEYS for seed in HEAD_SEEDS],
        "chunk_body_updates": CHUNK_BODY_UPDATES,
        "memory_updates": MEMORY_UPDATES,
        "rtol": TOLERANCE,
        "atol": TOLERANCE,
        "protected_final_opened": False,
    }
    path = args.out / "plan-lock.json"
    if args.stage == "preflight":
        windows = open_windows(sources)
        verify_stream_hashes(sources, "fit")
        if path.exists() and read_json(path) != plan_receipt:
            raise ValueError("existing plan lock differs")
        for key in keys:
            load_encoder(sources, key, "cpu")
        print(json.dumps({
            "status": "passed", "window_shape": windows.shape, "window_dtype": str(windows.dtype),
            "encoder_keys": ENCODER_KEYS, "head_count": len(plan_receipt["head_matrix"]),
            "fit_recordings": len(FIT_RECORDINGS), "fit_rows": FIT_ROWS,
            "calibration_recordings_declared": len(CALIBRATION_RECORDINGS), "calibration_opened": False,
            "runtime": runtime(resolve_device(args.device)),
        }, indent=2))
        return
    if args.stage == "cache-fit":
        ensure_json(path, plan_receipt)
    elif not path.is_file() or path.is_symlink() or read_json(path) != plan_receipt:
        raise ValueError("missing or changed plan lock; complete cache-fit with pinned sources first")
    plan_hash = sha256_file(path)

    if args.stage == "cache-fit":
        verify_stream_hashes(sources, "fit")
        cache_partition(args, sources, keys, "fit", plan_hash, None)
    elif args.stage == "train":
        if (args.out / "fit-lock.json").exists():
            get_fit_lock(args.out, sources, plan_hash)
        train_heads(args, sources, keys, plan_hash)
    elif args.stage == "lock":
        ensure_json(args.out / "fit-lock.json", fit_matrix(args.out, sources, plan_hash, inspect_normalization=True))
        print("locked all six fit caches and 18 paired raw/EMA fits", flush=True)
    else:
        lock_hash = get_fit_lock(args.out, sources, plan_hash)
        if args.stage == "cache-evaluation":
            verify_stream_hashes(sources, "evaluation")
            cache_partition(args, sources, keys, "evaluation", plan_hash, lock_hash)
        elif args.stage == "replay":
            replay(args, sources, plan_hash, lock_hash)
        elif args.stage == "verify":
            verify(args, sources, plan_hash, lock_hash)


if __name__ == "__main__":
    main()
