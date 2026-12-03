#!/usr/bin/env python3
"""Evaluate matched endpoint refits against the same development streams."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import checked_hash, score, source_recordings
from har.evidence import sha256_file, write_once_json
from har.graph import Graph
from har.model import STGCN
from har.streams import build_streams
from har.train import resolve_device

STREAMS = {"joint_bone_velocity": "joint,bone,vel"}


def predict(model, windows, rows, device, mode, parents):
    fitted = []
    with torch.inference_mode():
        for row in rows:
            parts = []
            for start in range(row["start"], row["stop"], 32):
                stop = min(start + 32, row["stop"])
                batch = torch.from_numpy(np.array(windows[start:stop]))
                if mode in STREAMS:
                    batch = build_streams(batch, STREAMS[mode], "3d", parents)
                parts.append(model(batch.to(device)).cpu().numpy())
            fitted.append(np.concatenate(parts))
    return fitted


def run(args):
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    plan_hash = sha256_file(args.plan)
    plan = json.loads(args.plan.read_text())
    temporal_plan = json.loads(args.temporal_plan.read_text())
    temporal_plan_hash = sha256_file(args.temporal_plan)
    launch_path = args.runs / "launch.json"
    launch = json.loads(launch_path.read_text())
    if (
        launch["plan_sha256"] != plan_hash
        or launch["dataset_contract_sha256"] != plan["prepared_contract_sha256"]
        or launch["protected_final_opened"] is not False
    ):
        raise ValueError("endpoint launch scope changed")
    payload = args.payload
    receipt_path = payload / "payload_receipt.json"
    checked_hash(receipt_path, temporal_plan["payload_receipt_sha256"])
    receipt = json.loads(receipt_path.read_text())
    manifest_path = payload / "reference/manifest.json"
    manifest_hash = checked_hash(manifest_path, receipt["files"]["reference/manifest.json"])
    manifest = json.loads(manifest_path.read_text())
    validate_recordings(manifest)
    checked_hash(args.windows, receipt["files"]["windows.npy"])
    checked_hash(payload / "parents.json", receipt["files"]["parents.json"])
    parents = json.loads((payload / "parents.json").read_text())
    graph = Graph(parents["parents"], center=parents["center"])
    recordings = source_recordings(manifest, args.streams)
    calibration = [row for row in recordings if row["role"] == "evaluation"]
    windows = np.load(args.windows, allow_pickle=False, mmap_mode="r")
    if windows.shape != (manifest["rows"], 3, 45, 21) or windows.dtype != np.float32:
        raise ValueError("endpoint window dimensions changed")

    outputs, summaries = {}, []
    for seed in plan["seeds"]:
        for name in (*plan["conditions"], "frozen_endpoint"):
            if name == "frozen_endpoint":
                relative = f"checkpoints/s{seed}/endpoint/best.pt"
                model_path = payload / relative
                model_hash = checked_hash(model_path, receipt["files"][relative])
                result = {"best_epoch": None, "total_epoch_seconds": None}
                result_hash = None
            else:
                directory = args.runs / f"{name}_s{seed}"
                result_path = directory / "benchmark_complete.json"
                result = json.loads(result_path.read_text())
                if (
                    result["plan_sha256"] != plan_hash or result["condition"] != name
                    or result["seed"] != seed or result["epochs_completed"] != plan["epochs"]
                    or result["protected_final_opened"] is not False
                ):
                    raise ValueError(f"endpoint result scope changed: {directory}")
                for filename in ("best.pt", "config.json", "history.json"):
                    checked_hash(directory / filename, result["artifact_sha256"][filename])
                config = json.loads((directory / "config.json").read_text())
                if (
                    config["seed"] != seed or config["epochs"] != plan["epochs"]
                    or config["batch_size"] != plan["batch_size"] or config["lr"] != plan["learning_rate"]
                    or config["skeleton_streams"] != STREAMS.get(name)
                    or config["logit_adjust"] != (0.5 if name == "joint_adjusted_ce" else 0.0)
                ):
                    raise ValueError(f"endpoint trainer config changed: {directory}")
                model_path = directory / "best.pt"
                model_hash = result["artifact_sha256"]["best.pt"]
                result_hash = sha256_file(result_path)

            model = STGCN(manifest["class_count"], graph.A, in_channels=9 if name in STREAMS else 3)
            model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
            model.to(device).eval()
            scores = predict(model, windows, calibration, device, name, parents["parents"])
            if not all(np.isfinite(values).all() for values in scores):
                raise ValueError(f"nonfinite endpoint scores: {name} {seed}")
            predictions = [values.argmax(axis=1) for values in scores]
            prefix = f"{name}_{seed}"
            outputs[f"{prefix}_labels"] = np.concatenate(predictions)
            outputs[f"{prefix}_logits"] = np.concatenate(scores)
            summaries.append({
                "name": name, "seed": seed, "best_epoch": result["best_epoch"],
                "training_seconds": result["total_epoch_seconds"],
                "model_sha256": model_hash, "fit_receipt_sha256": result_hash,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                **score(calibration, predictions, temporal_plan["target_classes"]),
            })
            print(f"scored {name} seed {seed}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    predictions = args.out / "predictions.npz"
    np.savez_compressed(
        predictions,
        labels=np.concatenate([row["labels"] for row in calibration]),
        recording=np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in calibration]),
        **outputs,
    )
    write_once_json(args.out / "report.json", {
        "schema": "har_causal_endpoint_results_v1",
        "plan_sha256": plan_hash,
        "temporal_plan_sha256": temporal_plan_hash,
        "payload_receipt_sha256": sha256_file(receipt_path),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": manifest_hash,
        "launch_sha256": sha256_file(launch_path),
        "predictions_sha256": sha256_file(predictions),
        "protected_final_opened": False,
        "target_classes": temporal_plan["target_classes"],
        "evaluation_device": str(device),
        "elapsed_seconds": time.monotonic() - started,
        "runs": summaries,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "temporal-plan", "payload", "windows", "streams", "runs", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--threads", type=int, default=3)
    run(parser.parse_args())
