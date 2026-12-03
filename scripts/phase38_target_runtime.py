#!/usr/bin/env python3
"""Measure the causal target-fusion path and write a reproducible receipt."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from har.evidence import atomic_write_json, capture_run_environment, sha256_file
from har.protocol import CALIBRATION_SUBJECTS
from har.reliability_fusion import RGBExpert, ReliabilityFusionGate
from har.target_runtime import latency_summary, validate_causal_sidecar
from har.train import get_device
from phase16_cache_fusion import load_rgb_contract


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase16_fusion_s0")
    parser.add_argument("--run", default="outputs/phase38/target_fusion_s0")
    parser.add_argument("--out", default="outputs/phase38/target_runtime.json")
    parser.add_argument("--recording", default="P13_R02")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    if args.recording[:3] not in CALIBRATION_SUBJECTS:
        raise ValueError("runtime evidence must use a calibration recording")
    data, run, out = Path(args.data), Path(args.run), Path(args.out)
    config = json.loads((run / "config.json").read_text())
    cache_config = json.loads((data / "fusion_config.json").read_text())
    if Path(config.get("data", "")).resolve() != data.resolve():
        raise ValueError("target run belongs to a different fusion cache")
    if config.get("selection_used_for_training_or_checkpointing") is not False:
        raise ValueError("target run used selection during training")
    index = json.loads((data / "sequence_index.json").read_text())
    matches = [
        row
        for row in index["splits"]["train"]
        if row["recording"] == args.recording
    ]
    if len(matches) != 1:
        raise ValueError("runtime recording is missing or duplicated")
    sequence = matches[0]
    start, stop = int(sequence["start"]), int(sequence["stop"])

    cache_started = time.perf_counter()
    with np.load(data / "train.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"][start:stop], dtype=np.float32)
        boundary_logits = np.asarray(values["boundary_logits"][start:stop], dtype=np.float32)
        rgb_features = np.asarray(values["rgb_features"][start:stop], dtype=np.float32)
        availability = np.asarray(values["availability"][start:stop], dtype=bool)
        fresh = np.asarray(values["fresh_detection"][start:stop], dtype=bool)
    cache_seconds = time.perf_counter() - cache_started
    cache_bytes = (data / "train.npz").stat().st_size

    rgb_stream = Path(cache_config["rgb_stream"])
    sidecar_path = rgb_stream / f"{args.recording}.json"
    causal_timing = validate_causal_sidecar(json.loads(sidecar_path.read_text()))
    source_stream = Path(cache_config["source_data"]) / sequence["stream"]
    validated_rgb, validated_available, validated_fresh = load_rgb_contract(
        rgb_stream,
        args.recording,
        source_stream,
        expected_dim=config["rgb_dim"],
    )
    if not np.array_equal(validated_rgb, rgb_features):
        raise ValueError("runtime RGB rows drifted from the fusion cache")
    if not np.array_equal(validated_available, availability) or not np.array_equal(
        validated_fresh, fresh
    ):
        raise ValueError("runtime RGB reliability flags drifted")

    device = get_device() if args.device == "auto" else torch.device(args.device)
    rgb_model = RGBExpert(
        config["rgb_dim"], config["num_classes"], config["rgb_hidden_dim"]
    ).to(device)
    rgb_model.load_state_dict(torch.load(run / "rgb.pt", map_location=device))
    rgb_model.eval()
    gate = ReliabilityFusionGate(
        config["target_families"], hidden_dim=config["gate_hidden_dim"]
    ).to(device)
    gate.load_state_dict(torch.load(run / "gate_best.pt", map_location=device))
    gate.eval()
    skeleton_logits_tensor = torch.from_numpy(skeleton_logits).to(device)
    skeleton = skeleton_logits_tensor.softmax(1)
    skeleton_reliability = (
        skeleton_logits_tensor / config["skeleton_temperature_for_reliability"]
    ).softmax(1)
    rgb_tensor = torch.from_numpy(rgb_features).to(device)
    boundary = torch.from_numpy(boundary_logits).to(device).sigmoid()
    available_tensor = torch.from_numpy(availability).to(device)
    fresh_tensor = torch.from_numpy(fresh).to(device)

    def forward(current_available):
        rgb = (rgb_model(rgb_tensor) / config["rgb_temperature"]).softmax(1)
        return gate(
            skeleton,
            rgb,
            boundary,
            current_available,
            fresh_tensor,
            reliability_skeleton_probabilities=skeleton_reliability,
            reliability_rgb_probabilities=rgb,
        )[0]

    with torch.no_grad():
        for _ in range(args.warmup):
            forward(available_tensor)
        synchronize(device)
        samples = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            fused = forward(available_tensor)
            synchronize(device)
            samples.append((time.perf_counter() - started) * 1000 / len(rgb_features))
        missing = forward(torch.zeros_like(available_tensor))
        synchronize(device)
    missing_exact = torch.equal(missing, skeleton)
    finite_outputs = bool(torch.isfinite(fused).all())
    latency = latency_summary(samples)
    max_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    checks = {
        "corrected_causal_rgb_contract": causal_timing["passed"],
        "missing_rgb_exact_skeleton": missing_exact,
        "finite_outputs": finite_outputs,
        "positive_cache_throughput": cache_seconds > 0 and cache_bytes > 0,
        "finite_positive_latency": latency["p95_ms_per_update"] > 0,
    }
    report = {
        "artifact_version": 1,
        "experiment": "phase38_target_runtime",
        "status": (
            "smoke_passed"
            if all(checks.values()) and not config.get("benchmark_eligible", False)
            else ("passed" if all(checks.values()) else "failed")
        ),
        "benchmark_eligible": bool(config.get("benchmark_eligible", False)),
        "source_run_status": "implementation_smoke"
        if config.get("implementation_smoke")
        else "registered_benchmark",
        "recording": args.recording,
        "updates": len(rgb_features),
        "device": str(device),
        "checks": checks,
        "causal_timing": causal_timing,
        "latency": latency,
        "cache_read": {
            "file_bytes": cache_bytes,
            "seconds": cache_seconds,
            "megabytes_per_second": cache_bytes / cache_seconds / 1_000_000,
        },
        "process_max_rss_native_units": max_rss,
        "input_sha256": {
            "train_npz": sha256_file(data / "train.npz"),
            "run_config": sha256_file(run / "config.json"),
            "rgb_checkpoint": sha256_file(run / "rgb.pt"),
            "gate_checkpoint": sha256_file(run / "gate_best.pt"),
            "causal_sidecar": sha256_file(sidecar_path),
        },
        "run_environment": capture_run_environment(),
    }
    atomic_write_json(out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
