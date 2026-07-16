#!/usr/bin/env python3
"""Profile a frozen Checkpoint D encoder family on one real P15 window."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from har.evaluate import load_model
from har.protocol import protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file


ARTIFACT_VERSION = 1
PROFILE_OPERATORS = ("stgcn", "ctr_static", "ctr_dynamic")
BLOCK_PROFILE_OPERATORS = ("stgcn", "block_plain", "block_spd")


def _synchronize() -> None:
    torch.mps.synchronize()


def _input_sha256(window: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(window.dtype).encode())
    digest.update(np.asarray(window.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(window).tobytes())
    return digest.hexdigest()


def _validate_run(
    run: Path,
    data: Path,
    expected_protocol: dict,
    operators: tuple[str, ...] = PROFILE_OPERATORS,
) -> dict:
    config_path = run / "config.json"
    history_path = run / "history.json"
    checkpoint_path = run / "best.pt"
    if not (config_path.is_file() and history_path.is_file() and checkpoint_path.is_file()):
        raise ValueError(f"incomplete encoder run: {run}")
    config = json.loads(config_path.read_text())
    operator = config.get("spatial_operator", "stgcn")
    history = json.loads(history_path.read_text())
    if operator not in operators:
        raise ValueError(f"unsupported spatial operator in {run}: {operator}")
    if Path(config.get("data", "")).resolve() != data:
        raise ValueError(f"{run} was trained on different source data")
    if config.get("protocol") != expected_protocol:
        raise ValueError(f"{run} does not carry the exact development protocol")
    if len(history) != int(config.get("epochs", -1)):
        raise ValueError(f"encoder run is incomplete: {run}")
    if config.get("rgb_features") or config.get("skeleton_streams"):
        raise ValueError("Checkpoint D profiling requires skeleton-only encoders")
    return config


def profile_runs(
    runs: list[Path],
    data: Path,
    warmup: int,
    repetitions: int,
    operators: tuple[str, ...] = PROFILE_OPERATORS,
) -> tuple[dict, dict[str, np.ndarray]]:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Checkpoint D profiling requires MPS")
    if warmup < 0 or repetitions < 1:
        raise ValueError("warmup must be nonnegative and repetitions must be positive")

    index_path = data / "sequence_index.json"
    index = json.loads(index_path.read_text())
    expected_protocol = protocol_contract(index)
    partitions = protocol_partitions(index)
    p15_sequences = [
        row for row in partitions["selection"]["sequences"]
        if row["recording"].startswith("P15_")
    ]
    if not p15_sequences:
        raise ValueError("selection partition has no P15 recording")
    source_row = int(p15_sequences[0]["start"])
    with np.load(data / "train.npz", allow_pickle=False) as values:
        window = np.asarray(values["X"][source_row : source_row + 1])
    if window.shape != (1, 3, 45, 21):
        raise ValueError(f"unexpected profile input shape: {window.shape}")

    device = torch.device("mps")
    models = {}
    configs = {}
    resolved_runs = {}
    for run in map(Path, runs):
        resolved = run.resolve()
        config = _validate_run(resolved, data, expected_protocol, operators)
        operator = config.get("spatial_operator", "stgcn")
        if operator in models:
            raise ValueError(f"duplicate profile operator: {operator}")
        model, _, normalized = load_model(resolved, data, device)
        models[operator] = model
        configs[operator] = normalized
        resolved_runs[operator] = resolved
    if set(models) != set(operators):
        raise ValueError(f"profile requires exactly {operators}")
    seeds = {int(config.get("seed", -1)) for config in configs.values()}
    if len(seeds) != 1 or min(seeds) < 0:
        raise ValueError("profile runs must use the same recorded seed")

    x = torch.from_numpy(window).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            for operator in operators:
                _synchronize()
                models[operator](x)
                _synchronize()

        samples = {
            operator: np.empty(repetitions, dtype=np.float64)
            for operator in operators
        }
        for repetition in range(repetitions):
            # Rotate the first model so fixed ordering does not favor one operator.
            order = operators[repetition % len(operators):] + (
                operators[: repetition % len(operators)]
            )
            for operator in order:
                _synchronize()
                started = time.perf_counter_ns()
                models[operator](x)
                _synchronize()
                samples[operator][repetition] = (time.perf_counter_ns() - started) / 1e6

    run_rows = {}
    for operator in operators:
        run = resolved_runs[operator]
        values = samples[operator]
        run_rows[operator] = {
            "run": str(run),
            "checkpoint_sha256": sha256_file(run / "best.pt"),
            "config_sha256": sha256_file(run / "config.json"),
            "parameter_count": int(configs[operator]["parameter_count"]),
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
        }
    baseline = run_rows["stgcn"]
    ratios = {}
    for operator in operators[1:]:
        row = run_rows[operator]
        ratios[f"{operator}_parameters"] = row["parameter_count"] / baseline["parameter_count"]
        ratios[f"{operator}_median_latency"] = row["median_ms"] / baseline["median_ms"]
        ratios[f"{operator}_p95_latency"] = row["p95_ms"] / baseline["p95_ms"]
    result = {
        "artifact_version": ARTIFACT_VERSION,
        "seed": seeds.pop(),
        "device": "mps",
        "input": {
            "shape": list(window.shape),
            "recording": p15_sequences[0]["recording"],
            "source_row": source_row,
            "sha256": _input_sha256(window),
        },
        "measurement": {
            "warmup": warmup,
            "repetitions": repetitions,
            "interleaved": True,
            "synchronize_each": True,
        },
        "runs": run_rows,
        "ratios_vs_stgcn": ratios,
        "protocol": expected_protocol,
        "provenance": {
            "source_data": str(data),
            "sequence_index_sha256": sha256_file(index_path),
        },
    }
    arrays = {f"{operator}_ms": values for operator, values in samples.items()}
    arrays["source_window"] = window
    return result, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument(
        "--family", choices=("ctr", "block"), default="ctr",
        help="operator family; the default preserves the frozen CTR profile",
    )
    args = parser.parse_args()

    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    operators = PROFILE_OPERATORS if args.family == "ctr" else BLOCK_PROFILE_OPERATORS
    result, arrays = profile_runs(
        [Path(run) for run in args.run],
        data,
        args.warmup,
        args.repetitions,
        operators=operators,
    )
    if args.samples_out:
        sample_path = Path(args.samples_out).resolve()
    elif out.stem.endswith("_s0"):
        sample_path = out.with_name(f"{out.stem[:-3]}_samples_s0.npz")
    else:
        sample_path = out.with_name(f"{out.stem}_samples.npz")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = sample_path.with_name(f".{sample_path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, sample_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    result["sample_artifact"] = {
        "path": sample_path.name,
        "sha256": sha256_file(sample_path),
    }
    atomic_write_json(out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
