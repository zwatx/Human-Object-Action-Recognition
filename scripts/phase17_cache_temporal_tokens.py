#!/usr/bin/env python3
"""Cache clean-protocol ST-GCN temporal tokens without opening final arrays."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.evaluate import load_model
from har.model import SPATIAL_OPERATORS
from har.protocol import protocol_contract, validate_split_array_lengths
from har.stream_audit import atomic_write_json, sha256_file
from har.train import get_device


ARTIFACT_VERSION = 1


def validate_source_run(run: Path, data: Path, sequence_index: dict) -> dict:
    """Require a completed endpoint run selected under the exact clean protocol."""

    config = json.loads((run / "config.json").read_text())
    if Path(config.get("data", "")).resolve() != data.resolve():
        raise ValueError("endpoint run was trained on different source data")
    expected_protocol = protocol_contract(sequence_index)
    if config.get("protocol") != expected_protocol:
        raise ValueError("endpoint run does not carry the exact development protocol")
    if config.get("rgb_features") or config.get("skeleton_streams"):
        raise ValueError("temporal-token probe requires the skeleton-only endpoint control")
    spatial_operator = config.get("spatial_operator", "stgcn")
    if spatial_operator not in SPATIAL_OPERATORS:
        raise ValueError(f"unsupported spatial operator: {spatial_operator}")
    history = json.loads((run / "history.json").read_text())
    if len(history) != int(config.get("epochs", -1)):
        raise ValueError("endpoint run is incomplete")
    if not (run / "best.pt").is_file():
        raise ValueError("endpoint run has no selection checkpoint")
    return config


def extract_tokens(model, windows: np.ndarray, device, batch_size: int) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            tokens = model.extract_temporal_features(batch)
            if start == 0:
                pooled = model.extract_features(batch)
                if not torch.allclose(tokens.mean(dim=1), pooled, atol=1e-5, rtol=1e-5):
                    raise ValueError("temporal-token mean does not reproduce pooled features")
            outputs.append(tokens.cpu().numpy())
    if not outputs:
        raise ValueError("cannot cache an empty training split")
    return np.concatenate(outputs).astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    data = Path(args.data).resolve()
    run = Path(args.run).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sequence_index_path = data / "sequence_index.json"
    sequence_index = json.loads(sequence_index_path.read_text())
    run_config = validate_source_run(run, data, sequence_index)

    with np.load(data / "train.npz", allow_pickle=False) as values:
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"], dtype=np.int64)
        boundaries = np.asarray(values["boundary"], dtype=np.float32)
    validate_split_array_lengths(
        sequence_index["splits"]["train"],
        (windows, labels, boundaries),
        "train",
    )

    device = get_device()
    model, classes, _ = load_model(run, data, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    recorded_parameter_count = run_config.get("parameter_count")
    if (
        recorded_parameter_count is not None
        and int(recorded_parameter_count) != parameter_count
    ):
        raise ValueError("endpoint run parameter_count does not match its checkpoint")
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("temporal-token probe requires 13 actions plus background")
    if not hasattr(model, "fc"):
        raise ValueError("source endpoint model has no skeleton classifier")
    tokens = extract_tokens(model, windows, device, args.batch_size)
    if tokens.shape[:2] != (len(labels), 12) or tokens.shape[2] != 256:
        raise ValueError(f"unexpected temporal-token shape {tokens.shape}")

    classifier_weight = model.fc.weight.detach().cpu().numpy()[:, :, 0, 0]
    classifier_bias = model.fc.bias.detach().cpu().numpy()
    temporary = out / ".train.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            temporal_tokens=tokens,
            y=labels,
            boundary=boundaries,
            source_classifier_weight=classifier_weight.astype(np.float32, copy=False),
            source_classifier_bias=classifier_bias.astype(np.float32, copy=False),
        )
    temporary.replace(out / "train.npz")
    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(data / name, out / name)
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "artifact_kind": "har_temporal_tokens",
        "encoder": "STGCN.extract_temporal_features",
        "token_layout": "updates,time,channels",
        "token_count": 12,
        "token_dim": 256,
        "temporal_order": "oldest_to_newest",
        "joint_pool": "mean",
        "temporal_pool": None,
        "window": 45,
        "stride": 15,
        "source_data": str(data),
        "source_run": str(run),
        "source_checkpoint": str(run / "best.pt"),
        "source_checkpoint_sha256": sha256_file(run / "best.pt"),
        "source_config_sha256": sha256_file(run / "config.json"),
        "source_model_parameter_count": parameter_count,
        "spatial_operator": run_config.get("spatial_operator", "stgcn"),
        "sequence_index_sha256": sha256_file(sequence_index_path),
        "protocol": run_config["protocol"],
        "final_split_cached": False,
    }
    atomic_write_json(out / "embedding_config.json", config)
    print(f"train tokens: {tokens.shape}")
    print("wrote", out)


if __name__ == "__main__":
    main()
