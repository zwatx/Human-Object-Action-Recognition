"""Cache frozen endpoint-control ST-GCN embeddings for Phase 16."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import UPDATE_STRIDE, WINDOW_FRAMES
from har.evaluate import load_model
from har.model import SPATIAL_OPERATORS
from har.protocol import CLEAN_PROTOCOL_ID, PROTOCOL_ID
from har.train import get_device, resolve_device


ARTIFACT_VERSION = 1


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(model, windows, device, batch_size):
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            outputs.append(model.extract_features(batch).cpu().numpy())
    if not outputs:
        return np.empty((0, 256), dtype=np.float32)
    return np.concatenate(outputs).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--update-stride", type=int, default=UPDATE_STRIDE)
    parser.add_argument(
        "--development-protocol",
        action="store_true",
        help="cache train embeddings only from a clean selection checkpoint",
    )
    parser.add_argument(
        "--clean-development-protocol",
        action="store_true",
        help="cache a calibration-checkpointed clean development encoder",
    )
    args = parser.parse_args()
    if args.development_protocol and args.clean_development_protocol:
        parser.error("development protocol modes are mutually exclusive")

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_config = json.loads((data / "phase16_config.json").read_text())
    if (
        data_config.get("window") != WINDOW_FRAMES
        or data_config.get("stride") != args.update_stride
    ):
        raise ValueError("input data does not use the requested causal grid")
    run_config = json.loads((run / "config.json").read_text())
    if Path(run_config.get("data", "")).resolve() != data.resolve():
        raise ValueError("endpoint control was not trained on the requested Phase 16 data")
    if run_config.get("rgb_features") or run_config.get("skeleton_streams"):
        raise ValueError("Phase 16 endpoint control must be a skeleton-only encoder")
    spatial_operator = run_config.get("spatial_operator", "stgcn")
    if spatial_operator not in SPATIAL_OPERATORS:
        raise ValueError(f"unsupported spatial operator: {spatial_operator}")
    run_protocol = run_config.get("protocol")
    protocol_id = (
        CLEAN_PROTOCOL_ID if args.clean_development_protocol else PROTOCOL_ID
    )
    checkpoint_role = (
        "calibration" if args.clean_development_protocol else "selection"
    )
    if (args.development_protocol or args.clean_development_protocol) and (
        not isinstance(run_protocol, dict)
        or run_protocol.get("protocol_id") != protocol_id
        or run_protocol.get("checkpoint_role") != checkpoint_role
        or run_protocol.get("final_used_for_training_or_checkpointing") is not False
    ):
        raise ValueError(
            "development embeddings require a clean selection-checkpoint endpoint run"
        )

    device = get_device() if args.device == "auto" else resolve_device(args.device)
    model, classes, _ = load_model(run, data, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    recorded_parameter_count = run_config.get("parameter_count")
    if (
        recorded_parameter_count is not None
        and int(recorded_parameter_count) != parameter_count
    ):
        raise ValueError("endpoint run parameter_count does not match its checkpoint")
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase 16 requires 13 actions plus final background class")
    development = args.development_protocol or args.clean_development_protocol
    splits = ("train",) if development else ("train", "val")
    for split in splits:
        with np.load(data / f"{split}.npz", allow_pickle=False) as values:
            windows = np.asarray(values["X"])
            labels = np.asarray(values["y"])
            boundaries = np.asarray(values["boundary"])
        embeddings = extract(model, windows, device, args.batch_size)
        if embeddings.shape != (len(labels), 256):
            raise ValueError(f"unexpected {split} embedding shape: {embeddings.shape}")
        np.savez_compressed(
            out / f"{split}.npz",
            artifact_version=np.int64(ARTIFACT_VERSION),
            embeddings=embeddings,
            y=labels.astype(np.int64, copy=False),
            boundary=boundaries.astype(np.float32, copy=False),
        )
        print(f"{split}: {embeddings.shape}")

    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(data / name, out / name)
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "source_data": args.data,
        "source_run": args.run,
        "source_checkpoint": str(run / "best.pt"),
        "source_checkpoint_sha256": checkpoint_sha256(run / "best.pt"),
        "source_config_sha256": checkpoint_sha256(run / "config.json"),
        "source_model_parameter_count": parameter_count,
        "spatial_operator": spatial_operator,
        "encoder": "STGCN.extract_features",
        "encoder_frozen": True,
        "embedding_dim": 256,
        "window": WINDOW_FRAMES,
        "stride": args.update_stride,
        "protocol": run_protocol if development else None,
        "final_split_cached": not development,
        "sequence_index_sha256": checkpoint_sha256(data / "sequence_index.json"),
    }
    (out / "embedding_config.json").write_text(json.dumps(config, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
