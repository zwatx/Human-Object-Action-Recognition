"""Cache multi-scale embeddings and causal action-age targets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.adaptive_context import (
    CONTEXT_SCALES,
    action_age_targets,
    crop_context,
    teacher_scale_targets,
)
from har.evaluate import load_model
from har.train import get_device


ARTIFACT_VERSION = 1


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_completed_run(run):
    config = json.loads((run / "config.json").read_text())
    history = json.loads((run / "history.json").read_text())
    epochs = config.get("epochs")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("source encoder has no valid configured epoch count")
    if len(history) != epochs or history[-1].get("epoch") != epochs - 1:
        raise ValueError("source encoder training is incomplete")
    if not (run / "best.pt").is_file() or not (run / "last.pt").is_file():
        raise ValueError("source encoder is missing its best or last checkpoint")
    return config


def extract_scale_embeddings(model, windows, device, batch_size, scales=CONTEXT_SCALES):
    outputs = []
    model.eval()
    with torch.no_grad():
        for scale in scales:
            cropped = crop_context(windows, scale)
            parts = []
            for start in range(0, len(cropped), batch_size):
                batch = torch.from_numpy(cropped[start : start + batch_size]).to(device)
                parts.append(model.extract_features(batch).cpu().numpy())
            outputs.append(
                np.concatenate(parts) if parts else np.empty((0, 256), dtype=np.float32)
            )
    return np.stack(outputs, axis=1).astype(np.float32, copy=False)


def load_targets(data, split, sequences, boundaries):
    ages = []
    for sequence in sequences:
        with np.load(data / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
        if len(ends) != sequence["stop"] - sequence["start"]:
            raise ValueError(f"{sequence['recording']}: stream/index length mismatch")
        ages.append(action_age_targets(gt, ends, max_age=max(CONTEXT_SCALES)))
    ages = np.concatenate(ages).astype(np.float32, copy=False)
    scale_targets = teacher_scale_targets(ages, boundaries, sequences)
    return ages, scale_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((data / "phase16_config.json").read_text())
    if config.get("window") != max(CONTEXT_SCALES) or config.get("stride") != 15:
        raise ValueError("adaptive experiment requires the Phase16 45/15 causal grid")
    index = json.loads((data / "sequence_index.json").read_text())
    run_config = validate_completed_run(run)
    device = get_device()
    model, classes, loaded_run_config = load_model(run, data, device)
    if loaded_run_config != run_config:
        raise ValueError("source encoder configuration changed while loading")
    if run_config.get("rgb_features") or run_config.get("skeleton_streams"):
        raise ValueError("adaptive experiment requires the skeleton-only endpoint encoder")

    for split in ("train", "val"):
        with np.load(data / f"{split}.npz", allow_pickle=False) as values:
            windows = np.asarray(values["X"])
            labels = np.asarray(values["y"])
            boundaries = np.asarray(values["boundary"])
        sequences = index["splits"][split]
        embeddings = extract_scale_embeddings(
            model, windows, device, args.batch_size, CONTEXT_SCALES
        )
        ages, scale_targets = load_targets(data, split, sequences, boundaries)
        if not (len(embeddings) == len(labels) == len(ages)):
            raise ValueError(f"{split}: embedding and target lengths differ")
        np.savez_compressed(
            out / f"{split}.npz",
            artifact_version=np.int64(ARTIFACT_VERSION),
            embeddings=embeddings,
            y=labels.astype(np.int64, copy=False),
            boundary=boundaries.astype(np.float32, copy=False),
            age=ages,
            scale_target=scale_targets,
        )
        print(f"{split}: embeddings={embeddings.shape}")

    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(data / name, out / name)
    checkpoint = run / "best.pt"
    output_config = {
        "artifact_version": ARTIFACT_VERSION,
        "source_data": args.data,
        "source_run": args.run,
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": sha256(checkpoint),
        "encoder": "shared STGCN.extract_features",
        "encoder_frozen": True,
        "embedding_dim": 256,
        "context_scales": list(CONTEXT_SCALES),
        "stride": 15,
        "age_target": "inclusive endpoint-state run length clipped to 45 frames",
        "scale_target": "prior age with current-boundary reset",
        "classes": len(classes),
    }
    (out / "adaptive_embedding_config.json").write_text(json.dumps(output_config, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
