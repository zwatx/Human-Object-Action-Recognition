"""Cache aligned frozen TCN outputs and contract-v3 live RGB features."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN, MEMORY_UPDATES, UPDATE_STRIDE
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
    protocol_contract,
    validate_split_array_lengths,
)
from har.stream_eval import live_feature_path, load_live_features
from har.train import get_device


ARTIFACT_VERSION = 1


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb_contract(stream_dir, recording, source_stream, expected_dim=None):
    with np.load(source_stream, allow_pickle=False) as stream:
        ends = np.asarray(stream["ends"])
        frame_time = float(np.asarray(stream["bvh_frame_time_seconds"]).item())
        decimation_step = int(np.asarray(stream["bvh_decimation_step"]).item())
    features = load_live_features(
        stream_dir,
        recording,
        ends,
        expected_dim=expected_dim,
        expected_stride=UPDATE_STRIDE,
        expected_frame_time=frame_time,
        expected_decimation_step=decimation_step,
    )
    with np.load(live_feature_path(stream_dir, recording), allow_pickle=False) as values:
        crop_source = np.asarray(values["crop_source"])
        eof = np.asarray(values["eof"])
        decode_unavailable = np.asarray(values["decode_unavailable"])
        zero_feature = np.asarray(values["zero_feature"])
    availability = (crop_source != 0) & ~eof & ~decode_unavailable & ~zero_feature
    fresh = crop_source == 1
    if availability.shape != (len(features),) or fresh.shape != availability.shape:
        raise ValueError(f"{recording}: RGB reliability flags do not align")
    return features, availability, fresh


def validate_development_temporal_run(run_config, embedding_config):
    """Require a temporal checkpoint trained entirely inside the frozen protocol."""

    expected = {
        "protocol_id": PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "checkpoint_role": "selection",
        "final_used_for_training_or_checkpointing": False,
    }
    for name, protocol in (
        ("temporal run", run_config.get("protocol")),
        ("embedding cache", embedding_config.get("protocol")),
    ):
        if not isinstance(protocol, dict) or any(
            protocol.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(f"development fusion requires a clean {name}")


def validate_sequence_index_provenance(embedding_config, index_path, required):
    recorded = embedding_config.get("sequence_index_sha256")
    if recorded is None:
        if required:
            raise ValueError("development embeddings lack sequence-index provenance")
        return
    if recorded != sha256(index_path):
        raise ValueError("embedding sequence-index provenance drifted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--rgb-stream", default="data/rgb_stream_features/inhard_s1")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument(
        "--development-protocol",
        action="store_true",
        help="cache train-subject experts only; never open protected final arrays",
    )
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    rgb_stream = Path(args.rgb_stream)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.development_protocol and (out / "val.npz").exists():
        raise ValueError("development fusion output contains a protected final cache")
    run_config = json.loads((run / "config.json").read_text())
    if run_config.get("memory_updates") != MEMORY_UPDATES:
        raise ValueError("fusion cache requires the registered Phase16 TCN")
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    if Path(run_config.get("data", "")).resolve() != data.resolve():
        raise ValueError("temporal run was trained on different embedding data")
    if run_config.get("embedding_config") != embedding_config:
        raise ValueError("temporal run and cache embedding provenance differ")
    if args.development_protocol:
        validate_development_temporal_run(run_config, embedding_config)
    source_data = Path(embedding_config["source_data"])
    sequence_index_path = data / "sequence_index.json"
    validate_sequence_index_provenance(
        embedding_config, sequence_index_path, args.development_protocol
    )
    sequence_index = json.loads(sequence_index_path.read_text())
    sequences = sequence_index["splits"]
    development_contract = (
        protocol_contract(sequence_index) if args.development_protocol else None
    )
    classes = json.loads((data / "classes.json").read_text())
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = CausalTCN(
        num_classes=run_config["num_classes"],
        input_dim=run_config["input_dim"],
        hidden_dim=run_config["hidden_dim"],
        dropout=run_config["dropout"],
        dilations=run_config["dilations"],
        kernel_size=run_config["kernel_size"],
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()

    rgb_dim = None
    splits = ("train",) if args.development_protocol else ("train", "val")
    rgb_artifact_hashes = {}
    for split in splits:
        with np.load(data / f"{split}.npz", allow_pickle=False) as values:
            embeddings = np.asarray(values["embeddings"])
            labels = np.asarray(values["y"])
            boundaries = np.asarray(values["boundary"])
        validate_split_array_lengths(
            sequences[split], (embeddings, labels, boundaries), split
        )
        skeleton_logits, boundary_logits = [], []
        rgb_features, availability, fresh = [], [], []
        with torch.no_grad():
            for sequence in sequences[split]:
                start, stop = int(sequence["start"]), int(sequence["stop"])
                batch = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
                current_class, current_boundary = model(batch)
                skeleton_logits.append(current_class[0].cpu().numpy())
                boundary_logits.append(current_boundary[0].cpu().numpy())
                current_rgb, current_available, current_fresh = load_rgb_contract(
                    rgb_stream,
                    sequence["recording"],
                    source_data / sequence["stream"],
                    rgb_dim,
                )
                rgb_dim = current_rgb.shape[1]
                if len(current_rgb) != stop - start:
                    raise ValueError(f"{sequence['recording']}: RGB/TCN update length mismatch")
                rgb_features.append(current_rgb)
                availability.append(current_available)
                fresh.append(current_fresh)
                rgb_artifact_hashes[sequence["recording"]] = sha256(
                    live_feature_path(rgb_stream, sequence["recording"])
                )
        arrays = {
            "skeleton_logits": np.concatenate(skeleton_logits).astype(np.float32, copy=False),
            "boundary_logits": np.concatenate(boundary_logits).astype(np.float32, copy=False),
            "rgb_features": np.concatenate(rgb_features).astype(np.float32, copy=False),
            "availability": np.concatenate(availability),
            "fresh_detection": np.concatenate(fresh),
        }
        if not all(len(value) == len(labels) for value in arrays.values()):
            raise ValueError(f"{split}: frozen expert arrays are not aligned")
        np.savez_compressed(
            out / f"{split}.npz",
            artifact_version=np.int64(ARTIFACT_VERSION),
            **arrays,
            y=labels.astype(np.int64, copy=False),
            boundary=boundaries.astype(np.float32, copy=False),
        )
        print(
            f"{split}: rows={len(labels)} rgb={rgb_dim} "
            f"available={arrays['availability'].mean():.3f} fresh={arrays['fresh_detection'].mean():.3f}"
        )

    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(data / name, out / name)
    train_cache_sha256 = sha256(out / "train.npz")
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "source_embedding_data": args.data,
        "source_data": embedding_config["source_data"],
        "source_encoder_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "source_temporal_run": args.run,
        "source_temporal_checkpoint": str(run / "best.pt"),
        "source_temporal_checkpoint_sha256": sha256(run / "best.pt"),
        "rgb_stream": args.rgb_stream,
        "rgb_artifact_version": 3,
        "rgb_dim": rgb_dim,
        "num_classes": len(classes),
        "stride": UPDATE_STRIDE,
        "availability": "crop present and not EOF/decode-unavailable/zero",
        "fresh_detection": "crop_source equals true detection",
        "protocol": development_contract,
        "sequence_index_sha256": sha256(sequence_index_path),
        "rgb_artifact_sha256_by_recording": rgb_artifact_hashes,
        "rgb_recordings": list(rgb_artifact_hashes),
        "train_cache_sha256": train_cache_sha256,
        "final_split_cached": not args.development_protocol,
        "protected_final_arrays_opened": not args.development_protocol,
    }
    (out / "fusion_config.json").write_text(json.dumps(config, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
