#!/usr/bin/env python3
"""Align a promoted domain-video expert with clean dense skeleton logits."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN
from har.domain_video import load_recording_features, validate_fusion_cache_config
from har.evidence import atomic_write_json, sha256_file
from har.protocol import clean_protocol_contract, validate_split_array_lengths
from har.train import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--video-cache", required=True)
    parser.add_argument("--phase34-gate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    data, run, video_cache, gate_path, out = map(
        Path,
        (args.data, args.run, args.video_cache, args.phase34_gate, args.out),
    )
    out.mkdir(parents=True, exist_ok=True)
    if (out / "val.npz").exists():
        raise ValueError("Phase 35 output contains a protected-final cache")
    index = json.loads((data / "sequence_index.json").read_text())
    expected_protocol = clean_protocol_contract(index)
    run_config = json.loads((run / "config.json").read_text())
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    if run_config.get("protocol") != expected_protocol:
        raise ValueError("Phase 35 requires a calibration-checkpointed temporal run")
    if embedding_config.get("protocol") != expected_protocol:
        raise ValueError("Phase 35 requires clean endpoint embeddings")
    if Path(run_config.get("data", "")).resolve() != data.resolve():
        raise ValueError("temporal run was trained on different embeddings")
    gate = json.loads(gate_path.read_text())
    video_config = json.loads((video_cache / "cache_config.json").read_text())
    recordings = validate_fusion_cache_config(
        video_config, index, gate, sha256_file(gate_path)
    )
    classes = json.loads((data / "classes.json").read_text())
    with np.load(data / "train.npz", allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    sequences = index["splits"]["train"]
    validate_split_array_lengths(
        sequences, (embeddings, labels, boundaries), "train"
    )
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = CausalTCN(
        num_classes=run_config["num_classes"],
        input_dim=run_config["input_dim"],
        hidden_dim=run_config["hidden_dim"],
        dropout=run_config["dropout"],
        dilations=run_config["dilations"],
        kernel_size=run_config["kernel_size"],
        expected_memory_updates=run_config["memory_updates"],
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()
    skeleton_logits, boundary_logits = [], []
    video_features, availability, fresh = [], [], []
    video_hashes = {}
    with torch.no_grad():
        for sequence in sequences:
            recording = sequence["recording"]
            if recording not in recordings:
                raise ValueError(f"{recording}: domain video is missing")
            start, stop = int(sequence["start"]), int(sequence["stop"])
            current = torch.from_numpy(embeddings[start:stop]).unsqueeze(0).to(device)
            current_class, current_boundary = model(current)
            skeleton_logits.append(current_class[0].cpu().numpy())
            boundary_logits.append(current_boundary[0].cpu().numpy())
            video_path = video_cache / f"{recording}.npz"
            with np.load(video_path, allow_pickle=False) as values:
                cached_ends = np.asarray(values["ends"])
                cached_times = np.asarray(values["update_rgb_times"])
                current_available = np.asarray(values["available"]).all(1)
                current_fresh = np.asarray(values["fresh_detection"])
            with np.load(
                Path(embedding_config["source_data"]) / sequence["stream"],
                allow_pickle=False,
            ) as stream:
                expected_ends = np.asarray(stream["ends"])
            if not np.array_equal(cached_ends, expected_ends):
                raise ValueError(f"{recording}: video and skeleton grids differ")
            current_video = load_recording_features(
                video_path, cached_times, int(video_config["feature_dim"])
            )
            if len(current_video) != stop - start:
                raise ValueError(f"{recording}: video and embedding rows differ")
            video_features.append(current_video)
            availability.append(current_available)
            fresh.append(current_fresh)
            video_hashes[recording] = sha256_file(video_path)
    arrays = {
        "skeleton_logits": np.concatenate(skeleton_logits).astype(np.float32),
        "boundary_logits": np.concatenate(boundary_logits).astype(np.float32),
        "rgb_features": np.concatenate(video_features).astype(np.float32),
        "availability": np.concatenate(availability),
        "fresh_detection": np.concatenate(fresh),
        "y": labels.astype(np.int64),
        "boundary": boundaries.astype(np.float32),
    }
    with (out / "train.npz").open("wb") as handle:
        np.savez_compressed(handle, artifact_version=np.int64(1), **arrays)
    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(data / name, out / name)
    atomic_write_json(
        out / "fusion_config.json",
        {
            "artifact_version": 1,
            "experiment": "phase35_factorized_causal_fusion",
            "source_embedding_data": args.data,
            "source_data": embedding_config["source_data"],
            "source_temporal_run": args.run,
            "source_temporal_checkpoint_sha256": sha256_file(run / "best.pt"),
            "rgb_stream": args.video_cache,
            "rgb_dim": arrays["rgb_features"].shape[1],
            "num_classes": len(classes),
            "stride": run_config["update_stride"],
            "decoder_sustain_updates": run_config["decoder_sustain_updates"],
            "decoder_refractory_updates": run_config["decoder_refractory_updates"],
            "boundary_tolerance_updates": max(
                1, round(15 / run_config["update_stride"])
            ),
            "protocol": expected_protocol,
            "phase34_gate_sha256": sha256_file(gate_path),
            "rgb_artifact_sha256_by_recording": video_hashes,
            "final_split_cached": False,
            "protected_final_arrays_opened": False,
        },
    )


if __name__ == "__main__":
    main()
