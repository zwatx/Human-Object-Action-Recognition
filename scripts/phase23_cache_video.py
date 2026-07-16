#!/usr/bin/env python3
"""Cache frozen causal R3D-18 features for fit/calibration full-scene clips."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.models.video import R3D_18_Weights, r3d_18

import phase15_stageb_inhard as stageb

from har.evidence import atomic_write_json, sha256_file
from har.protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS, protocol_contract
from har.rgb import CROP_FPS, decode_view_segment, ffprobe, view_crop
from har.video_probe import causal_clip_indices


CLIP_FRAMES = 8
CHUNK_SECONDS = 60.0
OVERLAP_SECONDS = 2.0
FEATURE_DIM = 512


def encode_clips(model, transform, clips, device):
    tensor = torch.from_numpy(np.asarray(clips)).permute(0, 1, 4, 2, 3)
    tensor = transform(tensor).to(device)
    with torch.no_grad():
        features = model(tensor).cpu().numpy()
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    return features.astype(np.float32, copy=False)


def process_recording(recording, sidecar, source, out, model, transform, device, batch_size):
    metadata = json.loads(sidecar.read_text())
    video = Path(metadata["video"]["path"])
    if not video.is_file() or sha256_file(video) != metadata["video"]["sha256"]:
        raise ValueError(f"{recording}: source video is missing or drifted")
    with np.load(source, allow_pickle=False) as values:
        ends = np.asarray(values["ends"], dtype=np.int64)
        update_times = np.asarray(values["update_rgb_times"], dtype=np.float64)
    if metadata.get("role") not in {"fit", "calibration"}:
        raise ValueError("Phase 23 cache may only open fit/calibration media")
    info = ffprobe(video)
    duration = float(info["duration"])
    crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
    features = np.zeros((len(ends), FEATURE_DIM), dtype=np.float32)
    upper_bounds = np.zeros((len(ends), CLIP_FRAMES), dtype=np.float64)
    available = np.zeros(len(ends), dtype=bool)
    started = time.time()
    for chunk_start in np.arange(0.0, duration, CHUNK_SECONDS):
        decode_start = max(0.0, chunk_start - OVERLAP_SECONDS)
        selected = np.nonzero(
            (update_times >= chunk_start)
            & (update_times < min(chunk_start + CHUNK_SECONDS, duration))
        )[0]
        if not len(selected):
            continue
        frames = decode_view_segment(
            video,
            crop,
            decode_start,
            min(chunk_start + CHUNK_SECONDS, duration),
            fps=CROP_FPS,
        )
        for start in range(0, len(selected), batch_size):
            batch_rows = selected[start : start + batch_size]
            clips = []
            batch_upper = []
            for row in batch_rows:
                indices, upper = causal_clip_indices(
                    float(update_times[row]),
                    decode_start,
                    len(frames),
                    fps=CROP_FPS,
                    frames=CLIP_FRAMES,
                )
                clips.append(frames[indices])
                batch_upper.append(upper)
            features[batch_rows] = encode_clips(
                model, transform, clips, device
            )
            upper_bounds[batch_rows] = batch_upper
            available[batch_rows] = True
    if not available.all() or not np.isfinite(features).all():
        raise ValueError(f"{recording}: causal video feature coverage is incomplete")
    path = out / f"{recording}.npz"
    with (out / f".{recording}.npz.tmp").open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(1),
            recording=recording,
            role=metadata["role"],
            ends=ends,
            update_rgb_times=update_times,
            frame_time_upper_bounds=upper_bounds,
            features=features.astype(np.float16),
            available=available,
        )
    (out / f".{recording}.npz.tmp").replace(path)
    atomic_write_json(
        out / f"{recording}.json",
        {
            "artifact_version": 1,
            "recording": recording,
            "role": metadata["role"],
            "updates": len(ends),
            "processing_seconds": time.time() - started,
            "artifact_sha256": sha256_file(path),
            "source_video_sha256": metadata["video"]["sha256"],
            "source_phase21_artifact_sha256": sha256_file(source),
            "causal_contract": (
                "eight strictly trailing 6 Hz overhead-view frames; each decoded "
                "frame interval ends at or before the skeleton update time"
            ),
        },
    )
    print(f"{recording}: {len(ends)} updates in {time.time() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--embeddings", default="data/phase18_embeddings_dev_s0")
    parser.add_argument("--out", default="data/phase23_r3d18_fullscene")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recordings", nargs="*")
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    local_rgb, embeddings, out = map(Path, (args.local_rgb, args.embeddings, args.out))
    out.mkdir(parents=True, exist_ok=True)
    sequence_index = json.loads((embeddings / "sequence_index.json").read_text())
    protocol = protocol_contract(sequence_index)
    allowed = FIT_SUBJECTS | CALIBRATION_SUBJECTS
    recordings = [
        row["recording"]
        for row in sequence_index["splits"]["train"]
        if row["recording"][:3] in allowed
    ]
    if args.recordings:
        unknown = set(args.recordings) - set(recordings)
        if unknown:
            raise ValueError(f"requested non-fit/calibration recordings: {sorted(unknown)}")
        recordings = [row for row in recordings if row in set(args.recordings)]
    weights = R3D_18_Weights.KINETICS400_V1
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "r3d_18-b3b3357e.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError("frozen R3D-18 checkpoint is not cached")
    device = torch.device(args.device)
    model = r3d_18(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    transform = weights.transforms()
    todo = [recording for recording in recordings if not (out / f"{recording}.npz").exists()]
    for recording in recordings:
        if recording not in todo:
            print(f"{recording}: already cached", flush=True)
    groups = {}
    for recording in todo:
        video = Path(json.loads((local_rgb / f"{recording}.json").read_text())["video"]["path"])
        if video.is_file():
            groups.setdefault("local", []).append(recording)
        elif args.fetch_missing:
            archive_start, _ = stageb.locate_target(f"Online/RGB/{recording}.mp4")
            groups.setdefault(archive_start, []).append(recording)
        else:
            raise FileNotFoundError(
                f"{recording}: source video is absent; use --fetch-missing"
            )
    for archive_start in sorted(groups, key=lambda value: (value == "local", str(value))):
        group = groups[archive_start]
        remote = archive_start != "local"
        if remote and shutil.disk_usage(".").free < 20_000_000_000:
            raise SystemExit("under 20 GB free; refusing development video fetch")
        try:
            if remote:
                stageb.fetch_block(group)
            for recording in group:
                process_recording(
                    recording,
                    local_rgb / f"{recording}.json",
                    local_rgb / f"{recording}.npz",
                    out,
                    model,
                    transform,
                    device,
                    args.batch_size,
                )
        finally:
            if remote:
                for recording in group:
                    metadata = json.loads(
                        (local_rgb / f"{recording}.json").read_text()
                    )
                    Path(metadata["video"]["path"]).unlink(missing_ok=True)
                stageb.reset_volumes()
    complete_recordings = [
        recording
        for recording in recordings
        if (out / f"{recording}.npz").is_file()
    ]
    atomic_write_json(
        out / "cache_config.json",
        {
            "artifact_version": 1,
            "experiment": "phase23_video_representation_screen",
            "encoder": "torchvision_r3d_18_kinetics400_v1",
            "encoder_checkpoint_sha256": sha256_file(checkpoint),
            "feature_dim": FEATURE_DIM,
            "clip_frames": CLIP_FRAMES,
            "decode_fps": CROP_FPS,
            "view": "full_overhead_quadrant",
            "protocol": protocol,
            "cached_roles": ["fit", "calibration"],
            "cached_recordings": complete_recordings,
            "selection_media_opened": False,
            "protected_final_media_opened": False,
            "causal_extraction_contract": (
                "each update uses eight strictly trailing 6 Hz full-overhead frames; "
                "every decoded frame interval ends no later than the update time"
            ),
        },
    )
    print(f"cached {len(complete_recordings)} fit/calibration recordings", flush=True)


if __name__ == "__main__":
    main()
