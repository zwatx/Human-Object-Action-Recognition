#!/usr/bin/env python3
"""Cache dual-view trailing VideoMAE features from an Assembly101 checkpoint."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import VideoMAEImageProcessor, VideoMAEModel

import phase15_stageb_inhard as stageb
from har.domain_video import ALLOWED_ENCODERS
from har.evidence import atomic_write_json, sha256_file, write_once_json
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.rgb import (
    CROP_FPS,
    HAND_FALLBACK,
    causal_glove_center,
    decode_view_segment,
    ffprobe,
    square_crop,
    view_crop,
)
from har.video_probe import causal_clip_indices
from har.train import get_device


CLIP_FRAMES = 16
CHUNK_SECONDS = 60.0


def encode_views(model, processor, workspace, wrist, device):
    videos = [*workspace, *wrist]
    inputs = processor(videos, return_tensors="pt")
    pixels = inputs["pixel_values"].to(device)
    with torch.no_grad():
        features = model(pixel_values=pixels).last_hidden_state.mean(1)
    features = torch.nn.functional.normalize(features, dim=1).cpu().numpy()
    split = len(workspace)
    return features[:split].astype(np.float32), features[split:].astype(np.float32)


def wrist_clip(frames, indices):
    newest = int(indices[-1])
    detected = causal_glove_center(frames[: newest + 1])
    center = detected or HAND_FALLBACK
    clip = np.stack([square_crop(frames[index], *center) for index in indices])
    return clip, detected is not None


def process_recording(
    recording,
    role,
    video,
    video_sha256,
    ends,
    update_times,
    out,
    model,
    processor,
    device,
    batch_size,
    allow_selection=False,
):
    allowed_roles = {"fit", "calibration"}
    if allow_selection:
        allowed_roles.update(("selection", "final"))
    if role not in allowed_roles:
        raise ValueError("video role is not authorized for this cache")
    video = Path(video)
    if not video.is_file() or sha256_file(video) != video_sha256:
        raise ValueError(f"{recording}: source video is missing or drifted")
    info = ffprobe(video)
    duration = float(info["duration"])
    crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
    dim = int(model.config.hidden_size)
    workspace_features = np.zeros((len(ends), dim), dtype=np.float32)
    wrist_features = np.zeros((len(ends), dim), dtype=np.float32)
    upper_bounds = np.zeros((len(ends), 2, CLIP_FRAMES), dtype=np.float64)
    available = np.zeros((len(ends), 2), dtype=bool)
    fresh_detection = np.zeros(len(ends), dtype=bool)
    overlap = CLIP_FRAMES / CROP_FPS + 1.0
    started = time.time()
    for chunk_start in np.arange(0.0, duration, CHUNK_SECONDS):
        decode_start = max(0.0, chunk_start - overlap)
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
            rows = selected[start : start + batch_size]
            workspace, wrist, bounds, fresh = [], [], [], []
            for row in rows:
                indices, upper = causal_clip_indices(
                    float(update_times[row]),
                    decode_start,
                    len(frames),
                    fps=CROP_FPS,
                    frames=CLIP_FRAMES,
                )
                workspace.append(frames[indices])
                current_wrist, current_fresh = wrist_clip(frames, indices)
                wrist.append(current_wrist)
                fresh.append(current_fresh)
                bounds.append(upper)
            workspace_batch, wrist_batch = encode_views(
                model, processor, workspace, wrist, device
            )
            workspace_features[rows] = workspace_batch
            wrist_features[rows] = wrist_batch
            upper_bounds[rows, 0] = bounds
            upper_bounds[rows, 1] = bounds
            available[rows] = True
            fresh_detection[rows] = fresh
    if not available.all():
        raise ValueError(f"{recording}: dual-view feature coverage is incomplete")
    path = out / f"{recording}.npz"
    with path.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(1),
            recording=recording,
            ends=ends,
            update_rgb_times=update_times,
            frame_time_upper_bounds=upper_bounds,
            workspace_features=workspace_features.astype(np.float16),
            wrist_features=wrist_features.astype(np.float16),
            available=available,
            fresh_detection=fresh_detection,
        )
    atomic_write_json(
        out / f"{recording}.json",
        {
            "artifact_version": 1,
            "recording": recording,
            "role": role,
            "updates": len(ends),
            "processing_seconds": time.time() - started,
            "artifact_sha256": sha256_file(path),
            "source_video_sha256": video_sha256,
            "strictly_trailing": True,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pretraining-manifest", required=True)
    parser.add_argument("--selection-gate")
    parser.add_argument("--protected-final-freeze")
    parser.add_argument("--encoder", choices=sorted(ALLOWED_ENCODERS), required=True)
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--rgb-dir", default="data/InHARD/Online/RGB")
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--recordings", nargs="*")
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    pretraining = json.loads(Path(args.pretraining_manifest).read_text())
    if "assembly101" not in pretraining.get("datasets", []):
        raise ValueError("pretraining manifest must include Assembly101")
    if args.selection_gate and args.protected_final_freeze:
        parser.error("selection and protected-final authorization are exclusive")
    local_rgb, embeddings, out = map(
        Path, (args.local_rgb, args.embeddings, args.out)
    )
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((embeddings / "sequence_index.json").read_text())
    selection_gate = None
    if args.selection_gate:
        selection_gate = json.loads(Path(args.selection_gate).read_text())
        if not selection_gate.get("passed") or not selection_gate.get("fusion_authorized"):
            raise ValueError("selection media requires a passed Phase 34 fusion gate")
        selection_gate["artifact_sha256"] = sha256_file(Path(args.selection_gate))
    final_freeze = None
    if args.protected_final_freeze:
        final_freeze = json.loads(Path(args.protected_final_freeze).read_text())
        if not (
            final_freeze.get("passed") is True
            and final_freeze.get("protected_final_authorized") is True
            and final_freeze.get("allowed_evaluations") == 1
            and final_freeze.get("evaluation_count") == 0
            and final_freeze.get("protected_final_opened") is False
        ):
            raise ValueError("protected-final media requires an authorized freeze")
    if final_freeze:
        entries = index["splits"]["val"]
        allowed = FINAL_SUBJECTS
    else:
        entries = index["splits"]["train"]
        allowed = FIT_SUBJECTS | CALIBRATION_SUBJECTS
        if selection_gate:
            allowed |= SELECTION_SUBJECTS
    entries = [row for row in entries if row["recording"][:3] in allowed]
    entry_by_recording = {row["recording"]: row for row in entries}
    all_recordings = [row["recording"] for row in entries]
    recordings = all_recordings
    if args.recordings:
        unknown = set(args.recordings) - set(all_recordings)
        if unknown:
            raise ValueError(f"requested held-out recordings: {sorted(unknown)}")
        recordings = [row for row in recordings if row in set(args.recordings)]
    processor = VideoMAEImageProcessor.from_pretrained(
        checkpoint, local_files_only=True
    )
    model = VideoMAEModel.from_pretrained(checkpoint, local_files_only=True)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model = model.to(device).eval()
    model.requires_grad_(False)
    embedding_config = json.loads((embeddings / "embedding_config.json").read_text())
    source_data = Path(embedding_config["source_data"])
    if final_freeze:
        freeze_path = Path(args.protected_final_freeze)
        write_once_json(
            freeze_path.with_name(f"{freeze_path.stem}_access_claim.json"),
            {
                "artifact_version": 1,
                "status": "claimed",
                "phase37_freeze_sha256": sha256_file(freeze_path),
                "scope": "protected_final_video_and_skeleton_cache",
            },
        )
    for recording in recordings:
        if (out / f"{recording}.npz").is_file():
            print(f"{recording}: already cached", flush=True)
            continue
        entry = entry_by_recording[recording]
        if final_freeze:
            with np.load(source_data / entry["stream"], allow_pickle=False) as values:
                ends = np.asarray(values["ends"], dtype=np.int64)
                frame_time = float(values["bvh_frame_time_seconds"])
                step = int(values["bvh_decimation_step"])
            update_times = stageb.rgb_times_for_ends(ends, step, frame_time)
            role = "final"
            video = Path(args.rgb_dir) / f"{recording}.mp4"
        else:
            metadata = json.loads((local_rgb / f"{recording}.json").read_text())
            with np.load(local_rgb / f"{recording}.npz", allow_pickle=False) as values:
                ends = np.asarray(values["ends"], dtype=np.int64)
                update_times = np.asarray(values["update_rgb_times"], dtype=np.float64)
            role = metadata["role"]
            video = Path(metadata["video"]["path"])
        remote = not video.is_file()
        if remote and not args.fetch_missing:
            raise FileNotFoundError(f"{recording}: use --fetch-missing")
        if remote and shutil.disk_usage(".").free < 20_000_000_000:
            raise RuntimeError("under 20 GB free; refusing development video fetch")
        try:
            if remote:
                archive_start, _ = stageb.locate_target(f"Online/RGB/{recording}.mp4")
                stageb.fetch_block([recording])
            process_recording(
                recording,
                role,
                video,
                sha256_file(video),
                ends,
                update_times,
                out,
                model,
                processor,
                device,
                args.batch_size,
                allow_selection=selection_gate is not None or final_freeze is not None,
            )
        finally:
            if remote:
                video.unlink(missing_ok=True)
                stageb.reset_volumes()
    complete = [row for row in all_recordings if (out / f"{row}.npz").is_file()]
    atomic_write_json(
        out / "cache_config.json",
        {
            "artifact_version": 1,
            "experiment": "phase34_domain_video",
            "encoder": args.encoder,
            "checkpoint": str(checkpoint),
            "checkpoint_manifest_sha256": sha256_file(Path(args.pretraining_manifest)),
            "pretraining_datasets": pretraining["datasets"],
            "feature_dim": int(model.config.hidden_size),
            "views": ["workspace", "wrist"],
            "clip_frames": CLIP_FRAMES,
            "decode_fps": CROP_FPS,
            "strictly_trailing": True,
            "cached_recordings": complete,
            "selection_media_opened": selection_gate is not None,
            "phase34_gate_sha256": (
                None if selection_gate is None else selection_gate["artifact_sha256"]
            ),
            "protected_final_media_opened": final_freeze is not None,
            "phase37_freeze_sha256": (
                None
                if final_freeze is None
                else sha256_file(Path(args.protected_final_freeze))
            ),
        },
    )


if __name__ == "__main__":
    main()
