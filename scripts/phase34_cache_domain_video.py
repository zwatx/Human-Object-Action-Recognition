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
from har.evidence import atomic_write_json, sha256_file
from har.protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS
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
    center = causal_glove_center(frames[: newest + 1]) or HAND_FALLBACK
    return np.stack([square_crop(frames[index], *center) for index in indices])


def process_recording(
    recording,
    sidecar,
    source,
    out,
    model,
    processor,
    device,
    batch_size,
):
    metadata = json.loads(sidecar.read_text())
    if metadata.get("role") not in {"fit", "calibration"}:
        raise ValueError("Phase 34 may only open fit/calibration media")
    video = Path(metadata["video"]["path"])
    if not video.is_file() or sha256_file(video) != metadata["video"]["sha256"]:
        raise ValueError(f"{recording}: source video is missing or drifted")
    with np.load(source, allow_pickle=False) as values:
        ends = np.asarray(values["ends"], dtype=np.int64)
        update_times = np.asarray(values["update_rgb_times"], dtype=np.float64)
    info = ffprobe(video)
    duration = float(info["duration"])
    crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
    dim = int(model.config.hidden_size)
    workspace_features = np.zeros((len(ends), dim), dtype=np.float32)
    wrist_features = np.zeros((len(ends), dim), dtype=np.float32)
    upper_bounds = np.zeros((len(ends), 2, CLIP_FRAMES), dtype=np.float64)
    available = np.zeros((len(ends), 2), dtype=bool)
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
            workspace, wrist, bounds = [], [], []
            for row in rows:
                indices, upper = causal_clip_indices(
                    float(update_times[row]),
