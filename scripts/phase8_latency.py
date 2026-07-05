"""Phase 8 per-stage latency for the factorized final model (M3 Max).

Times every stage of the deployed pipeline and writes outputs/phase8/latency.json:
  - crop extraction (ffmpeg decode + hand localization + jpeg), per segment,
    on the local videos: InHARD P06_R01.mp4 (overhead view, glove blobs) and
    IKEA Lack_TV_Bench/0025..._13_48 scan_video.avi (pose-wrist crops)
  - DINOv2 embedding on MPS: batch-1 streaming, batch-8 (one segment, K=8),
    batch-64 offline
  - factorized ST-GCN classifier forward on MPS (batch-1 / batch-64) and CPU
    (batch-1), per dataset
  - end-to-end per-segment streaming estimate = crop + K-crop embed + batch-1
    classify (stated as a sum of stage medians, not a separate measurement)

Every reported number names its condition (device, batch). Crop extraction is
wall-clock over a few real segments (ffmpeg-bound), model stages are
warmup+synchronized timer medians.

Usage: PYTHONPATH=src .venv/bin/python scripts/phase8_latency.py
"""

import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from har.embed import load_encoder
from har.evaluate import load_model
from har.train import get_device, load_split
from har import rgb as inhard_rgb
from har import ikea_rgb

K = 8  # crops per segment, the current pipeline default
INHARD_VIDEO = Path("data/InHARD/Online/RGB/P06_R01.mp4")
IKEA_SCAN = "Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48"
IKEA_VIDEO = Path("data/ikea_asm/rgb_dev3") / IKEA_SCAN / "scan_video.avi"
IKEA_POSE = Path("data/ikea_asm/pose_dev3") / (IKEA_SCAN.replace("/", "__") + ".npy")

DATASETS = {
    "inhard_xsubject": ("data/processed_xsubject", "outputs/phase7/factorized_dinov2_s0"),
    "ikea_crossenv": ("data/ikea_asm/processed", "outputs/phase6/factorized_dinov2_s0"),
}


def timed(fn, device, warmup=3, reps=20):
    """Median wall-clock ms of fn() with warmup and MPS sync."""
    for _ in range(warmup):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if device.type == "mps":
            torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)
