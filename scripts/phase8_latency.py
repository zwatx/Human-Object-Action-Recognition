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


def classifier_latency():
    out = {}
    mps = get_device()
    for name, (data, run) in DATASETS.items():
        model, _, cfg = load_model(run, data, mps)
        Xva, _ = load_split(data, "val")
        rgb = torch.from_numpy(np.load(cfg["rgb_features"])["val"])
        entry = {}
        with torch.no_grad():
            for dev in (mps, torch.device("cpu")):
                m = model.to(dev)
                x1, r1 = Xva[:1].to(dev), rgb[:1].to(dev)
                entry[f"{dev.type}_batch1_ms_per_clip"] = timed(lambda: m(x1, r1), dev, reps=50)
                if dev.type == "mps":
                    x64, r64 = Xva[:64].to(dev), rgb[:64].to(dev)
                    entry["mps_batch64_ms_per_clip"] = timed(lambda: m(x64, r64), dev) / 64
        model.to(mps)
        out[name] = entry
    return out


def embedding_latency():
    device = get_device()
    encode = load_encoder("dinov2", device)
    crop_dir = Path("data/rgb_crops/P06_R01")
    files = sorted(crop_dir.glob("row*_f*.jpg"))[:64]
    if len(files) < 64:
        raise SystemExit(f"need 64 crop jpegs in {crop_dir} for batch-64 timing, "
                         f"found {len(files)}")
    imgs = [Image.open(f).convert("RGB") for f in files]
    dev = device
    return {
        "mps_batch1_ms_per_crop": timed(lambda: encode(imgs[:1]), dev),
        "mps_batch8_ms_per_segment": timed(lambda: encode(imgs[:8]), dev),
        "mps_batch64_ms_per_crop": timed(lambda: encode(imgs), dev) / 64,
        "note": "includes HF processor preprocessing; jpg decode excluded",
    }


def inhard_crop_latency(n_segments=5, seg_dur=2.0):
    """Decode overhead view, localize glove, save K jpegs — per segment."""
    info = inhard_rgb.ffprobe(INHARD_VIDEO)
    crop = inhard_rgb.view_crop(int(info["width"]), int(info["height"]), "overhead")
    times = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_segments):
            t0 = 60.0 + i * 45.0
            t_start = time.perf_counter()
            frames = inhard_rgb.decode_view_segment(INHARD_VIDEO, crop, t0, t0 + seg_dur)
            ids = np.linspace(0, len(frames) - 1, num=min(K, len(frames)), dtype=int)
            for j, fid in enumerate(ids):
                c = inhard_rgb.glove_center(frames, int(fid)) or inhard_rgb.HAND_FALLBACK
                patch = inhard_rgb.square_crop(frames[int(fid)], *c)
                Image.fromarray(patch).save(Path(tmp) / f"s{i}_f{j}.jpg", quality=85)
            times.append((time.perf_counter() - t_start) * 1e3)
    return {"ms_per_segment": statistics.median(times),
            "n_segments": n_segments, "segment_seconds": seg_dur,
            "note": "ffmpeg seek+decode dominates; local mp4, overhead view only"}


def ikea_crop_latency(n_segments=5, seg_frames=60):
    """ffmpeg frame select + wrist crop + K jpegs — per segment."""
    pose = np.load(IKEA_POSE)
    times = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_segments):
            # fresh subdir per segment: extract_frames globs fixed b*_*.jpg
            # patterns and would pick up the previous segment's files
            seg_tmp = Path(tmp) / f"seg{i}"
            seg_tmp.mkdir()
            start = 200 + i * 400
            end = start + seg_frames
            t_start = time.perf_counter()
            ids = ikea_rgb.sample_frame_ids(start, end, K)
            frames = ikea_rgb.extract_frames(IKEA_VIDEO, ids, seg_tmp)
            seg_center, _ = ikea_rgb.segment_wrist_center(pose, start, end)
            for j, fid in enumerate(ids):
                src = frames.get(int(fid))
                if src is None:
                    continue
                img = Image.open(src)
                box = ikea_rgb.crop_box(pose, int(fid), seg_center)
                patch = img.crop(box).resize((ikea_rgb.CROP_OUT, ikea_rgb.CROP_OUT),
                                             Image.BILINEAR)
                patch.save(Path(tmp) / f"s{i}_f{j}.jpg", quality=85)
            times.append((time.perf_counter() - t_start) * 1e3)
    return {"ms_per_segment": statistics.median(times),
            "n_segments": n_segments, "segment_frames": seg_frames,
            "note": "ffmpeg select-filter decode dominates; local avi"}


def main():
    for p in (INHARD_VIDEO, IKEA_VIDEO, IKEA_POSE):
        if not p.exists():
            raise SystemExit(f"missing input for latency measurement: {p}")
    result = {"conditions": "M3 Max, MPS unless named cpu; medians over reps",
              "k_crops": K}
    print("classifier ...")
    result["classifier"] = classifier_latency()
    print("embedding ...")
    result["embedding"] = embedding_latency()
    print("inhard crop extraction ...")
    result["crop_extraction"] = {"inhard_P06_R01": inhard_crop_latency()}
    print("ikea crop extraction ...")
    result["crop_extraction"]["ikea_local_scan"] = ikea_crop_latency()

    e2e = {}
    for name in DATASETS:
        crop_ms = result["crop_extraction"][
            "inhard_P06_R01" if name.startswith("inhard") else "ikea_local_scan"
        ]["ms_per_segment"]
        emb_ms = result["embedding"]["mps_batch8_ms_per_segment"]
        cls_ms = result["classifier"][name]["mps_batch1_ms_per_clip"]
        e2e[name] = {
            "crop_ms": crop_ms, "embed_ms": emb_ms, "classify_ms": cls_ms,
            "total_ms_per_segment": crop_ms + emb_ms + cls_ms,
            "note": "sum of stage medians, batch-1 streaming shape",
        }
    result["end_to_end_stream"] = e2e

    out = Path("outputs/phase8")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out / "latency.json", "w"), indent=2)
    print(json.dumps(result, indent=2))
    print("wrote", out / "latency.json")


if __name__ == "__main__":
    main()
