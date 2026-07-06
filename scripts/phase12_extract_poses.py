"""Phase 12 E2 pose worker: re-estimate IKEA 2D poses with ViTPose
(docs/post_phase8_execution_plan.md Step E).

Cache contract (pre-registered so E3 is a clean pose-only isolation control):
  - output data/ikea_asm/pose_dev3_vitpose/<scan>.npy has the SAME shape as
    the old Keypoint-RCNN cache: (frames, 17, 3) float32 COCO-17 x, y, score.
  - person selection is inherited from the old cache: the ViTPose person box
    per frame is the old pose's present-joint bbox + 25% margin; frames whose
    old row is empty stay empty. Coverage and person identity are constant —
    only keypoint quality changes.
  - only frames inside labeled (non-NA/other) segments (padded ±2, merged)
    are estimated; other frames are never read by har.ikea_prepare.
  - ViTPose scores are stored ×20 so har.ikea_prepare.normalize_clip's
    clip(score/20, 0, 1) recovers the raw [0, 1] confidence.

Videos are deleted after a scan's cache is written ONLY if the fetcher's
`.phase12_fetched` marker is present (pre-existing local scans are kept).
Resumable at scan granularity (atomic tmp -> rename). With --wait, idles for
scans whose video has not been fetched yet instead of skipping them.

Usage:
  PYTHONPATH=src:scripts caffeinate -i .venv/bin/python \
      scripts/phase12_extract_poses.py [--wait] [--limit N]
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from har.train import get_device

SEGMENTS = Path("data/ikea_asm/action_annotations/gt_segments.json")
VIDEO_DIR = Path("data/ikea_asm/rgb_dev3")
OLD_POSE_DIR = Path("data/ikea_asm/pose_dev3")
NEW_POSE_DIR = Path("data/ikea_asm/pose_dev3_vitpose")
MODEL_ID = "usyd-community/vitpose-base-simple"
BOX_MARGIN = 0.25
PAD = 2
BATCH = 16
SCORE_SCALE = 20.0  # inverse of normalize_clip's /20


def person_box(joints, w, h):
    pres = joints[:, 2] > 0
    if not pres.any():
        return None
    xs, ys = joints[pres, 0], joints[pres, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = (x1 - x0) * BOX_MARGIN, (y1 - y0) * BOX_MARGIN
    return [float(max(0.0, x0 - mx)), float(max(0.0, y0 - my)),
            float(min(w, x1 + mx) - max(0.0, x0 - mx)),
            float(min(h, y1 + my) - max(0.0, y0 - my))]


def segment_frames(entry):
    """Sorted array of frame ids inside labeled segments (padded, merged)."""
    ivals = sorted((max(0, int(s) - PAD), int(e) + PAD)
                   for ann in entry["annotation"]
                   if ann["label"] not in ("NA", "other")
                   for s, e in [ann["segment"]])
    out = []
    for s, e in ivals:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return np.concatenate([np.arange(s, e + 1) for s, e in out]) if out else np.zeros(0, np.int64)


def video_geometry(video):
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "json", str(video)],
        capture_output=True, check=True).stdout)["streams"][0]
    return int(probe["width"]), int(probe["height"])


def decode_frames(video, w, h):
    """Yield (frame_id, HxWx3 uint8) for every frame, sequentially."""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    fid = 0
    try:
        while True:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            yield fid, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            fid += 1
    finally:
        proc.stdout.close()
        proc.wait()


def process_scan(scan, entry, model, processor, device):
    from PIL import Image

    video = VIDEO_DIR / scan / "scan_video.avi"
    old = np.load(OLD_POSE_DIR / (scan.replace("/", "__") + ".npy"))
    want = set(int(f) for f in segment_frames(entry) if f < len(old))
    new = np.zeros_like(old, dtype=np.float32)
    w, h = video_geometry(video)

    batch_imgs, batch_boxes, batch_ids = [], [], []

    def flush():
        if not batch_imgs:
            return
        inputs = processor(batch_imgs, boxes=batch_boxes, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        for fid, res in zip(batch_ids, processor.post_process_pose_estimation(outputs, boxes=batch_boxes)):
            new[fid, :, :2] = res[0]["keypoints"].cpu().numpy()
            new[fid, :, 2] = res[0]["scores"].cpu().numpy() * SCORE_SCALE
        batch_imgs.clear(), batch_boxes.clear(), batch_ids.clear()

    n_est = 0
    for fid, frame in decode_frames(video, w, h):
        if fid not in want:
            continue
        box = person_box(old[fid], w, h)
        if box is None:
            continue  # inherit empty frames from the old cache
        batch_imgs.append(Image.fromarray(frame))
        batch_boxes.append([box])
        batch_ids.append(fid)
        n_est += 1
        if len(batch_imgs) >= BATCH:
            flush()
    flush()

    NEW_POSE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = NEW_POSE_DIR / (scan.replace("/", "__") + ".npy.tmp.npy")
    np.save(tmp, new)
    tmp.rename(NEW_POSE_DIR / (scan.replace("/", "__") + ".npy"))
    json.dump({"frames": int(len(old)), "estimated": int(n_est),
               "segment_frames": int(len(want)), "model": MODEL_ID,
               "score_scale": SCORE_SCALE, "box_margin": BOX_MARGIN},
              open(NEW_POSE_DIR / (scan.replace("/", "__") + ".stats.json"), "w"), indent=2)
    return n_est


def main():
    from transformers import AutoProcessor, VitPoseForPoseEstimation

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wait", action="store_true",
                    help="wait for missing videos (fetcher still running)")
    ap.add_argument("--local-zip", default=None,
                    help="path to a locally downloaded ikea_asm_dataset_RGB_top.zip; "
                         "AVIs are streamed from it instead of Drive fetches")
    args = ap.parse_args()

    local_zip = None
    if args.local_zip:
        import zipfile
        local_zip = zipfile.ZipFile(args.local_zip)
        from fetch_ikea_rgb import scan_to_name

    db = json.load(open(SEGMENTS))["database"]
    scans = sorted(db)
    if args.limit:
        scans = scans[: args.limit]

    device = get_device()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = VitPoseForPoseEstimation.from_pretrained(MODEL_ID).eval().to(device)

    done = skipped = missing = 0
    for i, scan in enumerate(scans, 1):
        out = NEW_POSE_DIR / (scan.replace("/", "__") + ".npy")
        if out.exists():
            skipped += 1
            continue
        video = VIDEO_DIR / scan / "scan_video.avi"
        if not video.exists() and local_zip is not None:
            video.parent.mkdir(parents=True, exist_ok=True)
            with local_zip.open(scan_to_name(scan)) as src, open(video, "wb") as out:
                while chunk := src.read(1 << 24):
                    out.write(chunk)
            (video.parent / ".phase12_fetched").touch()  # safe to delete after use
        while not video.exists():
            if not args.wait:
                break
            time.sleep(120)
        if not video.exists():
            missing += 1
            print(f"[{i}/{len(scans)}] {scan}: video not fetched yet, skipping", flush=True)
            continue
        t0 = time.time()
        n = process_scan(scan, db[scan], model, processor, device)
        marker = video.parent / ".phase12_fetched"
        if marker.exists():
            video.unlink()
            marker.unlink()
        done += 1
        print(f"[{i}/{len(scans)}] {scan}: {n} frames estimated in "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"POSE WORKER DONE: {done} scans, {skipped} already done, {missing} missing",
          flush=True)


if __name__ == "__main__":
    main()
