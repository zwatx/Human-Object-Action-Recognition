"""Phase 12 E1 feasibility spike: ViTPose vs cached Keypoint-RCNN poses on the
one local IKEA scan (docs/post_phase8_execution_plan.md Step E).

Person boxes are derived from the OLD pose cache (joint bbox + margin), the
same policy the full E2 re-extraction will use, so person selection and frame
coverage are held constant and only keypoint quality changes.

Outputs (outputs/phase12/):
  spike.json           — confidence stats, old-vs-new joint deltas, ms/frame
  overlay_f<id>.jpg    — old (red) vs new (green) skeletons on sample frames

Usage: PYTHONPATH=src .venv/bin/python scripts/phase12_pose_spike.py
"""

import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from har import ikea_rgb
from har.train import get_device

SCAN = "Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48"
VIDEO = Path("data/ikea_asm/rgb_dev3") / SCAN / "scan_video.avi"
POSE = Path("data/ikea_asm/pose_dev3") / (SCAN.replace("/", "__") + ".npy")
MODEL_ID = "usyd-community/vitpose-base-simple"
N_FRAMES = 48          # frames spread across the scan
N_OVERLAYS = 6
BOX_MARGIN = 0.25      # fraction of bbox size added on each side
COCO_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
              (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def person_box(joints, w, h):
    """xywh box from present joints + margin; None if no joints present."""
    pres = joints[:, 2] > 0
    if not pres.any():
        return None
    xs, ys = joints[pres, 0], joints[pres, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = (x1 - x0) * BOX_MARGIN, (y1 - y0) * BOX_MARGIN
    x0, y0 = max(0.0, x0 - mx), max(0.0, y0 - my)
    x1, y1 = min(float(w), x1 + mx), min(float(h), y1 + my)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def draw_pose(draw, joints, color):
    for a, b in COCO_EDGES:
        if joints[a, 2] > 0 and joints[b, 2] > 0:
            draw.line([tuple(joints[a, :2]), tuple(joints[b, :2])], fill=color, width=2)
    for j in joints:
        if j[2] > 0:
            draw.ellipse([j[0] - 3, j[1] - 3, j[0] + 3, j[1] + 3], outline=color, width=2)


def main():
    from transformers import AutoProcessor, VitPoseForPoseEstimation

    for p in (VIDEO, POSE):
        if not p.exists():
            raise SystemExit(f"missing local input: {p}")
    out_dir = Path("outputs/phase12")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    old = np.load(POSE)  # (frames, 17, 3) x,y,score(raw RCNN)
    valid = np.flatnonzero((old[:, :, 2] > 0).any(axis=1))
    frame_ids = valid[np.linspace(0, len(valid) - 1, N_FRAMES, dtype=int)]

    with tempfile.TemporaryDirectory() as tmp:
        frames = ikea_rgb.extract_frames(VIDEO, [int(i) for i in frame_ids], Path(tmp))
        images, boxes, ids = [], [], []
        for fid in frame_ids:
            src = frames.get(int(fid))
            if src is None:
                continue
            img = Image.open(src).convert("RGB")
            box = person_box(old[int(fid)], img.width, img.height)
            if box is None:
                continue
            images.append(img)
            boxes.append([box])
            ids.append(int(fid))

        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = VitPoseForPoseEstimation.from_pretrained(MODEL_ID).eval().to(device)

        def run(imgs, bxs):
            inputs = processor(imgs, boxes=bxs, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            return processor.post_process_pose_estimation(outputs, boxes=bxs)

        # latency: batch-1 median over 10 frames (after warmup)
        run(images[:2], boxes[:2])
        if device.type == "mps":
            torch.mps.synchronize()
        times = []
        for i in range(10):
            t0 = time.perf_counter()
            run(images[i : i + 1], boxes[i : i + 1])
            if device.type == "mps":
                torch.mps.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)

        results = []
        for i in range(0, len(images), 8):
            results.extend(run(images[i : i + 8], boxes[i : i + 8]))

    new = np.zeros((len(ids), 17, 3), dtype=np.float32)
    for i, res in enumerate(results):
        kp = res[0]["keypoints"].cpu().numpy()
        sc = res[0]["scores"].cpu().numpy()
        new[i, :, :2], new[i, :, 2] = kp, sc

    old_sel = old[ids].astype(np.float32)
    both = (old_sel[:, :, 2] > 0) & (new[:, :, 2] > 0.3)
    deltas = np.linalg.norm(old_sel[:, :, :2] - new[:, :, :2], axis=2)[both]
    wrists = np.zeros_like(both)
    wrists[:, [9, 10]] = True
    wrist_deltas = np.linalg.norm(old_sel[:, :, :2] - new[:, :, :2], axis=2)[both & wrists]

    for k, fid in enumerate(ids[:: max(1, len(ids) // N_OVERLAYS)][:N_OVERLAYS]):
        i = ids.index(fid)
        img = images[i].copy()
        d = ImageDraw.Draw(img)
        draw_pose(d, old_sel[i], (255, 60, 60))
        draw_pose(d, np.where(new[i, :, 2:] > 0.3, new[i], 0), (60, 220, 60))
        img.save(out_dir / f"overlay_f{fid}.jpg", quality=88)

    spike = {
        "model": MODEL_ID,
        "scan": SCAN,
        "n_frames": len(ids),
        "vitpose_ms_per_frame_batch1_median": statistics.median(times),
        "new_score_stats": {
            "mean": float(new[:, :, 2].mean()),
            "frac_joints_above_0.5": float((new[:, :, 2] > 0.5).mean()),
        },
        "old_score_stats": {
            "mean_raw": float(old_sel[:, :, 2].mean()),
            "frac_present": float((old_sel[:, :, 2] > 0).mean()),
        },
        "old_new_pixel_delta": {
            "median": float(np.median(deltas)),
            "p90": float(np.percentile(deltas, 90)),
            "wrist_median": float(np.median(wrist_deltas)),
            "wrist_p90": float(np.percentile(wrist_deltas, 90)),
        },
        "note": "deltas measure disagreement, not error; overlays adjudicate "
                "which estimator is right where they disagree",
    }
    json.dump(spike, open(out_dir / "spike.json", "w"), indent=2)
    print(json.dumps(spike, indent=2))


if __name__ == "__main__":
    main()
