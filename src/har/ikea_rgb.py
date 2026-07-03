"""Wrist-region crops from IKEA ASM top-view videos (Phase 4).

For every non-NA/other segment of a scan, samples K frames, crops a square
around the assembler's wrists (from the cached Keypoint R-CNN pose, joints
9/10), and writes crops in the layout `har.embed extract` consumes:

  <out>/<scan_key with '/'->'__'>/row%05d_f%d.jpg   (+ index.json, qc_sheet.jpg)

The row key is the global segment index over sorted(database) scans and
their full annotation lists (including NA/other), matching har.ikea_prepare.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

L_WRIST, R_WRIST = 9, 10
CONF_MIN = 4.0  # raw keypoint-rcnn score; ~0.2 after the /20 normalization
CROP_BASE = 480  # px at 1920x1080; ~ the Phase 3 176px at 640x360 relative size
CROP_OUT = 224
FRAME_W, FRAME_H = 1920, 1080


def segment_rows(database):
    """Yield (scan_key, row, label, start, end) exactly as har.ikea_prepare counts rows."""
    row = 0
    for scan_key in sorted(database):
        for ann in database[scan_key]["annotation"]:
            start, end = ann["segment"]
            yield scan_key, row, ann["label"], int(start), int(end)
            row += 1


def sample_frame_ids(start, end, k):
    return np.rint(np.linspace(start, end, num=k)).astype(int)


def extract_frames(video, frame_ids, tmpdir, batch=64):
    """Decode the needed frames; return {frame_id: path}.

    ffmpeg's expression parser fails past ~100 eq() terms ("Cannot allocate
    memory"), so the select runs in batches of `batch` ids per pass.
    """
    wanted = sorted(set(int(f) for f in frame_ids))
    out = {}
    for b in range(0, len(wanted), batch):
        ids = wanted[b : b + batch]
        expr = "+".join(f"eq(n\\,{f})" for f in ids)
        out_pattern = str(Path(tmpdir) / f"b{b:06d}_%05d.jpg")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video),
             "-vf", f"select='{expr}'", "-vsync", "0", "-q:v", "2", out_pattern],
            check=True)
        files = sorted(Path(tmpdir).glob(f"b{b:06d}_*.jpg"))
        # select preserves input order, so outputs map onto the sorted ids;
        # a truncated video yields fewer files and the tail ids stay unmapped
        out.update(zip(ids, files))
    return out


def crop_box(pose, frame_id, seg_center):
    """Square crop around confident wrists; fall back to the segment median."""
    center, size = seg_center, CROP_BASE
    if frame_id < len(pose):
        wrists = pose[frame_id, [L_WRIST, R_WRIST]]
        ok = wrists[:, 2] >= CONF_MIN
        if ok.any():
            pts = wrists[ok, :2]
            center = pts.mean(axis=0)
            if ok.all():
                size = max(CROP_BASE, 1.6 * float(np.linalg.norm(pts[0] - pts[1])))
    size = int(min(size, FRAME_H))
    x = int(np.clip(center[0] - size / 2, 0, FRAME_W - size))
    y = int(np.clip(center[1] - size / 2, 0, FRAME_H - size))
    return x, y, x + size, y + size


def segment_wrist_center(pose, start, end):
    frames = pose[start:min(end + 1, len(pose))]
    if not len(frames):
        return np.array([FRAME_W / 2, FRAME_H / 2], np.float32), False
    wrists = frames[:, [L_WRIST, R_WRIST]]
    ok = wrists[:, :, 2] >= CONF_MIN
    if not ok.any():
        return np.array([FRAME_W / 2, FRAME_H / 2], np.float32), False
    return wrists[:, :, :2][ok].reshape(-1, 2).astype(np.float32).mean(axis=0), True


def crop_scan(scan_key, video, pose, segments, out_root, k=8):
    """segments: list of (row, label, start, end) for this scan, non-NA/other only."""
    out_dir = Path(out_root) / scan_key.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = np.concatenate([sample_frame_ids(s, e, k) for _, _, s, e in segments])
    stats = {"segments": len(segments), "crops": 0, "wrist_detected": 0, "fallback_center": 0}
    qc = []
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(video, all_ids, tmp)
        for row, label, start, end in segments:
            seg_center, seg_ok = segment_wrist_center(pose, start, end)
            if not seg_ok:
                stats["fallback_center"] += 1
            for j, fid in enumerate(sample_frame_ids(start, end, k)):
                src = frames.get(int(fid))
                if src is None:
                    continue
                img = Image.open(src)
                box = crop_box(pose, int(fid), seg_center)
                crop = img.crop(box).resize((CROP_OUT, CROP_OUT), Image.BILINEAR)
                crop.save(out_dir / f"row{row:05d}_f{j}.jpg", quality=85)
                stats["crops"] += 1
                if j == 0:
                    qc.append((crop, label))
            wrists = pose[start:min(end + 1, len(pose)), [L_WRIST, R_WRIST], 2]
            if len(wrists) and (wrists >= CONF_MIN).any(axis=1).mean() > 0.5:
                stats["wrist_detected"] += 1
    save_qc_sheet(qc, out_dir / "qc_sheet.jpg")
    json.dump(stats, open(out_dir / "index.json", "w"), indent=2)
    return stats


def save_qc_sheet(qc, path, cols=6, cell=160):
    if not qc:
        return
    from PIL import ImageDraw
    rows = (len(qc) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (crop, label) in enumerate(qc):
        x, y = (i % cols) * cell, (i // cols) * cell
        sheet.paste(crop.resize((cell, cell), Image.BILINEAR), (x, y))
        draw.text((x + 3, y + 3), label[:24], fill="yellow")
    sheet.save(path, quality=80)
