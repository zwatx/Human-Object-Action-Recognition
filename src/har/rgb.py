"""InHARD RGB mosaic tools (Phase 2 legibility go/no-go, Phase 3 hand crops).

The Online RGB files are a 3-view mosaic in a 2x2 grid:
top-left = overhead, top-right = left-45, bottom-right = right-45
(bottom-left quadrant is unused). View positions are configurable in
case a recording deviates; verify with `probe` before trusting crops.

Usage:
  python -m har.rgb probe --video data/InHARD/Online/RGB/P06_R01.mp4
  python -m har.rgb crop-views --video ...P06_R01.mp4 --out outputs/phase2/views
  python -m har.rgb action-frames --video ...P06_R01.mp4 \
      --csv data/InHARD/Online/InHARD.csv --recording P06_R01 \
      --meta-filter subsystem component measuring \
      --out outputs/phase2/action_frames
  python -m har.rgb hand-crops --video ...P06_R01.mp4 \
      --csv data/InHARD/Online/InHARD.csv --recording P06_R01 \
      --out data/rgb_crops
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

# Quadrant of each view in the 2x2 mosaic: (col, row) in {0,1}.
VIEWS = {
    "overhead": (0, 0),
    "left45": (1, 0),
    "right45": (1, 1),
}


def ffprobe(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    stream["fps"] = float(num) / float(den)
    return stream


def view_crop(width, height, view):
    col, row = VIEWS[view]
    w, h = width // 2, height // 2
    return w, h, col * w, row * h


def extract_frame(video, t_sec, out_png, crop=None):
    """Extract one frame at t_sec; crop is (w, h, x, y) or None for full mosaic."""
    filters = [f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}"] if crop else []
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t_sec:.3f}", "-i", str(video),
           "-frames:v", "1"]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += [str(out_png)]
    subprocess.run(cmd, check=True, capture_output=True)


def cmd_probe(args):
    info = ffprobe(args.video)
    print(json.dumps(info, indent=2))
    w, h = int(info["width"]), int(info["height"])
    for view in VIEWS:
        print(view, "crop:", view_crop(w, h, view))


def cmd_crop_views(args):
    """Split the mosaic into one video per view (native resolution, no re-scale)."""
    info = ffprobe(args.video)
    w, h = int(info["width"]), int(info["height"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    for view in VIEWS:
        cw, ch, cx, cy = view_crop(w, h, view)
        out = out_dir / f"{stem}_{view}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(args.video),
             "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
             "-c:v", "libx264", "-crf", str(args.crf), "-an", str(out)],
            check=True)
        print("wrote", out)


def load_segments(csv_path, recording, meta_filter):
    segments = []
    for row in csv.DictReader(open(csv_path)):
        if row["File"] != recording:
            continue
        meta = row["Meta_action_label"]
        if meta_filter and not any(k.lower() in meta.lower() for k in meta_filter):
            continue
        segments.append({
            "meta": meta,
            "action": row["Action_label"],
            "start": float(row["Action_start_rgb_sec"]),
            "end": float(row["Action_end_rgb_sec"]),
        })
    return segments


def cmd_action_frames(args):
    """Per matching segment, save native-resolution view crops at set fractions."""
    info = ffprobe(args.video)
    w, h = int(info["width"]), int(info["height"])
    segments = load_segments(args.csv, args.recording, args.meta_filter)
    print(f"{len(segments)} matching segments")
    out_root = Path(args.out)
    index = []
    for i, seg in enumerate(segments):
        label_dir = out_root / seg["meta"].replace(" ", "_")
        label_dir.mkdir(parents=True, exist_ok=True)
        for frac in args.fractions:
            t = seg["start"] + frac * (seg["end"] - seg["start"])
            for view in args.views:
                crop = view_crop(w, h, view)
                name = f"{args.recording}_seg{i:03d}_{t:07.2f}s_f{int(frac*100):02d}_{view}.png"
                extract_frame(args.video, t, label_dir / name, crop)
        index.append({**seg, "index": i})
    (out_root / "segments.json").write_text(json.dumps(index, indent=2))
    print("wrote", out_root)


# --- Phase 3: overhead hand crops -------------------------------------------
# Glove localization validated on P06_R01 (outputs/phase3/dev/crops_v3):
# gloves are the dark, *moving* blobs on the table; static dark clutter
# (parts bins, rail clamps, tablet bezel) is rejected by motion gating and
# head/torso blobs by the distance-from-body weight. 99% per-frame detection.

HAND_ROI = (60, 50, 625, 310)  # x0, y0, x1, y1 work-zone in the overhead view
HAND_FALLBACK = (390, 200)  # work-zone center when a segment has no detection
CROP_SIDE = 176
CROP_FPS = 6.0  # decode rate inside a segment


def decode_view_segment(video, crop, t0, t1, fps=CROP_FPS):
    """Decode one view between t0 and t1 -> (N, ch, cw, 3) uint8."""
    cw, ch, cx, cy = crop
    dur = max(t1 - t0, 0.5)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video), "-vf", f"crop={cw}:{ch}:{cx}:{cy},fps={fps}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    n = len(raw) // (cw * ch * 3)
    return np.frombuffer(raw, np.uint8, count=n * cw * ch * 3).reshape(n, ch, cw, 3)


def glove_center(frames, i):
    """Glove center (cx, cy) in frame i via dark-blob x motion, or None."""
    from scipy import ndimage

    h, w = frames.shape[1:3]
    f = frames[i].astype(np.int16)
    motion = np.zeros(f.shape[:2], np.float32)
    for j in (max(0, i - 2), min(len(frames) - 1, i + 2)):
        if j != i:
            motion = np.maximum(motion, np.abs(f - frames[j].astype(np.int16)).max(-1))
    motion = ndimage.grey_dilation(motion, size=9)
    x0, y0, x1, y1 = HAND_ROI
    roi = np.zeros((h, w), bool)
    roi[y0:y1, x0:x1] = True
    dark = (f.max(-1) < 85) & roi & (motion > 25)
    lab, n = ndimage.label(dark)
    cands = []
    for c in range(1, n + 1):
        m = lab == c
        area = int(m.sum())
        if area < 60 or area > 3000:
            continue
        cy, cx = ndimage.center_of_mass(m)
        d_body = ((cx - w / 2) ** 2 + (cy - h) ** 2) ** 0.5 / h
        cands.append((area * float(motion[m].mean()) * min(d_body, 1.0), cx, cy))
    cands.sort(reverse=True)
    if not cands:
        return None
    top = cands[:2]
    if len(top) == 2 and np.hypot(top[0][1] - top[1][1], top[0][2] - top[1][2]) < 130:
        return ((top[0][1] + top[1][1]) / 2, (top[0][2] + top[1][2]) / 2)
    return (top[0][1], top[0][2])


def causal_glove_center(prefix_frames):
    """Locate the hand at the end of an explicitly past-only frame prefix."""

    if len(prefix_frames) < 3:
        return None
    return glove_center(prefix_frames, len(prefix_frames) - 1)


def clamp_square_center(frame, cx, cy, side=CROP_SIDE):
    """Return the center actually used by :func:`square_crop`."""

    h, w = frame.shape[:2]
    if side < 1 or side > min(h, w):
        raise ValueError("square crop side must fit inside the frame")
    return (
        float(int(min(max(cx, side / 2), w - side / 2))),
        float(int(min(max(cy, side / 2), h - side / 2))),
    )


def square_crop(frame, cx, cy, side=CROP_SIDE):
    cx, cy = clamp_square_center(frame, cx, cy, side)
    cx, cy = int(cx), int(cy)
    return frame[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2]


def cmd_hand_crops(args):
    """Save K overhead hand crops per annotated segment of one recording.

    Output: <out>/<recording>/row<csv_row>_f<j>.jpg for every InHARD.csv row of
    the recording (row = 0-based CSV data-row index, the cross-modality key),
    plus index.json with detection stats and a qc_sheet.jpg for spot checks.
    """
    from PIL import Image

    import pandas as pd

    info = ffprobe(args.video)
    crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
    df = pd.read_csv(args.csv)
    rows = df[df["File"] == args.recording]
    out_dir = Path(args.out) / args.recording
    out_dir.mkdir(parents=True, exist_ok=True)
    index, qc_tiles = [], []
    for csv_row, row in rows.iterrows():
        t0, t1 = float(row["Action_start_rgb_sec"]), float(row["Action_end_rgb_sec"])
        frames = decode_view_segment(args.video, crop, t0 - 0.3, t1 + 0.3)
        if len(frames) < 3:
            index.append({"row": int(csv_row), "n_ok": 0, "n_frames": 0})
            continue
        idx = np.linspace(1, len(frames) - 2, args.k).round().astype(int)
        centers = [glove_center(frames, i) for i in idx]
        ok = [c for c in centers if c]
        med = (
            (float(np.median([c[0] for c in ok])), float(np.median([c[1] for c in ok])))
            if ok
            else HAND_FALLBACK
        )
        for j, (i, c) in enumerate(zip(idx, centers)):
            tile = square_crop(frames[i], *(c or med))
            Image.fromarray(tile).save(out_dir / f"row{csv_row:05d}_f{j}.jpg", quality=88)
            if j == args.k // 2 and len(qc_tiles) < 48:
                qc_tiles.append(tile)
        index.append(
            {"row": int(csv_row), "meta": row["Meta_action_label"],
             "action": row["Action_label"], "n_ok": len(ok), "n_frames": int(args.k)}
        )
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    if qc_tiles:
        cols = 8
        rows_n = (len(qc_tiles) + cols - 1) // cols
        pad = rows_n * cols - len(qc_tiles)
        qc_tiles += [np.zeros_like(qc_tiles[0])] * pad
        grid = np.concatenate(
            [np.concatenate(qc_tiles[r * cols : (r + 1) * cols], axis=1) for r in range(rows_n)],
            axis=0,
        )
        Image.fromarray(grid).save(out_dir / "qc_sheet.jpg", quality=85)
    n_ok = sum(e["n_ok"] for e in index)
    n_tot = sum(e["n_frames"] for e in index)
    print(f"{args.recording}: {len(index)} segments, "
          f"detection {n_ok}/{n_tot} ({100 * n_ok / max(n_tot, 1):.0f}%) -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.add_argument("--video", required=True)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("crop-views")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--crf", type=int, default=18)
    p.set_defaults(func=cmd_crop_views)

    p = sub.add_parser("action-frames")
    p.add_argument("--video", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--recording", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--meta-filter", nargs="*", default=[])
    p.add_argument("--fractions", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    p.add_argument("--views", nargs="*", default=list(VIEWS))
    p.set_defaults(func=cmd_action_frames)

    p = sub.add_parser("hand-crops")
    p.add_argument("--video", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--recording", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8, help="crops per segment")
    p.set_defaults(func=cmd_hand_crops)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
