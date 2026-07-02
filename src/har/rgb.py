"""InHARD RGB mosaic tools (Phase 2 legibility go/no-go).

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
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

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

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
