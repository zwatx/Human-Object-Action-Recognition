"""InHARD RGB mosaic tools (Phase 2 legibility go/no-go).

The Online RGB files are a 3-view mosaic in a 2x2 grid:
top-left = overhead, top-right = left-45, bottom-right = right-45
(bottom-left quadrant is unused).

Usage:
  python -m har.rgb probe --video data/InHARD/Online/RGB/P06_R01.mp4
  python -m har.rgb crop-views --video ...P06_R01.mp4 --out outputs/phase2/views
"""

import argparse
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

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
