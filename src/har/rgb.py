"""InHARD RGB mosaic tools (Phase 2 legibility go/no-go)."""

import argparse
import json
import subprocess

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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.add_argument("--video", required=True)
    p.set_defaults(func=cmd_probe)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
