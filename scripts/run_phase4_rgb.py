"""Phase 4 RGB pipeline: fetch each IKEA ASM top-view AVI, extract wrist
crops, delete the video. Never holds more than one scan's AVI (~0.5 GB max).

Usage:
  PYTHONPATH=src caffeinate -i .venv/bin/python scripts/run_phase4_rgb.py
  PYTHONPATH=src .venv/bin/python scripts/run_phase4_rgb.py --scans <key> [...]
  PYTHONPATH=src .venv/bin/python scripts/run_phase4_rgb.py --local-zip ~/Downloads/ikea_asm_dataset_RGB_top.zip
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from har.ikea_rgb import crop_scan, segment_rows  # noqa: E402
from fetch_ikea_rgb import QuotaExceeded, fetch_avi, load_index, scan_to_name  # noqa: E402

SEGMENTS = "data/ikea_asm/action_annotations/gt_segments.json"
POSE_CACHE = Path("data/ikea_asm/pose_dev3")
CROPS = Path("data/ikea_asm/rgb_crops")
VIDEO_TMP = Path("data/ikea_asm/rgb_dev3")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scans", nargs="*", help="subset of scan keys (default: all)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--keep-video", action="store_true")
    ap.add_argument("--local-zip", default=None,
                    help="path to a locally downloaded RGB zip; AVIs are read "
                         "from it directly instead of ranged HTTP fetches")
    args = ap.parse_args()

    local_zip = None
    if args.local_zip:
        import zipfile
        local_zip = zipfile.ZipFile(args.local_zip)

    database = json.load(open(SEGMENTS))["database"]
    by_scan = defaultdict(list)
    for scan_key, row, label, start, end in segment_rows(database):
        if label not in {"NA", "other"}:
            by_scan[scan_key].append((row, label, start, end))

    index = load_index()
    scans = args.scans or sorted(by_scan)
    done = skipped = 0
    failures = []
    totals = {"segments": 0, "crops": 0, "wrist_detected": 0, "fallback_center": 0}
    for i, scan_key in enumerate(scans, 1):
        out_dir = CROPS / scan_key.replace("/", "__")
        if (out_dir / "index.json").exists():
            skipped += 1
            continue
        try:
            video = VIDEO_TMP / scan_key / "scan_video.avi"
            if not video.exists() and local_zip is not None:
                video.parent.mkdir(parents=True, exist_ok=True)
                with local_zip.open(scan_to_name(scan_key)) as src, open(video, "wb") as out:
                    while chunk := src.read(1 << 24):
                        out.write(chunk)
            elif not video.exists():
                fetch_avi(index[scan_to_name(scan_key)], video)
            pose = np.load(POSE_CACHE / f"{scan_key.replace('/', '__')}.npy", mmap_mode="r")
            stats = crop_scan(scan_key, video, pose, by_scan[scan_key], CROPS, k=args.k)
        except QuotaExceeded as e:
            print(f"[{i}/{len(scans)}] {scan_key}: {e} — stopping; rerun when the quota resets",
                  flush=True)
            raise SystemExit(3)
        except Exception as e:
            failures.append(scan_key)
            print(f"[{i}/{len(scans)}] {scan_key}: FAILED ({e})", flush=True)
            continue
        for key in totals:
            totals[key] += stats[key]
        if not args.keep_video:
            video.unlink()
        done += 1
        print(f"[{i}/{len(scans)}] {scan_key}: {stats['crops']} crops, "
              f"{stats['wrist_detected']}/{stats['segments']} wrist-detected", flush=True)

    print(f"done: {done} scans processed, {skipped} already had crops")
    if failures:
        print(f"FAILED scans ({len(failures)}): {failures}")
    if totals["segments"]:
        print(f"totals: {totals['crops']} crops over {totals['segments']} segments, "
              f"wrist-detected {totals['wrist_detected']/totals['segments']:.1%}, "
              f"center-fallback {totals['fallback_center']/totals['segments']:.1%}")


if __name__ == "__main__":
    main()
