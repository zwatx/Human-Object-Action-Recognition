"""Phase 12 E2 fetcher: download every IKEA scan AVI needed for ViTPose
re-extraction (docs/post_phase8_execution_plan.md Step E), network-only, so it
can run while training sweeps occupy the GPU.

Skips scans whose new pose cache already exists and videos already on disk.
Videos this script downloads get a `.phase12_fetched` marker next to them;
the pose worker (phase12_extract_poses.py) deletes ONLY marked videos, so
pre-existing local scans are never removed. Stops fetching while free disk is
below --min-free-gb; sleeps and resumes on Drive quota exhaustion.

Usage:
  .venv/bin/python scripts/phase12_fetch_scans.py            # all scans
  .venv/bin/python scripts/phase12_fetch_scans.py --limit 20
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from fetch_ikea_rgb import QuotaExceeded, fetch_avi, load_index, scan_to_name

SEGMENTS = Path("data/ikea_asm/action_annotations/gt_segments.json")
VIDEO_DIR = Path("data/ikea_asm/rgb_dev3")
NEW_POSE_DIR = Path("data/ikea_asm/pose_dev3_vitpose")
QUOTA_SLEEP_S = 2 * 3600


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    args = ap.parse_args()

    scans = sorted(json.load(open(SEGMENTS))["database"])
    if args.limit:
        scans = scans[: args.limit]
    index = load_index()

    fetched = skipped = 0
    for i, scan in enumerate(scans, 1):
        video = VIDEO_DIR / scan / "scan_video.avi"
        new_pose = NEW_POSE_DIR / (scan.replace("/", "__") + ".npy")
        if new_pose.exists() or video.exists():
            skipped += 1
            continue
        while shutil.disk_usage(".").free < args.min_free_gb * 2**30:
            print(f"free disk below {args.min_free_gb} GB; waiting for the pose "
                  "worker to drain", flush=True)
            time.sleep(600)
        while True:
            try:
                n = fetch_avi(index[scan_to_name(scan)], video)
                (video.parent / ".phase12_fetched").touch()
                fetched += 1
                print(f"[{i}/{len(scans)}] fetched {scan} ({n / 2**20:.0f} MiB)", flush=True)
                break
            except QuotaExceeded:
                print(f"[{i}/{len(scans)}] quota exceeded; sleeping "
                      f"{QUOTA_SLEEP_S / 3600:.0f} h", flush=True)
                time.sleep(QUOTA_SLEEP_S)
    print(f"FETCH DONE: {fetched} fetched, {skipped} already present/processed", flush=True)


if __name__ == "__main__":
    main()
