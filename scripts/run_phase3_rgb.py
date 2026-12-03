"""Phase 3 RGB pipeline driver: fetch -> hand-crop -> delete, per solid block.

Iterates over all S_TRAIN + S_VAL recordings, grouped by the 7z solid block
that holds each Online/RGB/<rec>.mp4. Per group it downloads the block prefix
once (recordings sharing a block cost one download), extracts the mp4s, runs
`har.rgb hand-crops` on each, then deletes the mp4s and resets the sparse
archive volumes so peak disk stays ~one block (~2-3 GB) + crops.

Resumable: recordings with an existing data/rgb_crops/<rec>/index.json are
skipped. The 33 MB of archive header/tail bytes are backed up locally once so
volume resets never re-download them.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/run_phase3_rgb.py [--only P06_R01 ...]
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_inhard_rgb import (  # noqa: E402
    ARCHIVE_DIR, HEADER_BYTES, HEADER_SHA256, HEADER_TAIL, LAST_VOL_SIZE, NUM_VOLS,
    TAIL_SHA256,
    assert_sparse_archive_owned, ensure_skeleton, fetch_pack_range, locate_target,
    vol_name, vol_size,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from har.prepare_data import S_TRAIN, S_VAL  # noqa: E402

CSV = "data/InHARD/Online/InHARD.csv"
RGB_DIR = Path("data/InHARD/Online/RGB")
CROPS_DIR = Path("data/rgb_crops")
HEADER_BAK = ARCHIVE_DIR / "header_v001.bak"
TAIL_BAK = ARCHIVE_DIR / "tail_v012.bak"
MIN_FREE_GB = 10


def free_gb():
    return shutil.disk_usage(".").free / 1e9


def backup_header_tail():
    """Save the real header/tail bytes so volume resets stay offline."""
    ensure_skeleton()
    if not HEADER_BAK.exists() or hashlib.sha256(HEADER_BAK.read_bytes()).hexdigest() != HEADER_SHA256:
        with open(ARCHIVE_DIR / vol_name(1), "rb") as f:
            HEADER_BAK.write_bytes(f.read(HEADER_BYTES))
    if not TAIL_BAK.exists() or hashlib.sha256(TAIL_BAK.read_bytes()).hexdigest() != TAIL_SHA256:
        with open(ARCHIVE_DIR / vol_name(NUM_VOLS), "rb") as f:
            f.seek(LAST_VOL_SIZE - HEADER_TAIL)
            TAIL_BAK.write_bytes(f.read(HEADER_TAIL))


def reset_volumes():
    """Recreate sparse volumes with header/tail restored from local backup."""
    assert_sparse_archive_owned()
    for i in range(1, NUM_VOLS + 1):
        p = ARCHIVE_DIR / vol_name(i)
        p.unlink(missing_ok=True)
        with open(p, "wb") as f:
            f.truncate(vol_size(i))
    with open(ARCHIVE_DIR / vol_name(1), "r+b") as f:
        f.write(HEADER_BAK.read_bytes())
    with open(ARCHIVE_DIR / vol_name(NUM_VOLS), "r+b") as f:
        f.seek(LAST_VOL_SIZE - HEADER_TAIL)
        f.write(TAIL_BAK.read_bytes())


def crop_recording(rec):
    subprocess.run(
        [sys.executable, "-m", "har.rgb", "hand-crops",
         "--video", str(RGB_DIR / f"{rec}.mp4"), "--csv", CSV,
         "--recording", rec, "--out", str(CROPS_DIR)],
        check=True, env={**os.environ, "PYTHONPATH": "src"},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these recordings (default: all 38)")
    args = ap.parse_args()
    recordings = args.only or sorted(S_TRAIN + S_VAL)

    done = {r for r in recordings if (CROPS_DIR / r / "index.json").exists()}
    todo = [r for r in recordings if r not in done]
    print(f"{len(done)} recordings already cropped, {len(todo)} to go", flush=True)
    if not todo:
        return

    backup_header_tail()
    # group by solid block
    groups = {}
    for rec in todo:
        # a locally present mp4 (e.g. left over from Phase 2) skips fetching
        if (RGB_DIR / f"{rec}.mp4").exists():
            groups.setdefault("local", []).append((rec, 0))
            continue
        try:
            start, need = locate_target(f"Online/RGB/{rec}.mp4")
        except SystemExit:
            print(f"MISSING in archive: {rec}", flush=True)
            continue
        groups.setdefault(start, []).append((rec, need))

    for start in sorted(groups, key=lambda s: (s == "local", s)):
        members = groups[start]
        recs = [r for r, _ in members]
        if free_gb() < MIN_FREE_GB:
            print(f"ABORT: only {free_gb():.1f} GB free", flush=True)
            sys.exit(1)
        if start != "local":
            need = max(n for _, n in members)
            print(f"block @{start}: fetch {need / 1e9:.2f} GB for {recs}", flush=True)
            reset_volumes()
            fetch_pack_range(start, need)
            targets = [f"Online/RGB/{r}.mp4" for r in recs]
            # -aoa: overwrite, so a stale/partial mp4 from an interrupted run
            # is replaced rather than silently reused
            subprocess.run(
                ["7zz", "e", str(ARCHIVE_DIR / vol_name(1)),
                 f"-o{RGB_DIR}", "-aoa", *targets],
                check=True, stdout=subprocess.DEVNULL,
            )
        for rec in recs:
            crop_recording(rec)
            if start != "local":  # keep mp4s the driver did not fetch itself
                (RGB_DIR / f"{rec}.mp4").unlink()
            print(f"DONE {rec}", flush=True)
    reset_volumes()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
