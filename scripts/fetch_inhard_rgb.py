"""Fetch a single file from the InHARD multi-part 7z on Zenodo without
downloading the full ~50 GB archive.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/fetch_inhard_rgb.py \
      --target Online/RGB/P06_R01.mp4 --out data/InHARD/Online/RGB

Requires: 7zz, curl.
"""

import argparse
import subprocess
from pathlib import Path

RECORD = "https://zenodo.org/records/4003541/files"
ARCHIVE_DIR = Path("data/_archives")
STEM = "01-InHARD.7z"
VOL_SIZE = 4290772992  # volumes .001-.011
LAST_VOL_SIZE = 2848107233  # volume .012
NUM_VOLS = 12


def vol_name(i):
    return f"{STEM}.{i:03d}"


def vol_size(i):
    return LAST_VOL_SIZE if i == NUM_VOLS else VOL_SIZE


def range_download(vol, start, end, dest, dest_offset):
    """Download bytes [start, end] of a volume into dest at dest_offset."""
    url = f"{RECORD}/{vol}?download=1"
    tmp = dest.parent / f"{vol}.range.tmp"
    subprocess.run(
        ["curl", "-L", "--retry", "5", "--retry-delay", "10",
         "-r", f"{start}-{end}", "-o", str(tmp), url],
        check=True)
    with open(tmp, "rb") as src, open(dest, "r+b") as out:
        out.seek(dest_offset)
        while chunk := src.read(1 << 24):
            out.write(chunk)
    tmp.unlink()


def ensure_skeleton():
    """Create sparse archive volumes."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(1, NUM_VOLS + 1):
        p = ARCHIVE_DIR / vol_name(i)
        if not p.exists():
            with open(p, "wb") as f:
                f.truncate(vol_size(i))


def fetch_pack_range(abs_start, length):
    """Range-download [abs_start, abs_start+length) of the concatenated archive."""
    remaining = length
    pos = abs_start
    while remaining > 0:
        vol_i = pos // VOL_SIZE + 1
        in_vol = pos - (vol_i - 1) * VOL_SIZE
        take = min(remaining, vol_size(vol_i) - in_vol)
        print(f"downloading {vol_name(vol_i)} bytes {in_vol}..{in_vol + take - 1} "
              f"({take / 1e9:.2f} GB)")
        range_download(vol_name(vol_i), in_vol, in_vol + take - 1,
                       ARCHIVE_DIR / vol_name(vol_i), in_vol)
        pos += take
        remaining -= take


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True,
                    help="path inside the archive, e.g. Online/RGB/P06_R01.mp4")
    ap.add_argument("--out", required=True, help="directory to extract into")
    args = ap.parse_args()

    ensure_skeleton()
    print(args.target, args.out)


if __name__ == "__main__":
    main()
