"""Fetch a single file from the InHARD multi-part 7z on Zenodo without
downloading the full ~50 GB archive.

How it works: the 7z file table lives at the END of the archive (tail of
volume .012). We create sparse placeholder files for all 12 volumes, inject
the real 32-byte start header and the real tail of .012 via HTTP range
requests, parse the header with py7zr to locate the solid block containing
the target file, range-download only the packed bytes needed to decompress
through the target (mp4 data is ~incompressible, so pack ~= unpack), and
let 7zz extract normally. Cost per recording: ~1-3 GB instead of 50 GB.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/fetch_inhard_rgb.py \
      --target Online/RGB/P06_R01.mp4 --out data/InHARD/Online/RGB

Requires: 7zz, curl, py7zr, multivolumefile.
"""

import argparse
import struct
import subprocess
from pathlib import Path

import multivolumefile
from py7zr.py7zr import SevenZipFile

RECORD = "https://zenodo.org/records/4003541/files"
ARCHIVE_DIR = Path("data/_archives")
STEM = "01-InHARD.7z"
VOL_SIZE = 4290772992  # volumes .001-.011
LAST_VOL_SIZE = 2848107233  # volume .012
NUM_VOLS = 12
HEADER_TAIL = 33554432  # 32 MiB tail of .012 covers the compressed file table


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
    """Create sparse volumes with real start header and real .012 tail."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(1, NUM_VOLS + 1):
        p = ARCHIVE_DIR / vol_name(i)
        if not p.exists():
            with open(p, "wb") as f:
                f.truncate(vol_size(i))
    p001 = ARCHIVE_DIR / vol_name(1)
    with open(p001, "rb") as f:
        have_sig = f.read(6) == b"7z\xbc\xaf\x27\x1c"
    if not have_sig:
        range_download(vol_name(1), 0, 1048575, p001, 0)
    p012 = ARCHIVE_DIR / vol_name(NUM_VOLS)
    tail_start = LAST_VOL_SIZE - HEADER_TAIL
    with open(p012, "rb") as f:
        f.seek(LAST_VOL_SIZE - 41)
        have_tail = any(f.read(41))
    if not have_tail:
        range_download(vol_name(NUM_VOLS), tail_start, LAST_VOL_SIZE - 1, p012, tail_start)


def locate_target(target):
    """Return (pack_start_abs, pack_bytes_needed) for the solid block prefix
    that must be present to decompress through the target file."""
    with multivolumefile.open(str(ARCHIVE_DIR / STEM), mode="rb") as mv:
        z = SevenZipFile(mv, "r")
        h = z.header
        ms = h.main_streams
        packpos = 32 + ms.packinfo.packpos
        packsizes = ms.packinfo.packsizes
        nspf = ms.substreamsinfo.num_unpackstreams_folders
        unpacksizes = ms.substreamsinfo.unpacksizes
        names = [f["filename"] for f in h.files_info.files
                 if not f.get("emptystream", False)]
    offs, cur = [], packpos
    for s in packsizes:
        offs.append(cur)
        cur += s
    idx = 0
    for folder_i, n in enumerate(nspf):
        fnames = names[idx:idx + n]
        if target in fnames:
            upto = sum(unpacksizes[idx:idx + fnames.index(target) + 1])
            # 2% + 1 MB margin over unpacked size covers LZMA2 overhead
            need = min(int(upto * 1.02) + 1_000_000, packsizes[folder_i])
            return offs[folder_i], need
        idx += n
    raise SystemExit(f"target not found in archive: {target}")


def fetch_pack_range(abs_start, length):
    """Range-download [abs_start, abs_start+length) of the concatenated
    archive into the sparse volumes, skipping already-present ranges is NOT
    attempted -- re-fetching overlaps is simpler and correct."""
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
    start, need = locate_target(args.target)
    print(f"pack range: [{start}, {start + need}) = {need / 1e9:.2f} GB")
    fetch_pack_range(start, need)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # -aos: skip if exists; extraction decompresses the solid block prefix
    subprocess.run(
        ["7zz", "e", str(ARCHIVE_DIR / vol_name(1)),
         f"-o{out_dir}", "-aos", args.target],
        check=True)
    print("extracted", out_dir / Path(args.target).name)


if __name__ == "__main__":
    main()
