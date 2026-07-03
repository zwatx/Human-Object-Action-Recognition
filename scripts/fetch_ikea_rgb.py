"""Fetch single top-view AVIs from the IKEA ASM RGB zip on Google Drive
without downloading the full 63 GB archive.

The zip's central directory was fetched once via HTTP range requests and
saved to data/ikea_asm/_zips/rgb_top_zip_index.json (name, method, comp,
uncomp, offset per entry). Each scan's AVI is deflate-compressed as one
member, so we range-download just its compressed bytes and inflate locally
(~40-510 MB per scan instead of 63 GB).

Usage:
  .venv/bin/python scripts/fetch_ikea_rgb.py \
      --scan Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48 \
      --out data/ikea_asm/rgb_dev3
  .venv/bin/python scripts/fetch_ikea_rgb.py --list | head
"""

import argparse
import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path

FILE_ID = "1CFOH-W-6N50AVA_NqHnm06GUsfpcka0L"
URL = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t"
INDEX = Path("data/ikea_asm/_zips/rgb_top_zip_index.json")
PREFIX = "ANU_ikea_dataset_video/"
CHUNK = 1 << 24


def load_index():
    entries = json.load(open(INDEX))
    return {e["name"]: e for e in entries if e["name"].lower().endswith(".avi")}


def scan_to_name(scan):
    return f"{PREFIX}{scan}/dev3/images/scan_video.avi"


def fetch_range(start, end, retries=5):
    last_err = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            return urllib.request.urlopen(req, timeout=300)
        except OSError as e:  # includes URLError/timeouts; Drive throttles occasionally
            last_err = e
    raise RuntimeError(f"range fetch failed after {retries} tries: {last_err}") from last_err


class QuotaExceeded(RuntimeError):
    """Drive's per-file daily download quota is exhausted — retry hours later."""


SUBRANGE = 32 << 20  # Drive corrupts very long range reads when throttling


def fetch_range_chunked(start, end, retries=5):
    """Yield the bytes of [start, end] via small sub-range requests.

    Each sub-range is length-validated and retried independently — when Drive
    throttles, big single reads come back truncated/corrupted while small
    requests keep working (observed 2026-07-02, ~45 GB into the archive).
    """
    pos = start
    while pos <= end:
        sub_end = min(pos + SUBRANGE - 1, end)
        want = sub_end - pos + 1
        last_err = None
        for attempt in range(retries):
            try:
                with fetch_range(pos, sub_end) as r:
                    if r.status != 206:  # Drive serves a 200 HTML page when the
                        raise QuotaExceeded("Drive returned non-206: daily download quota exceeded")
                    buf = r.read()
                if len(buf) != want:
                    raise RuntimeError(f"sub-range returned {len(buf)} of {want} bytes")
                break
            except QuotaExceeded:
                raise
            except (OSError, RuntimeError) as e:
                last_err = e
                time.sleep(min(30 * 2 ** attempt, 300))
        else:
            raise RuntimeError(f"sub-range {pos}-{sub_end} failed after {retries} tries: {last_err}")
        yield buf
        pos = sub_end + 1


def fetch_avi(entry, dest, attempts=6):
    """Fetch one member with whole-file retries: Drive occasionally corrupts
    or truncates long range reads when throttling, which surfaces as zlib
    errors or size mismatches — those need a fresh attempt with backoff, not
    a resumed stream."""
    for attempt in range(attempts):
        try:
            return _fetch_avi_once(entry, dest)
        except QuotaExceeded:
            raise
        except (zlib.error, RuntimeError, AssertionError, OSError) as e:
            wait = min(60 * 2 ** attempt, 900)
            print(f"fetch attempt {attempt + 1}/{attempts} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"fetch failed after {attempts} attempts: {entry['name']}")


def _fetch_avi_once(entry, dest):
    # The central directory offset points at the local file header; its name
    # and extra lengths can differ from the CD's, so read them to find data.
    # The LFH also carries the member CRC32 (bytes 14-18) — the end-to-end
    # integrity check for the decompressed AVI.
    with fetch_range(entry["offset"], entry["offset"] + 29) as r:
        lh = r.read(30)
    assert lh[:4] == b"PK\x03\x04", "not a local file header — throttled or index stale?"
    crc_expected = struct.unpack("<I", lh[14:18])[0]
    nlen, elen = struct.unpack("<HH", lh[26:30])
    data_start = entry["offset"] + 30 + nlen + elen
    data_end = data_start + entry["comp"] - 1

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    decomp = zlib.decompressobj(-15)
    written = 0
    crc = 0
    with open(tmp, "wb") as out:
        for chunk in fetch_range_chunked(data_start, data_end):
            buf = decomp.decompress(chunk)
            out.write(buf)
            crc = zlib.crc32(buf, crc)
            written += len(buf)
        buf = decomp.flush()
        out.write(buf)
        crc = zlib.crc32(buf, crc)
        written += len(buf)
    if written != entry["uncomp"] or (crc_expected and crc != crc_expected):
        tmp.unlink()
        raise RuntimeError(f"integrity check failed: size {written}/{entry['uncomp']}, "
                           f"crc {crc:#x} vs {crc_expected:#x}")
    tmp.rename(dest)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan", help="scan key, e.g. Lack_TV_Bench/0025_black_..._13_48")
    ap.add_argument("--out", default="data/ikea_asm/rgb_dev3")
    ap.add_argument("--list", action="store_true", help="list available scan keys")
    args = ap.parse_args()

    index = load_index()
    if args.list:
        for name in sorted(index):
            print(name[len(PREFIX):].rsplit("/dev3/", 1)[0])
        return
    if not args.scan:
        raise SystemExit("--scan or --list required")
    name = scan_to_name(args.scan)
    if name not in index:
        raise SystemExit(f"scan not in index: {args.scan}")
    entry = index[name]
    dest = Path(args.out) / args.scan / "scan_video.avi"
    if dest.exists():
        print(f"exists: {dest}")
        return
    n = fetch_avi(entry, dest)
    print(f"wrote {dest} ({n / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
