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
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
HEADER_BYTES = 1048576
HEADER_SHA256 = "cc0448335e6adb4cc2c2eee648fc6cc38a5b81cbfe8472ab523a497e70225299"
TAIL_SHA256 = "f8d516f3a6eb86d868101e6493cfef1c6e95af6cb2d3f2687272678aa273d08a"
ARCHIVE_MARKER = ARCHIVE_DIR / "sparse_archive_owner.json"
RANGE_DIR = ARCHIVE_DIR / "_ranges"
SPARSE_ARCHIVE_MAX_ALLOCATED_BYTES = 8_000_000_000
RANGE_PART_BYTES = 128 * 1024 * 1024
RANGE_WORKERS = 8


def vol_name(i):
    return f"{STEM}.{i:03d}"


def vol_size(i):
    return LAST_VOL_SIZE if i == NUM_VOLS else VOL_SIZE


def _append_chunk(chunk, part, remaining):
    received = chunk.stat().st_size if chunk.exists() else 0
    if received > remaining:
        chunk.unlink(missing_ok=True)
        raise RuntimeError(f"server ignored range request for {part.name}")
    if received:
        with open(part, "ab") as output, open(chunk, "rb") as source:
            while data := source.read(1 << 24):
                output.write(data)
    chunk.unlink(missing_ok=True)
    return received


def _download_range_part(vol, url, start, end, part):
    expected = end - start + 1
    if part.exists() and part.stat().st_size > expected:
        raise RuntimeError(f"partial range part is larger than expected: {part}")
    stalled_attempts = 0
    while (part.stat().st_size if part.exists() else 0) < expected:
        have = part.stat().st_size if part.exists() else 0
        chunk = part.with_suffix(part.suffix + ".chunk")
        received = _append_chunk(chunk, part, expected - have) if chunk.exists() else 0
        have += received
        if have == expected:
            break
        result = subprocess.run(
            [
                "curl", "-L", "--fail", "--silent", "--show-error",
                "-r", f"{start + have}-{end}",
                "-o", str(chunk), url,
            ],
            check=False,
        )
        received = _append_chunk(chunk, part, expected - have)
        if received:
            stalled_attempts = 0
        else:
            stalled_attempts += 1
        if part.exists() and part.stat().st_size == expected:
            break
        if result.returncode == 0 and received == 0:
            raise RuntimeError(f"empty successful range response for {vol}")
        if stalled_attempts >= 5:
            raise subprocess.CalledProcessError(result.returncode, result.args)
        print(
            f"range interrupted; resuming {vol} at byte {start + (part.stat().st_size if part.exists() else 0)}",
            flush=True,
        )
        time.sleep(10)
    return part


def range_download(vol, start, end, dest, dest_offset):
    """Resumably download bytes [start, end] using bounded parallel ranges."""

    url = f"{RECORD}/{vol}?download=1"
    RANGE_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    part_start = start
    while part_start <= end:
        part_end = min(end, part_start + RANGE_PART_BYTES - 1)
        parts.append(
            (part_start, part_end, RANGE_DIR / f"{vol}.{part_start}-{part_end}.part")
        )
        part_start = part_end + 1

    whole = RANGE_DIR / f"{vol}.{start}-{end}.range.tmp"
    if whole.exists():
        remaining = whole.stat().st_size
        if remaining > end - start + 1 or any(path.exists() for _, _, path in parts):
            raise RuntimeError(f"cannot safely migrate legacy partial range: {whole}")
        with open(whole, "rb") as source:
            for part_start, part_end, path in parts:
                take = min(remaining, part_end - part_start + 1)
                if take:
                    with open(path, "wb") as output:
                        left = take
                        while left:
                            data = source.read(min(1 << 24, left))
                            if not data:
                                raise RuntimeError(f"legacy partial range ended early: {whole}")
                            output.write(data)
                            left -= len(data)
                    remaining -= take
                if not remaining:
                    break
        whole.unlink()

    print(
        f"downloading {len(parts)} resumable part(s) with {min(RANGE_WORKERS, len(parts))} connection(s)",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=min(RANGE_WORKERS, len(parts))) as pool:
        futures = {
            pool.submit(_download_range_part, vol, url, part_start, part_end, path): path
            for part_start, part_end, path in parts
        }
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            print(f"completed range part {completed}/{len(parts)}", flush=True)

    with open(dest, "r+b") as output:
        for part_start, _, path in parts:
            output.seek(dest_offset + part_start - start)
            with open(path, "rb") as source:
                while data := source.read(1 << 24):
                    output.write(data)
            path.unlink()


def region_sha256(path, start, length):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        source.seek(start)
        remaining = length
        while remaining:
            chunk = source.read(min(1 << 24, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest() if remaining == 0 else None


def allocated_archive_bytes():
    return sum(
        (ARCHIVE_DIR / vol_name(i)).stat().st_blocks * 512
        for i in range(1, NUM_VOLS + 1)
        if (ARCHIVE_DIR / vol_name(i)).exists()
    )


def assert_sparse_archive_owned():
    if not ARCHIVE_MARKER.is_file():
        raise RuntimeError("refusing to reset an archive without the sparse-owner marker")
    marker = json.loads(ARCHIVE_MARKER.read_text())
    if marker != {
        "artifact_version": 1,
        "kind": "inhard_sparse_range_archive",
        "stem": STEM,
        "volumes": NUM_VOLS,
    }:
        raise RuntimeError("refusing to reset an archive with an invalid sparse-owner marker")
    allocated = allocated_archive_bytes()
    if allocated > SPARSE_ARCHIVE_MAX_ALLOCATED_BYTES:
        raise RuntimeError(
            f"refusing to reset archive with {allocated / 1e9:.1f} GB allocated; it may be a full copy"
        )


def skeleton_structure_ready():
    paths = [ARCHIVE_DIR / vol_name(i) for i in range(1, NUM_VOLS + 1)]
    if any(not path.is_file() for path in paths):
        return False
    if any(path.stat().st_size != vol_size(i) for i, path in enumerate(paths, start=1)):
        return False
    tail_start = LAST_VOL_SIZE - HEADER_TAIL
    return (
        region_sha256(paths[0], 0, HEADER_BYTES) == HEADER_SHA256
        and region_sha256(paths[-1], tail_start, HEADER_TAIL) == TAIL_SHA256
    )


def ensure_skeleton():
    """Create sparse volumes with real start header and real .012 tail."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(1, NUM_VOLS + 1):
        p = ARCHIVE_DIR / vol_name(i)
        if not p.exists():
            with open(p, "wb") as f:
                f.truncate(vol_size(i))
        elif p.stat().st_size != vol_size(i):
            raise RuntimeError(f"archive volume has unexpected logical size: {p}")
    p001 = ARCHIVE_DIR / vol_name(1)
    if region_sha256(p001, 0, HEADER_BYTES) != HEADER_SHA256:
        range_download(vol_name(1), 0, HEADER_BYTES - 1, p001, 0)
    if region_sha256(p001, 0, HEADER_BYTES) != HEADER_SHA256:
        raise RuntimeError("downloaded InHARD start header failed its official digest")
    p012 = ARCHIVE_DIR / vol_name(NUM_VOLS)
    tail_start = LAST_VOL_SIZE - HEADER_TAIL
    if region_sha256(p012, tail_start, HEADER_TAIL) != TAIL_SHA256:
        range_download(vol_name(NUM_VOLS), tail_start, LAST_VOL_SIZE - 1, p012, tail_start)
    if region_sha256(p012, tail_start, HEADER_TAIL) != TAIL_SHA256:
        raise RuntimeError("downloaded InHARD file table failed its official digest")
    if not ARCHIVE_MARKER.exists():
        allocated = allocated_archive_bytes()
        if allocated > SPARSE_ARCHIVE_MAX_ALLOCATED_BYTES:
            raise RuntimeError(
                f"refusing to adopt archive with {allocated / 1e9:.1f} GB allocated as sparse"
            )
        ARCHIVE_MARKER.write_text(
            json.dumps(
                {
                    "artifact_version": 1,
                    "kind": "inhard_sparse_range_archive",
                    "stem": STEM,
                    "volumes": NUM_VOLS,
                },
                indent=2,
            )
            + "\n"
        )
    assert_sparse_archive_owned()


def locate_target(target):
    """Return (pack_start_abs, pack_bytes_needed) for the solid block prefix
    that must be present to decompress through the target file."""
    expected_volumes = {vol_name(i) for i in range(1, NUM_VOLS + 1)}
    unexpected = sorted(
        path.name
        for path in ARCHIVE_DIR.glob(f"{STEM}.*")
        if path.name not in expected_volumes
    )
    if unexpected:
        raise RuntimeError(
            f"archive directory contains unexpected volume-prefixed files: {unexpected}"
        )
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
    archive into the sparse volumes. Interrupted HTTP ranges resume from a
    persistent temporary file; completed sparse-volume bytes are re-fetched."""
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
