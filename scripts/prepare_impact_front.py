"""Freeze and fetch a bounded front-view IMPACT v1.1 development subset."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import RawIOBase
import json
from pathlib import Path
import re
import struct
import tempfile
import urllib.request
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

from har.evidence import sha256_file, write_once_json


REVISION = "628d3ad7a366879f3fdab37648d5df271317c9c0"
BASE_URL = f"https://huggingface.co/datasets/KratosWen/IMPACT/resolve/{REVISION}/v1.1"
FRONT_URL = f"{BASE_URL}/videos/IMPACT-v1.1-videos-front.zip?download=true"
FRONT_SIZE = 31487236951
ANNOTATIONS_SHA = "ded862b7599fa2bedbfa7699bf554add955a18d5c9ff641ef7826751fe791cfb"
ANNOTATION_BASE = "IMPACT-v1.1/annotations/TAS-B"
ID = re.compile(r"[A-Z0-9]+_(?:Disassembly|Reassembly)_[AB]_\d{3}_front")
MAX_MEMBER_BYTES = 1_200_000_000
MAX_TOTAL_BYTES = 15_000_000_000


def open_range(start, stop):
    request = urllib.request.Request(FRONT_URL, headers={"Range": f"bytes={start}-{stop-1}"})
    response = urllib.request.urlopen(request, timeout=45)
    if (response.status != 206 or response.headers.get("Content-Range")
            != f"bytes {start}-{stop-1}/{FRONT_SIZE}"):
        response.close()
        raise ValueError(f"wrong range response for {start}:{stop}")
    return response


class ZipDirectoryReader(RawIOBase):
    """Read the ZIP directory in small, exact HTTP ranges."""

    def __init__(self):
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, FRONT_SIZE)[whence] + offset
        if not 0 <= self.position <= FRONT_SIZE:
            raise OSError("ZIP offset out of bounds")
        return self.position

    def read(self, size=-1):
        start = self.position
        stop = FRONT_SIZE if size == -1 else min(FRONT_SIZE, start + size)
        if stop == start:
            return b""
        if not 0 < stop - start <= 2_000_000:
            raise ValueError("ZIP directory read exceeds bound")
        with open_range(start, stop) as response:
            result = response.read(stop - start + 1)
        if len(result) != stop - start:
            raise ValueError("incomplete ZIP directory")
        self.position = stop
        return result


def choose_recordings(annotations):
    def participant(video):
        return video.split("_")[0]

    def order(value):
        return sha256(f"har-impact-front-v1:{value}".encode()).digest()

    source_sides = {}
    for hand in ("L", "R"):
        roles = {}
        for role in ("train", "val"):
            lines = annotations.read(f"{ANNOTATION_BASE}/splits_TAS-B{hand}/{role}.split1.bundle")
            names = [name for name in lines.decode().splitlines() if name.endswith("_front")]
            if not names or len(set(names)) != len(names) or any(not ID.fullmatch(name) for name in names):
                raise ValueError("invalid official front split")
            roles[role] = set(names)
        source_sides[hand] = roles
    # The published validation split overlaps training workers and differs by
    # hand. Partition only the common official training executions by worker.
    train = defaultdict(list)
    for name in source_sides["L"]["train"] & source_sides["R"]["train"]:
        train[participant(name)].append(name)
    if len(train) != 13 or sum(map(len, train.values())) != 86:
        raise ValueError("unexpected common training cohort")
    workers = sorted(train, key=order)
    held, checkpoint = set(workers[:3]), set(workers[3:5])
    result = {}
    for worker, names in sorted(train.items()):
        first_by_phase = {}
        ordered = sorted(names, key=order)
        for name in ordered:
            first_by_phase.setdefault(name.split("_")[1], name)
        chosen = list(first_by_phase.values())
        chosen.extend(name for name in ordered if name not in first_by_phase.values())
        for name in chosen[:3]:
            role = "held" if worker in held else "checkpoint" if worker in checkpoint else "gradient"
            result[name] = role
    return result


def member_record(info, role):
    if (info.compress_type not in {ZIP_STORED, ZIP_DEFLATED} or info.flag_bits & 1
            or not 0 < info.file_size <= MAX_MEMBER_BYTES
            or not 0 < info.compress_size <= MAX_MEMBER_BYTES):
        raise ValueError(f"unsupported ZIP member {info.filename}")
    start = info.header_offset
    with open_range(start, start + 30) as response:
        header = response.read(31)
    fields = struct.unpack("<4s5H3I2H", header)
    signature, _, flags, method = fields[:4]
    name_size, extra_size = fields[-2:]
    if (signature != b"PK\x03\x04" or flags != info.flag_bits or method != info.compress_type
            or name_size != len(info.filename.encode("ascii"))):
        raise ValueError("local ZIP header disagrees with directory")
    with open_range(start + 30, start + 30 + name_size) as response:
        if response.read(name_size + 1).decode("ascii") != info.filename:
            raise ValueError("local ZIP member name disagrees with directory")
    offset = start + 30 + name_size + extra_size
    if offset + info.compress_size > FRONT_SIZE:
        raise ValueError("ZIP member exceeds object bounds")
    return dict(role=role, member=info.filename, bytes=info.file_size, crc32=info.CRC,
                start=offset, compressed_bytes=info.compress_size, zip_method=info.compress_type)


def verify_file(path, record):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError(f"unexpected media size or path {path}")
    with path.open("rb") as stream:
        crc = 0
        while chunk := stream.read(2**20):
            crc = zlib.crc32(chunk, crc)
    if crc != record["crc32"]:
        raise ValueError(f"ZIP CRC differs for {path}")
    return sha256_file(path)


def download(output, name, record):
    path = output / f"{name}.mp4"
    if not path.exists():
        start = record["start"]
        remaining = record["compressed_bytes"]
        decompressor = zlib.decompressobj(-15) if record["zip_method"] == ZIP_DEFLATED else None
        with tempfile.NamedTemporaryFile(dir=output, prefix=f".{name}.", delete_on_close=False) as partial:
            with open_range(start, start + remaining) as response:
                while remaining:
                    chunk = response.read(min(2**20, remaining))
                    if not chunk:
                        raise OSError(f"incomplete transfer for {name}")
                    remaining -= len(chunk)
                    plain = decompressor.decompress(chunk) if decompressor else chunk
                    partial.write(plain)
                    if partial.tell() > record["bytes"]:
                        raise ValueError(f"oversized extraction for {name}")
                if response.read(1) or (decompressor and not decompressor.eof):
                    raise ValueError(f"bad compressed extent for {name}")
            partial.flush()
            verify_file(Path(partial.name), record)
            # An exclusive link leaves an existing verified file intact on retries.
            path.hardlink_to(partial.name)
    digest = verify_file(path, record)
    print(f"{record['role']} {name} {record['bytes']:,}", flush=True)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    path = root / "annotations.zip"
    if path.is_symlink() or sha256_file(path) != ANNOTATIONS_SHA:
        raise ValueError("wrong v1.1 annotations archive")
    with ZipFile(path) as annotations:
        selection = choose_recordings(annotations)
    registration = root / "front_subset.json"
    if not registration.exists():
        with ZipFile(ZipDirectoryReader()) as archive:
            expected = {f"IMPACT-v1.1/videos/front/{name}.mp4": name for name in selection}
            members = {info.filename: info for info in archive.infolist() if info.filename in expected}
            if len(members) != len(selection):
                raise ValueError("front media missing one or more published split IDs")
            if sum(info.file_size for info in members.values()) > MAX_TOTAL_BYTES:
                raise ValueError("front subset exceeds the raw-byte budget")
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {
                    name: pool.submit(member_record, members[member], selection[name])
                    for member, name in expected.items()
                }
                records = {name: job.result() for name, job in futures.items()}
        write_once_json(registration, {"revision": REVISION, "annotations_sha256": ANNOTATIONS_SHA,
                                      "selection_code_sha256": sha256_file(Path(__file__)), "records": records})
    saved = json.loads(registration.read_text())
    records = saved["records"]
    if (saved["revision"] != REVISION or saved["annotations_sha256"] != ANNOTATIONS_SHA
            or saved["selection_code_sha256"] != sha256_file(Path(__file__))
            or {name: row["role"] for name, row in records.items()} != selection):
        raise ValueError("frozen subset changed")
    video = root / "front"
    video.mkdir(exist_ok=True)
    if video.is_symlink():
        raise ValueError("unexpected media directory symlink")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(download, video, name, row) for name, row in records.items()}
        hashes = {name: job.result() for name, job in futures.items()}
    receipt = {"subset_sha256": sha256_file(registration), "media_sha256": hashes}
    receipt_path = root / "front_receipt.json"
    if receipt_path.exists():
        if json.loads(receipt_path.read_text()) != receipt:
            raise ValueError("existing front receipt changed")
    else:
        write_once_json(receipt_path, receipt)


if __name__ == "__main__":
    main()
