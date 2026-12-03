"""Fetch only full-sequence skeleton and annotation members from InHARD-DT."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tempfile
import urllib.request
import zlib

from har.evidence import sha256_file, write_once_json


BASE = "https://zenodo.org/records/7644247/files"
DISK_SIZES = {0: 4_294_967_296, 5: 4_294_967_296, 6: 3_198_024_608}
VOLUMES = {0: "InHARD-DT.z01", 5: "InHARD-DT.z06", 6: "InHARD-DT.zip"}
DIRECTORY_START = 3_196_399_679
DIRECTORY_SIZE = 1_624_831
DIRECTORY_COUNT = 9658
DIRECTORY_SHA256 = "400e08c6e1a6c9dd01a0237db7917d8b2da2f1b9d7522fbd9689969dcff836e4"
STEM = re.compile(r"LMVR_(\d+)_([^_]+)_[^_]+(?:_\d+)?", re.IGNORECASE)
CHUNK = 2**20


def open_range(disk, start, count):
    size = DISK_SIZES[disk]
    if not 0 <= start < start + count <= size:
        raise ValueError("InHARD-DT HTTP range exceeds its volume")
    last = start + count - 1
    url = f"{BASE}/{VOLUMES[disk]}?download=1"
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{last}"})
    response = urllib.request.urlopen(request, timeout=60)
    if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{last}/{size}"
            or response.headers.get("Content-Encoding", "identity") != "identity"):
        response.close()
        raise ValueError("unexpected InHARD-DT range response")
    return response


def bytes_at(disk, offset, count):
    with open_range(disk, offset, count) as source:
        data = source.read(count + 1)
    if len(data) != count:
        raise ValueError("incomplete InHARD-DT metadata range")
    return data


def directory_members(data):
    position, scanned = 0, 0
    groups = {"annotations": {}, "skeletons": {}}
    while position < len(data):
        entry = struct.unpack_from("<4s6H3I5H2I", data, position)
        name_size, extra, comment, disk = entry[10:14]
        name_bytes = data[position + 46:position + 46 + name_size]
        position += 46 + name_size + extra + comment
        scanned += 1
        if entry[0] != b"PK\x01\x02" or position > len(data):
            raise ValueError("invalid InHARD-DT central directory")
        path = PurePosixPath(name_bytes.decode("utf-8" if entry[3] & 0x800 else "cp437"))
        if len(path.parts) != 4 or path.parts[:2] != ("InHARD-DT", "Full Sequences"):
            continue
        if path.parts[2] == "CSV" and path.suffix.lower() == ".csv":
            group = "annotations"
        elif path.parts[2] == "Skeleton" and path.suffix.lower() == ".bvh":
            group = "skeletons"
        else:
            continue
        flags, method = entry[3:5]
        crc, compressed, raw = entry[7:10]
        offset = entry[-1]
        if (flags & 1 or method != 8 or disk not in DISK_SIZES
                or not 0 < compressed < 350_000_000 or not 0 < raw < 1_000_000_000
                or not 0 <= offset <= DISK_SIZES[disk] - 30 - name_size
                or path.stem in groups[group] or not STEM.fullmatch(path.stem)):
            raise ValueError("unexpected full-sequence InHARD-DT member")
        groups[group][path.stem] = {
            "member": str(path), "name_bytes": name_bytes.hex(), "flags": flags, "method": method,
            "disk": disk, "offset": offset, "compressed": compressed, "bytes": raw, "crc32": crc,
        }
    if (scanned != DIRECTORY_COUNT or len(groups["annotations"]) != 26
            or set(groups["annotations"]) != set(groups["skeletons"])):
        raise ValueError("InHARD-DT recording inventory changed")
    return groups


def canonical_records(directory):
    annotation, skeleton = (directory[key] for key in ("annotations", "skeletons"))
    subjects = {}
    for stem in annotation:
        capture, person = STEM.fullmatch(stem).groups()
        subjects.setdefault(person.casefold(), []).append((int(capture), stem))
    if len(subjects) != 12 or any(not 2 <= len(rows) <= 3 for rows in subjects.values()):
        raise ValueError("published InHARD-DT participant grouping changed")
    order = sorted(subjects, key=lambda value: sha256(("har-dt-20261201:" + value).encode()).digest())
    records = {}
    for index, person in enumerate(order, 1):
        subject = f"D{index:02}"
        role = "gradient" if index <= 8 else "checkpoint" if index <= 10 else "held"
        for recording, (_, stem) in enumerate(sorted(subjects[person]), 1):
            records[f"{subject}_R{recording:02}"] = {
                "subject": subject, "role": role,
                "annotations": annotation[stem], "skeletons": skeleton[stem],
            }
    return records


def verify_file(path, record):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError("InHARD-DT member size or path changed")
    checksum = 0
    content = sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            checksum = zlib.crc32(chunk, checksum)
            content.update(chunk)
    if checksum != record["crc32"]:
        raise ValueError("InHARD-DT member CRC mismatch")
    return content.hexdigest()


def fetch(path, record):
    if not path.exists():
        disk, offset = record["disk"], record["offset"]
        header = struct.unpack("<4s5H3I2H", bytes_at(disk, offset, 30))
        name_size, extra = header[-2:]
        if (header[0] != b"PK\x03\x04" or header[2:4] != (record["flags"], record["method"])
                or bytes_at(disk, offset + 30, name_size).hex() != record["name_bytes"]):
            raise ValueError("InHARD-DT local header differs from directory")
        offset += 30 + name_size + extra
        remaining = record["compressed"]
        decoder = zlib.decompressobj(-15)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.") as partial:
            while remaining:
                span = min(remaining, DISK_SIZES[disk] - offset)
                if span:
                    with open_range(disk, offset, span) as source:
                        available = span
                        while available:
                            chunk = source.read(min(CHUNK, available))
                            if not chunk:
                                raise OSError("incomplete InHARD-DT member")
                            available -= len(chunk)
                            output = decoder.decompress(chunk, record["bytes"] - partial.tell() + 1)
                            partial.write(output)
                            if partial.tell() > record["bytes"] or decoder.unconsumed_tail:
                                raise ValueError("oversized InHARD-DT member")
                        if source.read(1):
                            raise ValueError("invalid InHARD-DT response extent")
                remaining -= span
                disk, offset = disk + 1, 0
            if not decoder.eof or decoder.unused_data:
                raise ValueError("InHARD-DT compressed extent changed")
            partial.flush()
            verify_file(Path(partial.name), record)
            path.hardlink_to(partial.name)
    digest = verify_file(path, record)
    print(f"{path.stem}: verified {record['bytes']:,} {path.suffix} bytes", flush=True)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("annotations", "skeletons"))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / "directory.bin"
    if not directory.exists():
        blob = bytes_at(6, DIRECTORY_START, DIRECTORY_SIZE)
        directory_members(blob)
        with tempfile.NamedTemporaryFile(dir=root) as temporary:
            temporary.write(blob)
            temporary.flush()
            directory.hardlink_to(temporary.name)
    if (directory.is_symlink() or directory.stat().st_size != DIRECTORY_SIZE
            or sha256_file(directory) != DIRECTORY_SHA256):
        raise ValueError("InHARD-DT directory changed")
    records = canonical_records(directory_members(directory.read_bytes()))
    plan = {"release": BASE, "directory_sha256": sha256_file(directory), "source_sha256": sha256_file(Path(__file__)),
            "records": records, "use": "separate external digital twin experiment"}
    registration = root / "registration.json"
    if not registration.exists():
        write_once_json(registration, plan)
    if registration.is_symlink() or json.loads(registration.read_text()) != plan:
        raise ValueError("InHARD-DT registration drift")
    stage = args.stage
    output = root / stage
    output.mkdir(exist_ok=True)
    if output.is_symlink():
        raise ValueError("unexpected InHARD-DT output symlink")
    suffix = ".csv" if stage == "annotations" else ".bvh"
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(fetch, output / f"{name}{suffix}", row[stage]) for name, row in records.items()}
        hashes = {name: job.result() for name, job in jobs.items()}
    target = root / f"{stage}_receipt.json"
    receipt = {"registration_sha256": sha256_file(registration), "sha256": hashes}
    if not target.exists():
        write_once_json(target, receipt)
    if target.is_symlink() or json.loads(target.read_text()) != receipt:
        raise ValueError("InHARD-DT receipt drift")


if __name__ == "__main__":
    main()
