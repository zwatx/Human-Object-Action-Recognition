#!/usr/bin/env python3
"""Download and verify the official multi-volume InHARD archive."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import urllib.request


RECORD_ID = 4003541
METADATA_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
DEFAULT_OUTPUT = Path("/home/zwatx/datasets/inhard/archive")
MANIFEST_NAME = "archive_manifest.json"
LOCK_NAME = ".cache_inhard_archive.lock"
README = (
    "00-README.txt",
    1821,
    "md5:ade878732d342ea794a65ef1f7bfce65",
)
ARCHIVE_FACTS = (
    (4290772992, "md5:19a6e9a2390a6995032d315ae13a383d"),
    (4290772992, "md5:c3a99e2260eb607d91174ab28aac1e3e"),
    (4290772992, "md5:6ca2392972ff186ce34c41f989f8af1f"),
    (4290772992, "md5:377610c706520c5fd0ed2ab899904b21"),
    (4290772992, "md5:90b6656c7fcdeecedb2a95eb995e0121"),
    (4290772992, "md5:d2a3c2d10ac0bc8a920af03164caba22"),
    (4290772992, "md5:8a1639485a7c46b7a402055f0900c783"),
    (4290772992, "md5:6db7dddc00ca7b9ca85a96d779e06ef9"),
    (4290772992, "md5:5c2ebd039f35834a89765a45236e2e7d"),
    (4290772992, "md5:c7c78cd292ca3d178fe44d71cec05408"),
    (4290772992, "md5:de1aaf4d06d03815f920bbd87683a136"),
    (2848107233, "md5:b0424443b87434c7ecaa9eaabb6e408b"),
)


def official_entry(name: str, size: int, checksum: str) -> dict:
    return {
        "name": name,
        "size": size,
        "checksum": checksum,
        "url": f"{METADATA_URL}/files/{name}/content",
    }


OFFICIAL_INVENTORY = (
    official_entry(*README),
    *(
        official_entry(f"01-InHARD.7z.{part:03d}", size, checksum)
        for part, (size, checksum) in enumerate(ARCHIVE_FACTS, 1)
    ),
)
ARCHIVE_INVENTORY = OFFICIAL_INVENTORY[1:]
EXPECTED_NAMES = tuple(entry["name"] for entry in ARCHIVE_INVENTORY)
ARCHIVE_BYTES = 50046610145


class CacheError(RuntimeError):
    """A safe, user-facing cache failure."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def fetch_metadata() -> dict:
    request = urllib.request.Request(
        METADATA_URL, headers={"User-Agent": "inhard-archive-cache/1"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except (OSError, ValueError) as exc:
        raise CacheError(f"metadata fetch failed: {exc}") from exc


def validate_inventory(metadata: dict) -> list[dict]:
    if not isinstance(metadata, dict):
        raise CacheError("metadata is not a JSON object")
    if metadata.get("id") != RECORD_ID:
        raise CacheError(f"metadata is not Zenodo record {RECORD_ID}")
    files = metadata.get("files")
    if not isinstance(files, list):
        raise CacheError("metadata has no file inventory")

    expected = {entry["name"]: entry for entry in OFFICIAL_INVENTORY}
    actual = {}
    for item in files:
        if not isinstance(item, dict):
            raise CacheError("metadata contains an invalid file entry")
        name = item.get("key")
        if name not in expected:
            raise CacheError(f"unexpected official file: {name!r}")
        if name in actual:
            raise CacheError(f"duplicate official file: {name}")
        links = item.get("links")
        candidate = {
            "name": name,
            "size": item.get("size"),
            "checksum": item.get("checksum"),
            "url": links.get("self") if isinstance(links, dict) else None,
        }
        if candidate != expected[name]:
            raise CacheError(f"official metadata mismatch for {name}")
        actual[name] = candidate

    missing = sorted(expected.keys() - actual.keys())
    if missing:
        raise CacheError(f"missing official files: {', '.join(missing)}")
    return [dict(entry) for entry in ARCHIVE_INVENTORY]


class ProcessLock:
    def __init__(self, output: Path):
        self.path = output / LOCK_NAME
        self.fd: int | None = None

    def __enter__(self) -> ProcessLock:
        flags = os.O_CREAT | os.O_RDWR
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            self.fd = os.open(self.path, flags, 0o600)
            if not stat.S_ISREG(os.fstat(self.fd).st_mode):
                raise CacheError(f"lock path is not a regular file: {self.path}")
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.close()
            raise CacheError(f"another cache process holds {self.path}") from exc
        except CacheError:
            self.close()
            raise
        except OSError as exc:
            self.close()
            raise CacheError(f"cannot safely open lock file {self.path}: {exc}") from exc
        return self

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *_args: object) -> None:
        self.close()


def require_regular_or_missing(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise CacheError(f"existing path is not a regular file: {path}")
    return info


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, entry: dict) -> None:
    info = require_regular_or_missing(path)
    if info is None:
        raise CacheError(f"file disappeared during verification: {path}")
    if info.st_size != entry["size"]:
        raise CacheError(
            f"{entry['name']} has size {info.st_size}, expected {entry['size']}"
        )
    expected = entry["checksum"].split(":", 1)[1]
    actual = md5_file(path)
    if actual != expected:
        raise CacheError(f"{entry['name']} has MD5 {actual}, expected {expected}")


def promote_partial(partial: Path, final: Path) -> None:
    try:
        os.link(partial, final, follow_symlinks=False)
    except FileExistsError as exc:
        raise CacheError(f"refusing to overwrite existing final file: {final.name}") from exc
    try:
        partial.unlink()
    except OSError as exc:
        raise CacheError(
            f"promoted {final.name}, but could not remove {partial.name}: {exc}"
        ) from exc


def curl_command(curl: str, entry: dict, partial: Path) -> list[str]:
    return [
        curl,
        "--location",
        "--fail",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
        "--retry",
        "5",
        "--retry-delay",
        "2",
        "--retry-all-errors",
        "--continue-at",
        "-",
        "--output",
        str(partial),
        entry["url"],
    ]


class Manifest:
    def __init__(self, output: Path, inventory: list[dict]):
        self.path = output / MANIFEST_NAME
        now = utc_now()
        self.data = {
            "record_id": RECORD_ID,
            "source_url": METADATA_URL,
            "created_at": now,
            "updated_at": now,
            "status": "inventory_validated",
            "completed_bytes": 0,
            "total_bytes": sum(entry["size"] for entry in inventory),
            "files": [
                {
                    "name": entry["name"],
                    "size": entry["size"],
                    "official_checksum": entry["checksum"],
                    "official_url": entry["url"],
                    "state": "pending",
                    "updated_at": now,
                    "verified_at": None,
                    "error": None,
                }
                for entry in inventory
            ],
        }
        self._lock = threading.Lock()

    def write(self) -> None:
        with self._lock:
            self._write_locked()

    def update(self, name: str, state: str, error: str | None = None) -> None:
        with self._lock:
            file_state = next(item for item in self.data["files"] if item["name"] == name)
            now = utc_now()
            file_state["state"] = state
            file_state["error"] = error
            file_state["updated_at"] = now
            file_state["verified_at"] = now if state == "verified" else None
            self.data["completed_bytes"] = sum(
                item["size"] for item in self.data["files"] if item["state"] == "verified"
            )
            states = {item["state"] for item in self.data["files"]}
            if "failed" in states:
                self.data["status"] = "failed"
            elif states == {"verified"}:
                self.data["status"] = "complete"
            elif "downloading" in states:
                self.data["status"] = "downloading"
            else:
                self.data["status"] = "inventory_validated"
            self.data["updated_at"] = now
            self._write_locked()

    def fail(self, message: str) -> None:
        with self._lock:
            self.data["status"] = "failed"
            self.data["error"] = message
            self.data["updated_at"] = utc_now()
            self._write_locked()

    def _write_locked(self) -> None:
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        require_regular_or_missing(self.path)
        require_regular_or_missing(temporary)
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)


def inspect_local_files(output: Path, inventory: list[dict], manifest: Manifest) -> list[dict]:
    pending = []
    for entry in inventory:
        final = output / entry["name"]
        partial = output / f"{entry['name']}.partial"
        final_info = require_regular_or_missing(final)
        partial_info = require_regular_or_missing(partial)
        if final_info is not None and partial_info is not None:
            raise CacheError(
                f"conflicting final and partial files: {final.name}, {partial.name}"
            )
        if final_info is not None:
            verify_file(final, entry)
            manifest.update(entry["name"], "verified")
            print(f"verified existing {entry['name']}", flush=True)
            continue
        if partial_info is not None:
            if partial_info.st_size > entry["size"]:
                raise CacheError(f"oversized partial: {partial.name}")
            if partial_info.st_size == entry["size"]:
                verify_file(partial, entry)
                promote_partial(partial, final)
                manifest.update(entry["name"], "verified")
                print(f"verified complete partial {entry['name']}", flush=True)
                continue
        pending.append(entry)
    return pending


def partial_bytes(output: Path, entry: dict) -> int:
    info = require_regular_or_missing(output / f"{entry['name']}.partial")
    return info.st_size if info is not None else 0


def remaining_bytes(output: Path, pending: list[dict]) -> int:
    return sum(entry["size"] - partial_bytes(output, entry) for entry in pending)


def check_capacity(output: Path, needed: int, reserve_gib: float) -> None:
    reserve = int(reserve_gib * 1024**3)
    free = shutil.disk_usage(output).free
    required = needed + reserve
    if free < required:
        raise CacheError(
            f"insufficient disk space: {free} bytes free, {required} required"
        )


def download_one(
    curl: str, output: Path, entry: dict, reserve_gib: float, manifest: Manifest
) -> None:
    partial = output / f"{entry['name']}.partial"
    final = output / entry["name"]
    try:
        require_regular_or_missing(final)
        needed = entry["size"] - partial_bytes(output, entry)
        check_capacity(output, needed, reserve_gib)
        manifest.update(entry["name"], "downloading")
        print(f"downloading {entry['name']}", flush=True)
        result = subprocess.run(curl_command(curl, entry, partial), check=False)
        if result.returncode:
            raise CacheError(
                f"curl failed for {entry['name']} with exit {result.returncode}"
            )
        verify_file(partial, entry)
        promote_partial(partial, final)
    except Exception as exc:
        manifest.update(entry["name"], "failed", str(exc))
        raise
    manifest.update(entry["name"], "verified")
    print(f"verified {entry['name']}", flush=True)


def run(args: argparse.Namespace) -> int:
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
        with ProcessLock(output):
            inventory = validate_inventory(fetch_metadata())
            manifest = Manifest(output, inventory)
            manifest.write()
            print(
                f"inventory valid: {len(inventory)} files, "
                f"{manifest.data['total_bytes']} bytes",
                flush=True,
            )
            try:
                pending = inspect_local_files(output, inventory, manifest)
                check_capacity(output, remaining_bytes(output, pending), args.reserve_gib)
                if not pending:
                    print(
                        f"archive complete: {manifest.data['total_bytes']} bytes",
                        flush=True,
                    )
                    return 0
                curl = shutil.which("curl")
                if curl is None:
                    raise CacheError("curl executable not found")

                failures = []
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=args.workers
                ) as executor:
                    futures = {
                        executor.submit(
                            download_one,
                            curl,
                            output,
                            entry,
                            args.reserve_gib,
                            manifest,
                        ): entry
                        for entry in pending
                    }
                    for future in concurrent.futures.as_completed(futures):
                        entry = futures[future]
                        try:
                            future.result()
                        except Exception as exc:
                            failures.append(f"{entry['name']}: {exc}")
                            print(
                                f"failed {entry['name']}: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                if failures:
                    return 1
                print(
                    f"archive complete: {manifest.data['total_bytes']} bytes",
                    flush=True,
                )
                return 0
            except (CacheError, OSError) as exc:
                manifest.fail(str(exc))
                raise
    except (CacheError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--reserve-gib", type=float, default=20.0)
    args = parser.parse_args(argv)
    if args.reserve_gib < 0:
        parser.error("--reserve-gib must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
