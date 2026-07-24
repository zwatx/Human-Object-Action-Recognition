import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).parents[1] / "scripts" / "cache_inhard_archive.py"
SPEC = importlib.util.spec_from_file_location("cache_inhard_archive", SCRIPT)
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)


def official_metadata():
    return {
        "id": cache.RECORD_ID,
        "files": [
            {
                "key": entry["name"],
                "size": entry["size"],
                "checksum": entry["checksum"],
                "links": {"self": entry["url"]},
            }
            for entry in cache.OFFICIAL_INVENTORY
        ],
    }


def small_entry(content=b"archive", name="01-InHARD.7z.001"):
    return {
        "name": name,
        "size": len(content),
        "checksum": f"md5:{hashlib.md5(content).hexdigest()}",
        "url": f"{cache.METADATA_URL}/files/{name}/content",
    }


def try_lock(output, queue):
    try:
        with cache.ProcessLock(Path(output)):
            queue.put("acquired")
    except cache.CacheError:
        queue.put("blocked")


class InventoryTests(unittest.TestCase):
    def test_accepts_exact_official_inventory(self):
        result = cache.validate_inventory(official_metadata())
        self.assertEqual(result, [dict(entry) for entry in cache.ARCHIVE_INVENTORY])
        self.assertEqual(sum(item["size"] for item in result), cache.ARCHIVE_BYTES)
        self.assertNotIn("00-README.txt", [item["name"] for item in result])

    def test_rejects_any_official_metadata_drift(self):
        mutations = [
            ("record", lambda data: data.update(id=1)),
            ("checksum", lambda data: data["files"][1].update(checksum="md5:" + "0" * 32)),
            ("size", lambda data: data["files"][1].update(size=1)),
            ("url", lambda data: data["files"][1]["links"].update(self="http://bad")),
            ("missing", lambda data: data["files"].pop()),
            ("extra", lambda data: data["files"].append({"key": "extra"})),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                data = official_metadata()
                mutate(data)
                with self.assertRaises(cache.CacheError):
                    cache.validate_inventory(data)

    def test_worker_choices_are_hard_bounded(self):
        self.assertEqual(cache.parse_args(["--workers", "1"]).workers, 1)
        self.assertEqual(cache.parse_args(["--workers", "2"]).workers, 2)
        with self.assertRaises(SystemExit):
            cache.parse_args(["--workers", "3"])

    def test_metadata_override_is_not_accepted(self):
        with self.assertRaises(SystemExit):
            cache.parse_args(["--metadata-url", "https://example.test"])


class LocalFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name)
        self.entry = small_entry()
        self.manifest = cache.Manifest(self.output, [self.entry])
        self.manifest.write()

    def tearDown(self):
        self.temporary.cleanup()

    def test_validates_completed_file(self):
        (self.output / self.entry["name"]).write_bytes(b"archive")
        pending = cache.inspect_local_files(
            self.output, [self.entry], self.manifest
        )
        self.assertEqual(pending, [])
        self.assertEqual(self.manifest.data["files"][0]["state"], "verified")

    def test_rejects_symlink_final_and_partial(self):
        target = self.output / "target"
        target.write_bytes(b"archive")
        for suffix in ("", ".partial"):
            with self.subTest(suffix=suffix):
                path = self.output / f"{self.entry['name']}{suffix}"
                path.symlink_to(target)
                with self.assertRaisesRegex(cache.CacheError, "not a regular file"):
                    cache.inspect_local_files(
                        self.output, [self.entry], self.manifest
                    )
                path.unlink()

    def test_complete_valid_partial_promotes_without_curl(self):
        partial = self.output / f"{self.entry['name']}.partial"
        final = self.output / self.entry["name"]
        partial.write_bytes(b"archive")
        with mock.patch.object(cache.subprocess, "run") as run:
            pending = cache.inspect_local_files(
                self.output, [self.entry], self.manifest
            )
        self.assertEqual(pending, [])
        run.assert_not_called()
        self.assertEqual(final.read_bytes(), b"archive")
        self.assertFalse(partial.exists())

    def test_complete_invalid_partial_remains_untouched(self):
        entry = small_entry(b"correct")
        partial = self.output / f"{entry['name']}.partial"
        partial.write_bytes(b"invalid")
        with self.assertRaisesRegex(cache.CacheError, "MD5"):
            cache.inspect_local_files(self.output, [entry], self.manifest)
        self.assertEqual(partial.read_bytes(), b"invalid")
        self.assertFalse((self.output / entry["name"]).exists())

    def test_promotion_never_overwrites_final(self):
        partial = self.output / f"{self.entry['name']}.partial"
        final = self.output / self.entry["name"]
        partial.write_bytes(b"archive")
        final.write_bytes(b"other")
        with self.assertRaisesRegex(cache.CacheError, "refusing to overwrite"):
            cache.promote_partial(partial, final)
        self.assertEqual(final.read_bytes(), b"other")
        self.assertEqual(partial.read_bytes(), b"archive")

    @mock.patch.object(cache.shutil, "disk_usage")
    def test_disk_space_gate_counts_remaining_bytes_and_reserve(self, disk_usage):
        disk_usage.return_value = mock.Mock(free=104)
        cache.check_capacity(self.output, needed=4, reserve_gib=100 / 1024**3)
        disk_usage.return_value = mock.Mock(free=103)
        with self.assertRaisesRegex(cache.CacheError, "insufficient disk space"):
            cache.check_capacity(self.output, needed=4, reserve_gib=100 / 1024**3)

    def test_manifest_lifecycle_is_truthful(self):
        second = small_entry(b"second", "01-InHARD.7z.002")
        manifest = cache.Manifest(self.output, [self.entry, second])
        manifest.write()
        self.assertEqual(
            [item["state"] for item in manifest.data["files"]],
            ["pending", "pending"],
        )
        manifest.update(self.entry["name"], "downloading")
        self.assertEqual(
            [item["state"] for item in manifest.data["files"]],
            ["downloading", "pending"],
        )
        manifest.update(self.entry["name"], "failed", "curl failed")
        self.assertEqual(manifest.data["files"][0]["state"], "failed")
        self.assertEqual(manifest.data["files"][0]["error"], "curl failed")
        manifest.update(self.entry["name"], "verified")
        self.assertEqual(manifest.data["files"][0]["state"], "verified")
        self.assertEqual(manifest.data["files"][0]["error"], None)

    def test_manifest_pins_provenance(self):
        data = json.loads((self.output / cache.MANIFEST_NAME).read_text())
        self.assertEqual(data["record_id"], cache.RECORD_ID)
        self.assertEqual(data["source_url"], cache.METADATA_URL)
        self.assertEqual(data["files"][0]["official_url"], self.entry["url"])

    def test_curl_command_has_resume_retry_and_timeout_flags(self):
        partial = self.output / f"{self.entry['name']}.partial"
        command = cache.curl_command("/usr/bin/curl", self.entry, partial)
        for flag in (
            "--silent",
            "--show-error",
            "--retry",
            "--retry-all-errors",
            "--connect-timeout",
            "--speed-limit",
            "--speed-time",
        ):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--continue-at") + 1], "-")
        self.assertEqual(command[command.index("--output") + 1], str(partial))
        self.assertEqual(command[-1], self.entry["url"])


class ProcessLockTests(unittest.TestCase):
    def test_second_process_fails_without_modifying_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = output / cache.MANIFEST_NAME
            manifest.write_text("existing manifest\n")
            context = multiprocessing.get_context("fork")
            queue = context.Queue()
            with cache.ProcessLock(output):
                process = context.Process(target=try_lock, args=(output, queue))
                process.start()
                process.join(5)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(queue.get(timeout=1), "blocked")
            self.assertEqual(manifest.read_text(), "existing manifest\n")


class DownloadTests(unittest.TestCase):
    def test_capacity_recheck_failure_marks_volume_and_manifest_failed_without_curl(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            entry = small_entry()
            manifest = cache.Manifest(output, [entry])
            manifest.write()

            with (
                mock.patch.object(
                    cache,
                    "check_capacity",
                    side_effect=cache.CacheError("insufficient disk space"),
                ),
                mock.patch.object(cache.subprocess, "run") as run_curl,
            ):
                with self.assertRaisesRegex(
                    cache.CacheError, "insufficient disk space"
                ):
                    cache.download_one(
                        "/usr/bin/curl", output, entry, 20.0, manifest
                    )

            run_curl.assert_not_called()
            saved = json.loads((output / cache.MANIFEST_NAME).read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["files"][0]["state"], "failed")
            self.assertEqual(
                saved["files"][0]["error"], "insufficient disk space"
            )

    def test_transfer_updates_downloading_then_failed_and_rechecks_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            entry = small_entry()
            manifest = cache.Manifest(output, [entry])
            manifest.write()
            snapshots = []
            original_update = manifest.update

            def record_update(name, state, error=None):
                original_update(name, state, error)
                snapshots.append(
                    [item["state"] for item in manifest.data["files"]]
                )

            manifest.update = record_update
            with (
                mock.patch.object(cache, "check_capacity") as capacity,
                mock.patch.object(
                    cache.subprocess,
                    "run",
                    return_value=argparse.Namespace(returncode=9),
                ),
            ):
                with self.assertRaisesRegex(cache.CacheError, "curl failed"):
                    cache.download_one(
                        "/usr/bin/curl", output, entry, 20.0, manifest
                    )
            capacity.assert_called_once_with(output, len(b"archive"), 20.0)
            self.assertEqual(snapshots[0], ["downloading"])
            self.assertEqual(snapshots[-1], ["failed"])


if __name__ == "__main__":
    unittest.main()
