import hashlib
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

from import_model_recovery_evidence import (
    RecoveryImportError,
    _archive_inventory,
)


class ImportModelRecoveryEvidenceTests(unittest.TestCase):
    def test_archive_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.json", "{}")
            with zipfile.ZipFile(archive_path) as archive:
                with self.assertRaisesRegex(RecoveryImportError, "unsafe"):
                    _archive_inventory(
                        archive,
                        max_members=10,
                        max_uncompressed_bytes=1024,
                    )

    def test_archive_rejects_links_duplicates_and_unexpected_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            link_archive = root / "link.zip"
            link = zipfile.ZipInfo("s3_output/baseline_gate.json")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(link_archive, "w") as archive:
                archive.writestr(link, "target")
            with zipfile.ZipFile(link_archive) as archive:
                with self.assertRaisesRegex(RecoveryImportError, "link"):
                    _archive_inventory(
                        archive,
                        max_members=10,
                        max_uncompressed_bytes=1024,
                    )

            duplicate_archive = root / "duplicate.zip"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(duplicate_archive, "w") as archive:
                    archive.writestr("s3_output/baseline_gate.json", "{}")
                    archive.writestr("s3_output/baseline_gate.json", "{}")
            with zipfile.ZipFile(duplicate_archive) as archive:
                with self.assertRaisesRegex(RecoveryImportError, "duplicated"):
                    _archive_inventory(
                        archive,
                        max_members=10,
                        max_uncompressed_bytes=1024,
                    )

            unexpected_archive = root / "unexpected.zip"
            with zipfile.ZipFile(unexpected_archive, "w") as archive:
                archive.writestr("s3_output/run_me.sh", "echo unsafe")
            with zipfile.ZipFile(unexpected_archive) as archive:
                with self.assertRaisesRegex(RecoveryImportError, "unexpected"):
                    _archive_inventory(
                        archive,
                        max_members=10,
                        max_uncompressed_bytes=1024,
                    )

    def test_archive_inventory_hashes_regular_files(self):
        required = {
            "baseline_gate.json": b"{}",
            "campaign_summary.json": b"{}",
            "launch_receipt.json": b"{}",
            "recovery_receipt.json": b"{}",
            "prepared/contract.json": b"{}",
            "prepared/source_data/classes.json": b"[]",
            "prepared/source_data/sequence_index.json": b"{}",
            **{
                f"calibration/seed_{seed}.json": b"{}"
                for seed in range(3)
            },
            **{f"freezes/seed_{seed}.json": b"{}" for seed in range(3)},
        }
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "valid.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for relative, value in required.items():
                    archive.writestr(f"s3_output/{relative}", value)
            with zipfile.ZipFile(archive_path) as archive:
                inventory = _archive_inventory(
                    archive,
                    max_members=20,
                    max_uncompressed_bytes=4096,
                )
        self.assertEqual(set(inventory), set(required))
        self.assertEqual(
            inventory["campaign_summary.json"]["sha256"],
            hashlib.sha256(b"{}").hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
