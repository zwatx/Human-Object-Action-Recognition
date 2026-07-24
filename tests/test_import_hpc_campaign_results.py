import hashlib
import json
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

from import_hpc_campaign_results import (
    ImportError,
    import_archive,
    safe_extract_zip,
)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_archive(source: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w") as output:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(source))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _artifact_record(path: str, payload: bytes) -> dict:
    return {"path": path, "bytes": len(payload), "sha256": _sha(payload)}


class ImportHpcCampaignResultsTests(unittest.TestCase):
    def test_rejects_path_traversal_without_leaving_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("../escape.json", "{}")
            destination = root / "result"
            with self.assertRaisesRegex(ImportError, "unsafe"):
                import_archive(archive, destination)
            self.assertFalse(destination.exists())
            self.assertFalse((root / "escape.json").exists())

    def test_rejects_symlink_entry_without_leaving_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "symlink.zip"
            link = zipfile.ZipInfo("har_hpc/campaign/link")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr(link, "target")

            destination = root / "result"
            with self.assertRaisesRegex(ImportError, "link is not allowed"):
                import_archive(archive, destination)
            self.assertFalse(destination.exists())

    def test_rejects_archive_over_size_limit_without_leaving_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "oversized.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("har_hpc/campaign/preflight_receipt.json", "{}")

            destination = root / "result"
            with self.assertRaisesRegex(ImportError, "uncompressed-size limit"):
                import_archive(archive, destination, max_uncompressed_gb=0)
            self.assertFalse(destination.exists())

    def test_rejects_duplicate_archive_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "duplicate.zip"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(archive, "w") as output:
                    output.writestr("same.json", "{}")
                    output.writestr("same.json", "{}")
            with self.assertRaisesRegex(ImportError, "duplicated"):
                safe_extract_zip(
                    archive,
                    root / "out",
                    max_uncompressed_bytes=1024,
                )

    def test_rejects_artifact_changed_after_receipt_was_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            campaign = source / "har_hpc" / "campaign"
            _write_json(
                campaign / "preflight_receipt.json", {"artifact_version": 1}
            )
            artifact = campaign / "results" / "endpoint" / "0.bin"
            original = b"original"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(original)
            _write_json(
                campaign / "receipts" / "endpoint" / "0.json",
                {
                    "artifact_version": 1,
                    "command_sha256": "c" * 64,
                    "artifacts": [
                        _artifact_record(
                            "/lustre/har_hpc/campaign/results/endpoint/0.bin",
                            original,
                        )
                    ],
                },
            )
            artifact.write_bytes(b"tampered")
            archive = root / "returned.zip"
            _write_archive(source, archive)

            destination = root / "result"
            with self.assertRaisesRegex(ImportError, "missing or changed"):
                import_archive(archive, destination)
            self.assertFalse(destination.exists())

    def test_rejects_complete_campaign_with_short_receipt_category(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            campaign = source / "har_hpc" / "campaign"
            _write_json(
                campaign / "preflight_receipt.json", {"artifact_version": 1}
            )
            screen = b'{"artifact_version": 1}'
            freeze = (
                b'{"artifact_version": 1, '
                b'"protected_final_authorized": false}'
            )
            (campaign / "screen_results.json").write_bytes(screen)
            (campaign / "winner_freeze.json").write_bytes(freeze)
            _write_json(
                campaign / "campaign_collection.json",
                {
                    "artifact_version": 1,
                    "kind": "har_b40_campaign_collection",
                    "screen": _artifact_record(
                        "/har_hpc/campaign/screen_results.json", screen
                    ),
                    "freeze": _artifact_record(
                        "/har_hpc/campaign/winner_freeze.json", freeze
                    ),
                    "winner_only": [],
                    "complete": True,
                },
            )
            archive = root / "returned.zip"
            _write_archive(source, archive)

            destination = root / "result"
            with self.assertRaisesRegex(
                ImportError, "complete campaign receipt counts drifted"
            ):
                import_archive(archive, destination)
            self.assertFalse(destination.exists())

    def test_imports_complete_negative_campaign_and_validates_all_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source" / "har_hpc" / "campaign"
            source.mkdir(parents=True)
            preflight = {"artifact_version": 1}
            (source / "preflight_receipt.json").write_text(json.dumps(preflight))
            screen = {"artifact_version": 1, "decision": "stop_no_eligible_arm"}
            screen_path = source / "screen_results.json"
            screen_path.write_text(json.dumps(screen))
            freeze = {
                "artifact_version": 1,
                "decision": "stop_no_eligible_arm",
                "protected_final_authorized": False,
            }
            freeze_path = source / "winner_freeze.json"
            freeze_path.write_text(json.dumps(freeze))

            for category, count in {
                "endpoint": 6,
                "embedding": 6,
                "temporal": 36,
                "calibration": 36,
            }.items():
                for index in range(count):
                    artifact = source / "results" / category / f"{index}.bin"
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    payload = f"{category}-{index}".encode()
                    artifact.write_bytes(payload)
                    receipt = source / "receipts" / category / f"{index}.json"
                    receipt.parent.mkdir(parents=True, exist_ok=True)
                    receipt.write_text(
                        json.dumps(
                            {
                                "artifact_version": 1,
                                "command_sha256": "c" * 64,
                                "artifacts": [
                                    {
                                        "path": (
                                            "/lustre/example/har_hpc/campaign/"
                                            f"results/{category}/{index}.bin"
                                        ),
                                        "bytes": len(payload),
                                        "sha256": _sha(payload),
                                    }
                                ],
                            }
                        )
                    )
            collection = {
                "artifact_version": 1,
                "kind": "har_b40_campaign_collection",
                "screen": {
                    "path": "/home/user/har_hpc/campaign/screen_results.json",
                    "bytes": screen_path.stat().st_size,
                    "sha256": _sha(screen_path.read_bytes()),
                },
                "freeze": {
                    "path": "/home/user/har_hpc/campaign/winner_freeze.json",
                    "bytes": freeze_path.stat().st_size,
                    "sha256": _sha(freeze_path.read_bytes()),
                },
                "winner_only": [],
                "promotion": None,
                "complete": True,
            }
            (source / "campaign_collection.json").write_text(json.dumps(collection))
            archive = root / "returned.zip"
            with zipfile.ZipFile(archive, "w") as output:
                for path in sorted((root / "source").rglob("*")):
                    if path.is_file():
                        output.write(path, path.relative_to(root / "source"))

            destination = root / "imported"
            result = import_archive(archive, destination)
            self.assertTrue(result["complete"])
            self.assertEqual(result["receipt_counts"]["temporal"], 36)
            self.assertEqual(result["validated_receipt_artifacts"], 84)
            self.assertTrue((destination / "import_receipt.json").is_file())
            self.assertTrue(
                (
                    destination
                    / "files"
                    / "har_hpc"
                    / "campaign"
                    / "campaign_collection.json"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
