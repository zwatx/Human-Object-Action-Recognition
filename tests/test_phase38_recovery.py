import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from phase38_recover_visibility_media import (
    CONTEXT_RENDER_PROFILE,
    _install_verified_videos,
    _mismatched_videos,
    _ownership_valid,
    _receipt_complete,
    _release_owned_video,
)
from har.target_visibility import (
    visibility_context_review_id,
    visibility_review_id,
)


class Phase38RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.extracted = self.root / "extracted"
        self.videos = self.root / "videos"
        self.extracted.mkdir()
        self.videos.mkdir()
        self.payload = b"verified development video"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.recording = "P01_R01"
        self.manifest_digest = "m" * 64
        self.manifest = {
            "kind": "phase38_target_visibility_audit",
            "selection_policy": {
                "selection_arrays_opened": False,
                "protected_final_arrays_opened": False,
                "protected_final_media_opened": False,
                "future_frames_opened": False,
            },
            "samples": [
                {
                    "sample_id": "P01_R01-u00001-c2",
                    "recording": self.recording,
                    "role": "fit",
                    "class_id": 2,
                    "cache_update_index": 1,
                    "source": {
                        "video": {
                            "path": "unused/P01_R01.mp4",
                            "sha256": self.digest,
                            "bytes": len(self.payload),
                        }
                    },
                }
            ],
        }
        self.requirements = {
            self.recording: {"expected_sha256": self.digest}
        }

    def tearDown(self):
        self.temporary.cleanup()

    def test_install_verifies_then_marks_recovery_owned_video(self):
        (self.extracted / "P01_R01.mp4").write_bytes(self.payload)
        _install_verified_videos(
            self.manifest,
            self.extracted,
            self.videos,
            [self.recording],
            self.requirements,
            self.manifest_digest,
        )
        self.assertEqual((self.videos / "P01_R01.mp4").read_bytes(), self.payload)
        self.assertTrue(
            _ownership_valid(
                self.videos,
                self.recording,
                self.manifest_digest,
                self.digest,
            )
        )

    def test_install_never_replaces_an_existing_video(self):
        (self.extracted / "P01_R01.mp4").write_bytes(self.payload)
        existing = self.videos / "P01_R01.mp4"
        existing.write_bytes(b"user replacement")
        with self.assertRaisesRegex(RuntimeError, "refusing to replace"):
            _install_verified_videos(
                self.manifest,
                self.extracted,
                self.videos,
                [self.recording],
                self.requirements,
                self.manifest_digest,
            )
        self.assertEqual(existing.read_bytes(), b"user replacement")
        self.assertFalse(
            _ownership_valid(
                self.videos,
                self.recording,
                self.manifest_digest,
                self.digest,
            )
        )

    def test_stale_ownership_never_suppresses_a_hash_mismatch(self):
        mismatch = {"recording": self.recording, "status": "hash_mismatch"}
        self.assertEqual(_mismatched_videos([mismatch]), [mismatch])

    def test_cleanup_never_deletes_a_replaced_owned_video(self):
        (self.extracted / "P01_R01.mp4").write_bytes(self.payload)
        _install_verified_videos(
            self.manifest,
            self.extracted,
            self.videos,
            [self.recording],
            self.requirements,
            self.manifest_digest,
        )
        installed = self.videos / "P01_R01.mp4"
        installed.write_bytes(b"changed after ownership was recorded")
        with self.assertRaisesRegex(RuntimeError, "refusing to delete"):
            _release_owned_video(
                self.videos,
                self.recording,
                self.manifest_digest,
                self.digest,
            )
        self.assertEqual(installed.read_bytes(), b"changed after ownership was recorded")

    def test_portable_media_is_a_resume_receipt(self):
        output = self.root / "portable"
        crops = output / "crops"
        crops.mkdir(parents=True)
        sample = self.manifest["samples"][0]
        review_id = visibility_review_id(sample["sample_id"])
        crop = crops / f"{review_id}.jpg"
        crop.write_bytes(b"portable crop")
        (output / "visibility_review_media.json").write_text(
            json.dumps(
                {
                    "artifact_version": 1,
                    "kind": "phase38_target_visibility_review_media",
                    "audit_manifest_sha256": self.manifest_digest,
                    "crops": [
                        {
                            "sample_id": sample["sample_id"],
                            "review_id": review_id,
                            "path": f"crops/{review_id}.jpg",
                            "sha256": hashlib.sha256(b"portable crop").hexdigest(),
                            "source_video_sha256": self.digest,
                            "no_future_frame": True,
                        }
                    ],
                }
            )
        )
        self.assertTrue(
            _receipt_complete(
                output,
                self.recording,
                [sample],
                self.manifest_digest,
                self.digest,
            )
        )

    def test_context_media_is_a_resume_receipt(self):
        output = self.root / "context"
        crops = output / "context_crops"
        crops.mkdir(parents=True)
        sample = self.manifest["samples"][0]
        review_id = visibility_context_review_id(sample["sample_id"])
        crop = crops / f"{review_id}.jpg"
        crop.write_bytes(b"context crop")
        (output / "visibility_context_review_media.json").write_text(
            json.dumps(
                {
                    "artifact_version": 1,
                    "kind": "target_visibility_context_review_media",
                    "audit_manifest_sha256": self.manifest_digest,
                    "crops": [
                        {
                            "sample_id": sample["sample_id"],
                            "review_id": review_id,
                            "path": f"context_crops/{review_id}.jpg",
                            "sha256": hashlib.sha256(
                                b"context crop"
                            ).hexdigest(),
                            "source_video_sha256": self.digest,
                            "no_future_frame": True,
                        }
                    ],
                }
            )
        )
        self.assertTrue(
            _receipt_complete(
                output,
                self.recording,
                [sample],
                self.manifest_digest,
                self.digest,
                render_profile=CONTEXT_RENDER_PROFILE,
            )
        )


if __name__ == "__main__":
    unittest.main()
