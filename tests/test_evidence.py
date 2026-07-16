import json
import tempfile
import unittest
from pathlib import Path

from har.evidence import (
    EvidenceError,
    artifact_record,
    atomic_write_json,
    capture_run_environment,
    confined_path,
    validate_artifact_records,
    validate_receipt,
    write_once_json,
    write_receipt_once,
)


class EvidenceHelpersTest(unittest.TestCase):
    def test_confined_path_rejects_absolute_parent_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "inside.json").write_text("{}")
            outside = root.parent / f"{root.name}-outside.json"
            outside.write_text("{}")
            try:
                self.assertEqual(
                    confined_path(root, "inside.json", kind="file"),
                    (root / "inside.json").resolve(),
                )
                for value in (outside, "../outside.json"):
                    with self.assertRaisesRegex(EvidenceError, "repository-relative|escapes"):
                        confined_path(root, value)
                (root / "link.json").symlink_to(outside)
                with self.assertRaisesRegex(EvidenceError, "escapes"):
                    confined_path(root, "link.json")
            finally:
                outside.unlink(missing_ok=True)

    def test_atomic_write_replaces_complete_json_without_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "value.json"
            atomic_write_json(path, {"value": 1})
            atomic_write_json(path, {"value": 2})
            self.assertEqual(json.loads(path.read_text()), {"value": 2})
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_artifact_validation_reports_specific_byte_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "artifact.json"
            artifact.write_text("first")
            record = artifact_record(root, artifact)
            validate_artifact_records(root, [record])
            artifact.write_text("second")
            with self.assertRaisesRegex(EvidenceError, "artifact drift for artifact.json"):
                validate_artifact_records(root, [record])

    def test_claim_and_receipt_are_one_shot_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            claim = root / "claim.json"
            write_once_json(claim, {"status": "claimed"})
            with self.assertRaisesRegex(EvidenceError, "already exists"):
                write_once_json(claim, {"status": "replacement"})
            artifact = root / "result.json"
            artifact.write_text("result")
            receipt = write_receipt_once(
                root / "receipt.json",
                root,
                [artifact],
                details={"selection_inference_count": 1},
            )
            self.assertEqual(validate_receipt(root, receipt), [artifact.resolve()])
            artifact.write_text("tampered")
            with self.assertRaisesRegex(EvidenceError, "artifact drift"):
                validate_receipt(root, receipt)

    def test_environment_capture_is_explicit_and_secret_free(self):
        environment = capture_run_environment()
        self.assertEqual(environment["artifact_version"], 1)
        self.assertIn("python", environment)
        self.assertIn("torch", environment)
        self.assertIn("numpy", environment)
        self.assertEqual(
            set(environment["selected_environment"]),
            set(environment["selected_environment"]) & {
                "PYTHONHASHSEED",
                "CUBLAS_WORKSPACE_CONFIG",
            },
        )


if __name__ == "__main__":
    unittest.main()
