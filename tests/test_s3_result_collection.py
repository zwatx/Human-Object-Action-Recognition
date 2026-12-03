import json
import tempfile
import unittest
from pathlib import Path

from hpc.collect_s3_results import collect


class S3ResultCollectionTests(unittest.TestCase):
    def test_existing_archive_must_match_current_output_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            report = output / "campaign_summary.json"
            report.write_text(json.dumps({
                "complete": True,
                "protected_final_opened": False,
                "result": "first",
            }) + "\n")
            (output / "model.pt").write_bytes(b"checkpoint")
            destination = root / "s3_results.zip"

            self.assertEqual(collect(output, destination), destination.resolve())
            self.assertEqual(collect(output, destination), destination.resolve())

            report.write_text(json.dumps({
                "complete": True,
                "protected_final_opened": False,
                "result": "changed",
            }) + "\n")
            with self.assertRaisesRegex(
                ValueError,
                "receipt does not match|archive .* does not match",
            ):
                collect(output, destination)

    def test_archive_rejects_extra_or_missing_output_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            (output / "campaign_summary.json").write_text(json.dumps({
                "complete": True,
                "protected_final_opened": False,
            }) + "\n")
            destination = root / "s3_results.zip"
            collect(output, destination)

            (output / "new.json").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "inventory does not match"):
                collect(output, destination)


if __name__ == "__main__":
    unittest.main()
