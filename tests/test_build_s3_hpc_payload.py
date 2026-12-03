import json
import tempfile
import unittest
from pathlib import Path

from build_s3_hpc_payload import PayloadError, build, validate_payload


ROOT = Path(__file__).resolve().parents[1]


class S3PayloadTests(unittest.TestCase):
    def test_builder_adds_lane_and_manifest_covers_every_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base"
            base.mkdir()
            (base / "launch.sh").write_text("#!/bin/sh\nexit 0\n")
            runtime = base / "src/har"
            runtime.mkdir(parents=True)
            (runtime / "train.py").write_text(
                "OPTIONS='--device --min-epochs --early-stopping-patience --save-state'\n"
            )
            (runtime / "streams.py").write_text("\n")
            (runtime / "evaluate.py").write_text("\n")
            output = root / "payload"
            manifest = build(ROOT, base, output)
            self.assertEqual(
                set(manifest["files"]),
                {
                    "launch.sh",
                    "run_s3_campaign.sh",
                    "scripts/run_appearance_skeleton_screen.mjs",
                    "scripts/s3_campaign.py",
                    "src/har/evaluate.py",
                    "src/har/streams.py",
                    "src/har/train.py",
                },
            )
            self.assertEqual(validate_payload(output), manifest)
            runner = (output / "run_s3_campaign.sh").read_text()
            self.assertIn("for seed in 0 1 2", runner)
            self.assertIn("s3_fusion_report.json", runner)
            self.assertIn('python_bin="$HAR_HPC_PYTHON"', runner)
            self.assertNotIn("\n  python scripts/s3_campaign.py", runner)

    def test_validation_rejects_traversal_unexpected_and_forbidden_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "payload"
            payload.mkdir()
            (payload / "ok.py").write_text("print('ok')\n")
            manifest = {
                "artifact_version": 1,
                "files": {
                    "../escape.py": {"size": 1, "sha256": "0" * 64}
                },
            }
            (payload / "payload_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(PayloadError, "unsafe payload path"):
                validate_payload(payload)

            (payload / "payload_manifest.json").unlink()
            (payload / "README.txt").write_text("instructions\n")
            files = {}
            for path in payload.iterdir():
                files[path.name] = {
                    "size": path.stat().st_size,
                    "sha256": __import__("hashlib").sha256(
                        path.read_bytes()
                    ).hexdigest(),
                }
            (payload / "payload_manifest.json").write_text(json.dumps({
                "artifact_version": 1, "files": files
            }))
            with self.assertRaisesRegex(PayloadError, "documentation artifact"):
                validate_payload(payload)

    def test_validation_rejects_prohibited_terms_and_subject_data(self):
        for name, content, message in (
            ("config.json", '{"mode":"smoke"}', "terminology"),
            ("data.json", '{"subject":"P15"}', "subject data"),
            ("protected_final.npy", "x", "protected-final"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                payload = Path(temporary)
                path = payload / name
                path.write_text(content)
                import hashlib
                manifest = {
                    "artifact_version": 1,
                    "files": {
                        name: {
                            "size": path.stat().st_size,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    },
                }
                (payload / "payload_manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(PayloadError, message):
                    validate_payload(payload)


if __name__ == "__main__":
    unittest.main()
