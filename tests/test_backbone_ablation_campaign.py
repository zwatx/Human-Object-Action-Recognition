import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("backbone_campaign", ROOT / "scripts/run_backbone_ablation_campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "scripts").mkdir()
        for name in campaign.SOURCE_NAMES:
            (self.root / "scripts" / name).write_text("test source")
        self.output = self.root / "outputs/campaign"
        self.payload = self.root / "payload"
        self.payload.mkdir()
        (self.payload / "payload_receipt.json").write_text("{}")

    def execute(self):
        campaign.run_campaign(self.root, self.output, self.payload, "python", "node", 4, 64)

    def test_seed0_process_failure_prevents_all_later_commands(self):
        with patch.object(campaign.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["builder"])) as command:
            with self.assertRaises(subprocess.CalledProcessError):
                self.execute()
        self.assertEqual(command.call_count, 1)
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual((status["state"], status["seed"], status["stage"]), ("failed", 0, "reconstruct"))
        self.assertFalse((self.output / "campaign_manifest.json").exists())

    def test_seed0_false_receipt_prevents_later_commands(self):
        def fake(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.mkdir()
            (output / "reconstruction_receipt.json").write_text(json.dumps({"seed": 0, "reference_arrays_retained_exactly": False}))
        with patch.object(campaign.subprocess, "run", side_effect=fake) as command:
            with self.assertRaisesRegex(ValueError, "prerequisite"):
                self.execute()
        self.assertEqual(command.call_count, 1)
        self.assertEqual(json.loads((self.output / "status.json").read_text())["state"], "failed")

    def test_success_requires_all_nine_stages_and_binds_reports(self):
        def fake(command, **kwargs):
            self.assertIs(kwargs["check"], True)
            output = Path(command[command.index("--output") + 1])
            if "--seed" in command:
                seed = int(command[command.index("--seed") + 1])
                output.mkdir()
                (output / "manifest.json").write_text("{}")
                (output / "reconstruction_receipt.json").write_text(json.dumps({
                    "seed": seed, "reference_arrays_retained_exactly": seed == 0,
                    "seed0_reconstruction": {name: {"passed": True} for name in ("skeleton_probabilities.f32", "boundary_probabilities.f32")},
                    "payload_receipt_sha256": campaign.sha256(self.payload / "payload_receipt.json"),
                    "builder_sha256": campaign.sha256(self.root / "scripts/build_backbone_ablation_cache.py"),
                }))
            else:
                output.write_text("{}")
        with patch.object(campaign.subprocess, "run", side_effect=fake) as command:
            self.execute()
        self.assertEqual(command.call_count, 9)
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual(status["state"], "completed")
        self.assertEqual(len(status["completed"]), 9)
        manifest = json.loads((self.output / "campaign_manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 15)
        with self.assertRaises(FileExistsError):
            self.execute()


if __name__ == "__main__":
    unittest.main()
