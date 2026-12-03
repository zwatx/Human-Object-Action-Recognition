import io
import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

import build_hpc_campaign_bundle as bundle


def _data(root: Path, stride: int) -> Path:
    root.mkdir(parents=True)
    (root / "streams").mkdir()
    np.savez_compressed(
        root / "train.npz",
        X=np.zeros((5, 3, 45, 21)),
        y=np.zeros(5),
        boundary=np.zeros(5),
    )
    for name, value in (
        ("classes.json", []),
        ("parents.json", {"parents": [-1]}),
        ("verb_groups.json", {}),
        ("phase16_config.json", {"artifact_version": 1, "window": 45, "stride": stride}),
    ):
        (root / name).write_text(json.dumps(value))
    subjects = ("P01", "P13", "P14", "P15", "P16")
    rows = []
    for index, subject in enumerate(subjects):
        relative = f"streams/{subject}_R01.npz"
        np.savez_compressed(root / relative, gt=np.zeros(2), ends=np.zeros(1))
        rows.append({"recording": f"{subject}_R01", "stream": relative, "start": index, "stop": index + 1})
    (root / "sequence_index.json").write_text(
        json.dumps({"artifact_version": 1, "splits": {"train": rows, "val": [{"recording": "P02_R01"}]}})
    )
    return root


class CampaignPayloadTests(unittest.TestCase):
    def test_launchers_self_locate_and_pin_native_blackwell_runtime(self):
        requirements = (bundle.ROOT / "hpc" / "requirements-campaign.txt").read_text()
        setup = (bundle.ROOT / "hpc" / "setup_campaign_environment.sh").read_text()
        s3_launcher = (bundle.ROOT / "hpc" / "run_s3_campaign.sh").read_text()
        notebook = (bundle.ROOT / "hpc" / "campaign_main.ipynb").read_text()

        self.assertNotIn("torch", requirements)
        self.assertIn("torch==2.12.1", setup)
        self.assertIn("/whl/cu130", setup)
        self.assertIn("BASH_SOURCE[0]", setup)
        self.assertIn('python_bin="${HAR_HPC_PYTHON:-$project_root/.venv/bin/python}"', s3_launcher)
        self.assertNotIn("\n  python ", s3_launcher)
        self.assertIn("from har.evaluate import batched_forward, load_model", s3_launcher)
        self.assertLess(
            s3_launcher.index("aggregate-fusion"),
            s3_launcher.index("collect_s3_results.py"),
        )
        self.assertIn("setup_environment.sh", notebook)
        self.assertIn("'HAR_HPC_PYTHON': str(PYTHON)", notebook)
        self.assertNotIn("RUN_CAMPAIGN", notebook)
        self.assertNotIn("/lustre/nvwulf/home/fangao/zach", notebook)

    def test_payload_redacts_closed_split_and_keeps_both_registered_grids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "payload.tar.gz"
            bundle.build_data_payload({10: _data(root / "d10", 10), 5: _data(root / "d5", 5)}, path)
            bundle.validate_data_payload(path)
            with tarfile.open(path, "r:gz") as archive:
                index = json.load(archive.extractfile("campaign_stride10/sequence_index.json"))
                self.assertTrue(index["protected_final_redacted"])
                self.assertEqual(index["splits"]["val"], [])
                self.assertEqual(
                    [row["recording"] for row in index["splits"]["train"]],
                    ["P01_R01", "P13_R01", "P14_R01"],
                )
                with np.load(
                    io.BytesIO(
                        archive.extractfile(
                            "campaign_stride10/train.npz"
                        ).read()
                    ),
                    allow_pickle=False,
                ) as arrays:
                    self.assertEqual(len(arrays["y"]), 3)
                self.assertNotIn("campaign_stride10/val.npz", archive.getnames())
                self.assertFalse(
                    any(
                        subject in name
                        for name in archive.getnames()
                        for subject in ("P15", "P16")
                    )
                )

    def test_payload_validation_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unsafe.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                value = b"bad"
                info = tarfile.TarInfo("../bad")
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
            with self.assertRaisesRegex(ValueError, "unsafe"):
                bundle.validate_data_payload(path)

    def test_sanitizer_removes_numbered_stage_terms_and_updates_script_names(self):
        value = bundle.sanitize_text("Phase 16 scripts/phase16_train_tcn.py phase16_config.json")
        self.assertNotIn("phase", value.lower())
        self.assertIn("scripts/train_temporal.py", value)
        self.assertIn("data_config.json", value)

    def test_manifest_records_the_s3_run_and_resource_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "main.ipynb").write_text("{}")
            manifest = bundle.bundle_manifest(root, {})
            self.assertEqual(
                manifest["s3_run_matrix"],
                {
                    "joint_bone_velocity_training_runs": 3,
                    "causal_temporal_training_runs": 3,
                    "fusion_seeds": 3,
                    "conditions_per_seed": 6,
                    "protected_final_evaluations": 0,
                },
            )
            self.assertEqual(
                manifest["resource_assumptions"]["minimum_gpu_memory_gb"],
                24,
            )
            self.assertIn(
                "output/campaign_summary.json",
                manifest["s3_output_contract"],
            )
            self.assertIn(
                "s3_results.zip",
                manifest["s3_output_contract"],
            )

    def test_packaged_object_evidence_rebinds_sanitized_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "visibility_annotations.model_assisted.json"
            gate = root / "visibility_gate.json"
            screen = root / "object_detector_screen.json"
            annotations.write_text(json.dumps({"kind": "phase38_annotations"}))
            gate.write_text(json.dumps({"kind": "phase38_gate", "annotation_sha256": "old"}))
            screen.write_text(json.dumps({"passed": False, "visibility_gate_sha256": "old"}))
            destination = root / "packaged"
            bundle.write_object_evidence(screen, destination)
            packaged_gate = json.loads((destination / "visibility_gate.json").read_text())
            packaged_screen = json.loads((destination / "detector_screen.json").read_text())
            self.assertNotIn("phase", (destination / "annotations.json").read_text().lower())
            self.assertEqual(
                packaged_gate["annotation_sha256"],
                hashlib.sha256((destination / "annotations.json").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                packaged_screen["visibility_gate_sha256"],
                hashlib.sha256((destination / "visibility_gate.json").read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
