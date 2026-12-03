import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.local_evidence import require_local_evidence


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("backbone_cache", ROOT / "scripts/build_backbone_ablation_cache.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class BackboneCacheTests(unittest.TestCase):
    def manifest(self):
        return {"rows": 25, "recordings": [
            {"recording": name, "subject": name[:3], "start": i, "stop": i + 1,
             "role": "fit" if name[:3] in builder.FIT else "evaluation"}
            for i, name in enumerate(builder.ALLOWED)
        ]}

    def test_recording_identity_reorders_and_excludes_other_subjects(self):
        names = ["P15_R01", *reversed(builder.ALLOWED), "P16_R01"]
        source = {"X": np.arange(27).reshape(27, 1), "y": np.arange(27)}
        index = {"splits": {"train": [{"recording": name, "start": i, "stop": i + 1}
                                       for i, name in enumerate(names)]}}
        labels = np.arange(25, 0, -1)
        actual = builder.allowed_windows(source, index, self.manifest(), labels)
        np.testing.assert_array_equal(actual[:, 0], labels)
        with self.assertRaisesRegex(ValueError, "label alignment"):
            builder.allowed_windows(source, index, self.manifest(), labels + 1)

    def test_scope_role_and_contiguity_fail_closed(self):
        manifest = self.manifest()
        for key, value in (("recording", "P02_R01"), ("role", "evaluation"), ("start", 1)):
            changed = copy.deepcopy(manifest)
            changed["recordings"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                builder.validate_recordings(changed)

    def test_seed0_full_array_tolerance_rejects_material_drift(self):
        probabilities = np.asarray([[0.2, 0.8], [0.7, 0.3]], dtype="<f4")
        boundaries = np.asarray([0.1, 0.9], dtype="<f4")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probabilities.tofile(root / "skeleton_probabilities.f32")
            boundaries.tofile(root / "boundary_probabilities.f32")
            checks = builder.reconstruction_check(root, probabilities + 1e-7, boundaries, {"atol": 1e-5, "rtol": 1e-5})
            self.assertTrue(all(row["passed"] for row in checks.values()))
            changed = probabilities.copy()
            changed[-1] = changed[-1, ::-1]
            with self.assertRaisesRegex(ValueError, "seed0 reconstruction failed"):
                builder.reconstruction_check(root, changed, boundaries, {"atol": 1e-5, "rtol": 1e-5})

    def test_all_checkpoint_protocols_and_chains_match_frozen_plan(self):
        plan = json.loads((ROOT / "configs/backbone_ablation_20260904.json").read_text())
        require_local_evidence(self, plan["checkpoint_root"])
        for seed in plan["backbone_seeds"]:
            root = ROOT / plan["checkpoint_root"] / f"s{seed}"
            endpoint = json.loads((root / "endpoint/config.json").read_text())
            temporal = json.loads((root / "temporal/config.json").read_text())
            hashes = plan["checkpoint_hashes"][str(seed)]
            builder.validate_models(endpoint, temporal, seed, hashes)
            changed = copy.deepcopy(temporal)
            changed["embedding_config"]["source_checkpoint_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "checkpoint chain"):
                builder.validate_models(endpoint, changed, seed, hashes)
            changed = copy.deepcopy(endpoint)
            changed["protocol"]["final_used_for_training_or_checkpointing"] = True
            with self.assertRaisesRegex(ValueError, "protocol"):
                builder.validate_models(changed, temporal, seed, hashes)


if __name__ == "__main__":
    unittest.main()
