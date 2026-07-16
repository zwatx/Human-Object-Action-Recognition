import copy
import json
import unittest
from pathlib import Path

from har.evidence import EvidenceError
from check_phase16_manifest import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


class Phase16ManifestTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase16_results_manifest.json").read_text()
        )

    def test_repository_manifest_recomputes_positive_decision(self):
        result = validate_manifest(self.manifest)
        self.assertTrue(result["promotion_passes"])
        self.assertEqual(result["seeds"], 3)

    def test_metric_drift_fails_with_specific_error(self):
        changed = copy.deepcopy(self.manifest)
        changed["runs"]["2"]["temporal"]["metrics"]["f1_50"] += 0.01
        with self.assertRaisesRegex(EvidenceError, "candidate mean f1_50 drifted"):
            validate_manifest(changed)

    def test_gate_verdict_cannot_be_flipped(self):
        changed = copy.deepcopy(self.manifest)
        changed["registered_temporal_gate"]["rows"]["f1_50"]["passes"] = False
        with self.assertRaisesRegex(EvidenceError, "gate verdict drifted for f1_50"):
            validate_manifest(changed)

    def test_protected_final_contract_is_required(self):
        changed = copy.deepcopy(self.manifest)
        changed["protocol"]["new_protected_final_selection"] = True
        with self.assertRaisesRegex(EvidenceError, "protected-final contract drifted"):
            validate_manifest(changed)


if __name__ == "__main__":
    unittest.main()
