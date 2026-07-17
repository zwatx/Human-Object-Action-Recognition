import copy
import json
import unittest
from pathlib import Path

from har.evidence import EvidenceError
from check_phase25_manifest import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


class Phase25ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(
            (ROOT / "docs/phase25_results_manifest.json").read_text()
        )

    def test_registered_negative_decision_recomputes(self):
        self.assertEqual(
            validate_manifest(self.manifest),
            {"passed": 6, "failed": 6, "gate_passes": False},
        )

    def test_final_or_selection_access_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["protocol"]["selection_arrays_opened"] = True
        with self.assertRaisesRegex(EvidenceError, "isolation"):
            validate_manifest(changed)

    def test_gate_count_and_identity_drift_are_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["gate_checks"]["passed"] = 8
        with self.assertRaisesRegex(EvidenceError, "counts"):
            validate_manifest(changed)
        changed = copy.deepcopy(self.manifest)
        changed["frozen_identity"]["class_probabilities_identical"] = False
        with self.assertRaisesRegex(EvidenceError, "identity"):
            validate_manifest(changed)

    def test_completion_decoder_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["completion_decoder"]["refractory_updates"] = 2
        with self.assertRaisesRegex(EvidenceError, "decoder"):
            validate_manifest(changed)


if __name__ == "__main__":
    unittest.main()
