import copy
import json
import unittest
from pathlib import Path

from check_phase31_manifest import validate_manifest
from har.evidence import EvidenceError


ROOT = Path(__file__).resolve().parents[1]


class Phase31ResidualLifeTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase31_results_manifest.json").read_text()
        )

    def test_portable_negative_decision_recomputes(self):
        result = validate_manifest(ROOT, self.manifest)
        self.assertEqual(result["passed"], 3)
        self.assertEqual(result["failed"], 9)
        self.assertEqual(result["subjects_passed"], 0)
        self.assertEqual(result["decision"], "stop_at_calibration")

    def test_selection_opening_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["protocol"]["selection_arrays_opened"] = True
        with self.assertRaisesRegex(EvidenceError, "split isolation"):
            validate_manifest(ROOT, changed)

    def test_gate_metric_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["subjects"]["P14"]["candidate"]["remaining_mae_seconds"] = 0.80
        with self.assertRaisesRegex(EvidenceError, "gate rows drifted"):
            validate_manifest(ROOT, changed)

    def test_internal_holdout_leakage_correction_is_bound(self):
        changed = copy.deepcopy(self.manifest)
        changed["internal_holdout"]["progress_relative_improvement"] = 0.2
        with self.assertRaisesRegex(EvidenceError, "internal FIT pre-gate"):
            validate_manifest(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
