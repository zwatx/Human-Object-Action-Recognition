import copy
import json
import unittest
from pathlib import Path

from har.evidence import EvidenceError

import check_phase27_object_memory_gate


MANIFEST = Path("docs/phase27_results_manifest.json")


class Phase27GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text())

    def test_canonical_negative_result_is_valid(self):
        result = check_phase27_object_memory_gate.validate_manifest(self.manifest)
        self.assertEqual(
            result, {"passed": 3, "failed": 4, "screen_passes": False}
        )

    def test_extra_manifest_key_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["unregistered"] = True
        with self.assertRaisesRegex(EvidenceError, "manifest schema drifted"):
            check_phase27_object_memory_gate.validate_manifest(changed)

    def test_protected_final_access_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["protocol"]["protected_final_arrays_opened"] = True
        with self.assertRaisesRegex(EvidenceError, "protected-final contract"):
            check_phase27_object_memory_gate.validate_manifest(changed)

    def test_metric_drift_without_recomputed_evidence_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["metrics"]["ordered_memory"]["by_subject"]["P14"][
            "object_accuracy_given_correct_verb"
        ] += 0.01
        changed["metrics"]["ordered_memory"]["by_subject"]["P14"][
            "same_verb_object_confusion"
        ] -= 0.01
        with self.assertRaisesRegex(EvidenceError, "deltas do not match metrics"):
            check_phase27_object_memory_gate.validate_manifest(changed)

    def test_gate_count_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["gate_checks"]["passed"] += 1
        changed["gate_checks"]["failed"] -= 1
        with self.assertRaisesRegex(EvidenceError, "counts drifted"):
            check_phase27_object_memory_gate.validate_manifest(changed)

    def test_stop_decision_cannot_be_flipped(self):
        changed = copy.deepcopy(self.manifest)
        changed["decision"] = "continue_object_memory_bounded_screen"
        with self.assertRaisesRegex(EvidenceError, "decision does not match"):
            check_phase27_object_memory_gate.validate_manifest(changed)

    def test_non_sha_input_hash_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["input_sha256"]["phase25_calibration"] = "not-a-hash"
        with self.assertRaisesRegex(EvidenceError, "not a SHA-256"):
            check_phase27_object_memory_gate.validate_manifest(changed)


if __name__ == "__main__":
    unittest.main()
