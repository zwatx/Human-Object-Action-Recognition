import copy
import json
import unittest
from pathlib import Path

from check_phase38_manifest import PARTICIPANT_MEDIA, participant_media_present
from har.evidence import EvidenceError
from validate_repository import (
    validate_experiment_index,
    validate_phase21_manifest,
    validate_phase22_manifest,
    validate_phase23_manifest,
)


ROOT = Path(__file__).resolve().parents[1]


class RepositoryValidationTest(unittest.TestCase):
    def setUp(self):
        self.index = json.loads((ROOT / "docs/experiment_index.json").read_text())
        self.phase21 = json.loads((ROOT / "docs/phase21_results_manifest.json").read_text())
        self.phase22 = json.loads((ROOT / "docs/phase22_results_manifest.json").read_text())
        self.phase23 = json.loads((ROOT / "docs/phase23_results_manifest.json").read_text())

    def test_repository_experiment_index_is_portable(self):
        absent = (
            frozenset()
            if participant_media_present(ROOT)
            else frozenset({PARTICIPANT_MEDIA})
        )
        result = validate_experiment_index(ROOT, self.index, absent_local_media=absent)
        experiments = self.index["experiments"]
        self.assertEqual(result["experiments"], len(experiments))
        self.assertEqual(
            result["portable_files"] + result["local_media_not_in_checkout"],
            sum(len(row["portable_evidence"]) for row in experiments),
        )
        self.assertEqual(result["local_media_not_in_checkout"], len(absent))

    def test_index_path_escape_is_rejected(self):
        changed = copy.deepcopy(self.index)
        changed["experiments"][0]["inputs"][0] = "../outside.json"
        with self.assertRaisesRegex(EvidenceError, "escapes repository root"):
            validate_experiment_index(ROOT, changed)

    def test_phase21_negative_decision_recomputes_gate_counts(self):
        result = validate_phase21_manifest(self.phase21)
        self.assertGreater(result["failed"], 0)

    def test_phase21_gate_count_drift_is_rejected(self):
        changed = copy.deepcopy(self.phase21)
        changed["gate_checks"]["passed"] += 1
        with self.assertRaisesRegex(EvidenceError, "counts drifted"):
            validate_phase21_manifest(changed)

    def test_phase22_negative_decision_recomputes_gate_counts(self):
        result = validate_phase22_manifest(self.phase22)
        self.assertEqual(result, {"passed": 4, "failed": 2})

    def test_phase22_final_subject_opening_is_rejected(self):
        changed = copy.deepcopy(self.phase22)
        changed["protocol"]["protected_final_opened"] = True
        with self.assertRaisesRegex(EvidenceError, "protected-final"):
            validate_phase22_manifest(changed)

    def test_phase23_negative_decision_recomputes_gate(self):
        result = validate_phase23_manifest(self.phase23)
        self.assertEqual(result, {"passed": 1, "failed": 4})

    def test_phase23_metric_drift_is_rejected(self):
        changed = copy.deepcopy(self.phase23)
        changed["metrics"]["r3d18_fullscene"]["f1_50"] = 0.5
        with self.assertRaisesRegex(EvidenceError, "gate rows"):
            validate_phase23_manifest(changed)

    def test_phase23_selection_opening_is_rejected(self):
        changed = copy.deepcopy(self.phase23)
        changed["protocol"]["selection_subjects_opened"] = ["P15"]
        with self.assertRaisesRegex(EvidenceError, "protected-subject"):
            validate_phase23_manifest(changed)


if __name__ == "__main__":
    unittest.main()
