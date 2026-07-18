import copy
import json
import unittest
from pathlib import Path

from har.evidence import EvidenceError
from check_phase28_usefulness_pregate import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


class Phase28UsefulnessPregateTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase28_results_manifest.json").read_text()
        )

    def test_repository_manifest_closes_r9(self):
        self.assertEqual(
            validate_manifest(ROOT, self.manifest),
            {"passed": 0, "failed": 4, "pregate_passes": False},
        )

    def test_manifest_schema_is_strict(self):
        changed = copy.deepcopy(self.manifest)
        changed["unregistered_field"] = True
        with self.assertRaisesRegex(EvidenceError, "manifest schema drifted"):
            validate_manifest(ROOT, changed)

    def test_protected_final_access_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["protocol"]["protected_final_media_opened"] = True
        with self.assertRaisesRegex(EvidenceError, "protected-final contract"):
            validate_manifest(ROOT, changed)

    def test_derived_labels_cannot_masquerade_as_independent_targets(self):
        changed = copy.deepcopy(self.manifest)
        targets = changed["evidence"]["independent_targets"]
        targets.update(
            {
                "exists": True,
                "source_kind": "derived_from_evaluated_structured_fields",
                "provenance_independent_of_model_outputs": True,
                "reviewer_agreement_recorded": True,
                "labeled_examples": 100,
                "decision_labels_present": ["assist", "wait", "avoid", "no_action"],
            }
        )
        with self.assertRaisesRegex(
            EvidenceError, "derived targets cannot satisfy the independent-target gate"
        ):
            validate_manifest(ROOT, changed)

    def test_plumbing_labels_cannot_be_declared_gate_evidence(self):
        changed = copy.deepcopy(self.manifest)
        changed["derived_target_policy"]["may_satisfy_pregate"] = True
        with self.assertRaisesRegex(EvidenceError, "plumbing-only"):
            validate_manifest(ROOT, changed)

    def test_absent_scenario_cannot_claim_reviewer_agreement(self):
        changed = copy.deepcopy(self.manifest)
        changed["evidence"]["expert_scenario_spec"][
            "reviewer_agreement_recorded"
        ] = True
        with self.assertRaisesRegex(EvidenceError, "absent scenario specification"):
            validate_manifest(ROOT, changed)

    def test_gate_count_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["gate_checks"]["passed"] = 1
        changed["gate_checks"]["failed"] = 3
        with self.assertRaisesRegex(EvidenceError, "counts drifted"):
            validate_manifest(ROOT, changed)

    def test_usefulness_evaluation_cannot_be_authorized(self):
        changed = copy.deepcopy(self.manifest)
        changed["usefulness_evaluation_authorized"] = True
        with self.assertRaisesRegex(EvidenceError, "authorization drifted"):
            validate_manifest(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
