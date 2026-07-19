import copy
import json
import unittest
from pathlib import Path

from har.evidence import EvidenceError
from check_phase29_protected_final_decision import validate_manifest


ROOT = Path(__file__).resolve().parents[1]
PHASE24 = ROOT / "docs/phase24_results_manifest.json"
CONTRACT = ROOT / "docs/inhard_structured_contract_v1.json"
PHASE25 = ROOT / "docs/phase25_results_manifest.json"
PHASE27 = ROOT / "docs/phase27_results_manifest.json"
PHASE28 = ROOT / "docs/phase28_results_manifest.json"


class Phase29ProtectedFinalDecisionTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase29_results_manifest.json").read_text()
        )

    def validate(self, manifest):
        return validate_manifest(
            ROOT,
            manifest,
            phase24_path=PHASE24,
            contract_path=CONTRACT,
            phase25_path=PHASE25,
            phase27_path=PHASE27,
            phase28_path=PHASE28,
        )

    def test_repository_manifest_records_correct_gated_closeout(self):
        self.assertEqual(
            self.validate(self.manifest),
            {
                "passed": 0,
                "failed": 3,
                "protected_final_authorized": False,
                "decision": "close_without_protected_final_evaluation",
            },
        )

    def test_schema_is_strict(self):
        changed = copy.deepcopy(self.manifest)
        changed["unregistered"] = True
        with self.assertRaisesRegex(EvidenceError, "manifest schema drifted"):
            self.validate(changed)

    def test_final_evaluation_authorization_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["protected_final"]["evaluation_authorized"] = True
        with self.assertRaisesRegex(EvidenceError, "cannot authorize"):
            self.validate(changed)

    def test_authorizing_decision_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["decision"] = "authorize_protected_final_evaluation"
        with self.assertRaisesRegex(EvidenceError, "closeout decision drifted"):
            self.validate(changed)

    def test_any_protected_final_access_claim_is_rejected(self):
        for name in (
            "arrays_opened",
            "media_opened",
            "final_evaluation_run",
            "post_final_tuning_performed",
        ):
            with self.subTest(name=name):
                changed = copy.deepcopy(self.manifest)
                changed["protected_final"][name] = True
                with self.assertRaisesRegex(EvidenceError, "cannot authorize"):
                    self.validate(changed)

    def test_failed_workstream_cannot_be_marked_passed(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R8"]["passed"] = True
        with self.assertRaisesRegex(EvidenceError, "R8 outcome drifted"):
            self.validate(changed)

    def test_tracked_phase25_gate_counts_are_exact(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R6"]["gate_checks"] = {
            "passed": 8,
            "failed": 4,
            "total": 12,
        }
        with self.assertRaisesRegex(EvidenceError, "R6 gate checks counts drifted"):
            self.validate(changed)

    def test_phase25_manifest_hash_is_enforced(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R6"]["source"]["manifest_sha256"] = (
            "0" * 64
        )
        with self.assertRaisesRegex(EvidenceError, "R6 source bytes drifted"):
            self.validate(changed)

    def test_phase25_decision_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R6"]["decision"] = "continue_causal_progress"
        with self.assertRaisesRegex(EvidenceError, "tracked Phase 25 outcome drifted"):
            self.validate(changed)

    def test_phase25_frozen_identity_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R6"]["frozen_identity"][
            "boundary_probabilities_identical"
        ] = False
        with self.assertRaisesRegex(EvidenceError, "tracked Phase 25 outcome drifted"):
            self.validate(changed)

    def test_upstream_manifest_hash_is_enforced(self):
        changed = copy.deepcopy(self.manifest)
        changed["workstream_outcomes"]["R9"]["source"]["manifest_sha256"] = (
            "0" * 64
        )
        with self.assertRaisesRegex(EvidenceError, "R9 source bytes drifted"):
            self.validate(changed)

    def test_closeout_cannot_be_called_missing_execution(self):
        changed = copy.deepcopy(self.manifest)
        changed["closeout_interpretation"]["missing_execution"] = True
        with self.assertRaisesRegex(EvidenceError, "closeout decision drifted"):
            self.validate(changed)


if __name__ == "__main__":
    unittest.main()
