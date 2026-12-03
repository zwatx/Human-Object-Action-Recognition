import copy
import json
import unittest
from pathlib import Path

from check_phase38_manifest import validate_manifest
from har.evidence import EvidenceError


ROOT = Path(__file__).resolve().parents[1]


class Phase38ManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase38_results_manifest.json").read_text()
        )

    def test_portable_negative_decision_recomputes(self):
        result = validate_manifest(ROOT, self.manifest)
        self.assertEqual(result["decision"], "stop_before_target_fusion_screen")
        self.assertEqual(result["portable_inputs"], 9)

    def test_positive_subject_claim_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["benchmarks"]["b2_frozen_feature_probe"]["p13_evidence_delta"] = 0.1
        with self.assertRaisesRegex(EvidenceError, "B2 gate"):
            validate_manifest(ROOT, changed)

    def test_promotable_smoke_claim_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["benchmarks"]["b3_target_fusion"][
            "implementation_smoke_benchmark_eligible"
        ] = True
        with self.assertRaisesRegex(EvidenceError, "smoke labeling"):
            validate_manifest(ROOT, changed)

    def test_diagnostic_byte_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        record = next(
            row
            for row in changed["portable_inputs"]
            if row["path"] == "docs/phase38_target_diagnostics.json"
        )
        record["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "artifact drift"):
            validate_manifest(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
