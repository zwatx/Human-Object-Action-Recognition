import copy
import json
import unittest
from pathlib import Path

from check_phase38_manifest import (
    PARTICIPANT_MEDIA,
    participant_media_present,
    validate_manifest,
)
from har.evidence import EvidenceError


ROOT = Path(__file__).resolve().parents[1]
MEDIA_PRESENT = participant_media_present(ROOT)


def validate(manifest):
    return validate_manifest(ROOT, manifest, require_participant_media=MEDIA_PRESENT)


class Phase38ManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "docs/phase38_results_manifest.json").read_text()
        )

    def test_portable_negative_decision_recomputes(self):
        result = validate(self.manifest)
        self.assertEqual(result["decision"], "stop_before_target_fusion_screen")
        self.assertEqual(result["portable_inputs"], 9 if MEDIA_PRESENT else 8)
        self.assertEqual(
            result["participant_media"],
            "validated" if MEDIA_PRESENT else "not_in_checkout",
        )

    def test_participant_media_record_cannot_be_dropped(self):
        changed = copy.deepcopy(self.manifest)
        changed["portable_inputs"] = [
            row for row in changed["portable_inputs"] if row["path"] != PARTICIPANT_MEDIA
        ]
        with self.assertRaisesRegex(EvidenceError, "portable input set drifted"):
            validate_manifest(ROOT, changed, require_participant_media=False)

    def test_positive_subject_claim_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["benchmarks"]["b2_frozen_feature_probe"]["p13_evidence_delta"] = 0.1
        with self.assertRaisesRegex(EvidenceError, "B2 gate"):
            validate(changed)

    def test_promotable_smoke_claim_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["benchmarks"]["b3_target_fusion"][
            "implementation_smoke_benchmark_eligible"
        ] = True
        with self.assertRaisesRegex(EvidenceError, "smoke labeling"):
            validate(changed)

    def test_diagnostic_byte_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        record = next(
            row
            for row in changed["portable_inputs"]
            if row["path"] == "docs/phase38_target_diagnostics.json"
        )
        record["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "artifact drift"):
            validate(changed)


if __name__ == "__main__":
    unittest.main()
