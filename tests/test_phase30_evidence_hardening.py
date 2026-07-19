import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from check_phase30_evidence_hardening import validate_manifest
from har.evidence import EvidenceError
from har.evidence_hardening import validate_narrative_claims, validate_source_inventory


ROOT = Path(__file__).resolve().parents[1]


class Phase30EvidenceHardeningTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / "docs/phase30_results_manifest.json").read_text())
        self.inventory = json.loads((ROOT / "docs/phase28_source_inventory.json").read_text())
        self.registry = json.loads((ROOT / "docs/phase30_narrative_claims_v1.json").read_text())

    def _copy_narrative_tree(self, root):
        (root / "docs").mkdir()
        for path in set(
            [claim["document"] for claim in self.registry["claims"]]
            + [claim["manifest"] for claim in self.registry["claims"]]
        ):
            source = ROOT / path
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

    def test_repository_package_recomputes(self):
        result = validate_manifest(ROOT, self.manifest)
        self.assertEqual(result["sources"], 5)
        self.assertEqual(result["narrative_claims"], 12)
        self.assertFalse(result["protected_final_opened"])

    def test_registered_proposal_receipt_cannot_be_forged(self):
        changed = copy.deepcopy(self.inventory)
        changed["sources"][0]["receipt"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "proposal receipt drifted"):
            validate_source_inventory(ROOT, changed)

    def test_registered_annotation_receipt_and_schema_cannot_be_forged(self):
        changed = copy.deepcopy(self.inventory)
        changed["sources"][1]["receipt"]["schema_fields"].append("robot_decision")
        with self.assertRaisesRegex(EvidenceError, "annotation receipt drifted"):
            validate_source_inventory(ROOT, changed)

    def test_repository_source_byte_drift_is_rejected(self):
        changed = copy.deepcopy(self.inventory)
        changed["sources"][2]["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "source bytes drifted"):
            validate_source_inventory(ROOT, changed)

    def test_duplicate_claim_id_is_rejected(self):
        changed = copy.deepcopy(self.registry)
        changed["claims"][1]["id"] = changed["claims"][0]["id"]
        with self.assertRaisesRegex(EvidenceError, "duplicate narrative claim"):
            validate_narrative_claims(ROOT, changed)

    def test_bad_json_pointer_is_rejected(self):
        changed = copy.deepcopy(self.registry)
        changed["claims"][0]["pointer"] = "/missing"
        with self.assertRaisesRegex(EvidenceError, "does not resolve"):
            validate_narrative_claims(ROOT, changed)

    def test_visible_narrative_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._copy_narrative_tree(root)
            target = root / "docs/phase26_results.md"
            target.write_text(target.read_text().replace("0.729335", "0.000000"))
            with self.assertRaisesRegex(EvidenceError, "narrative claim drift"):
                validate_narrative_claims(root, self.registry)

    def test_missing_narrative_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._copy_narrative_tree(root)
            target = root / "docs/phase24_results.md"
            target.write_text(
                target.read_text().replace(
                    "<!-- har-claim:start phase24-fine-labels -->", "", 1
                )
            )
            with self.assertRaisesRegex(EvidenceError, "marker set drifted"):
                validate_narrative_claims(root, self.registry)

    def test_duplicate_narrative_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._copy_narrative_tree(root)
            target = root / "docs/phase24_results.md"
            marker = "<!-- har-claim:start phase24-fine-labels -->"
            target.write_text(target.read_text() + "\n" + marker + "102\n")
            with self.assertRaisesRegex(EvidenceError, "marker set drifted"):
                validate_narrative_claims(root, self.registry)

    def test_phase30_input_hash_drift_is_rejected(self):
        changed = copy.deepcopy(self.manifest)
        changed["inputs"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(EvidenceError, "artifact drift"):
            validate_manifest(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
