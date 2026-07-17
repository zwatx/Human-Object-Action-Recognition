import copy
import json
import unittest
from pathlib import Path

import numpy as np

from har.structured_contract import (
    ContractError,
    aggregate_component_probabilities,
    eligible_tuple_mask,
    load_contract,
    map_meta_class,
    map_source_annotation,
    validate_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs/inhard_structured_contract_v1.json"


class StructuredContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract(CONTRACT_PATH)

    def test_registered_source_facts_and_mapping_coverage_are_exact(self):
        facts = self.contract["source_facts"]
        self.assertEqual(facts["fine_labels"], 102)
        self.assertEqual(facts["meta_classes"], 13)
        self.assertEqual(facts["fine_labels_with_ambiguous_meta_mapping"], 21)
        self.assertEqual(len({row["source_label"] for row in self.contract["fine_labels"]}), 102)
        self.assertEqual(
            self.contract["evaluation"]["learned_tuple_class_ids"],
            [2, 3, 6, 7, 8, 9, 11, 12],
        )

    def test_exact_fine_label_can_have_multiple_annotated_meta_classes(self):
        row = map_source_annotation(
            self.contract, "[OP020] Put down component"
        )
        self.assertEqual(row["meta_mapping"], "ambiguous")
        self.assertEqual(
            [annotation["meta_num"] for annotation in row["meta_annotations"]],
            [10, 11],
        )
        map_source_annotation(
            self.contract, "[OP020] Put down component", meta_num=10
        )
        with self.assertRaisesRegex(ContractError, "no registered annotation"):
            map_source_annotation(
                self.contract, "[OP020] Put down component", meta_num=4
            )

    def test_unknown_none_and_fixed_actor_are_distinct_and_unscored(self):
        picking = map_meta_class(self.contract, 4)
        background = map_meta_class(self.contract, 13)
        actor = self.contract["fixed_fields"]["actor_role"]
        self.assertEqual(picking["fields"]["object_class"]["value"], "unknown")
        self.assertEqual(picking["fields"]["object_class"]["support"], "unsupported")
        self.assertEqual(background["fields"]["object_class"]["value"], "none")
        self.assertEqual(actor["value"], "worker")
        self.assertFalse(actor["learned"])
        self.assertFalse(actor["scored"])
        np.testing.assert_array_equal(
            eligible_tuple_mask(np.array([2, 0, 4, 13, 12]), self.contract),
            np.array([True, False, False, False, True]),
        )

    def test_multi_participant_label_keeps_singular_object_ambiguous(self):
        row = map_source_annotation(
            self.contract, "[OP010] Screw FIXA1 with B820"
        )
        self.assertEqual(row["object_class"]["value"], "unknown")
        self.assertEqual(row["object_class"]["support"], "ambiguous")
        self.assertEqual(row["task_step"]["support"], "unsupported")

    def test_validator_rejects_missing_mapping_and_scored_fixed_field(self):
        missing = copy.deepcopy(self.contract)
        missing["fine_labels"].pop()
        with self.assertRaisesRegex(ContractError, "exactly 102"):
            validate_contract(missing)

        inflated = copy.deepcopy(self.contract)
        inflated["fixed_fields"]["actor_role"]["scored"] = True
        with self.assertRaisesRegex(ContractError, "unlearned field cannot be scored"):
            validate_contract(inflated)

        bad_participant = copy.deepcopy(self.contract)
        bad_participant["fine_labels"][0]["participants"][0]["support"] = "unsupported"
        with self.assertRaisesRegex(ContractError, "participant schema drifted"):
            validate_contract(bad_participant)

    def test_probability_aggregation_preserves_mass_and_excludes_fixed_objects(self):
        probabilities = np.zeros((2, 14), dtype=np.float64)
        probabilities[0, 2] = 0.6
        probabilities[0, 8] = 0.4
        probabilities[1, 0] = 0.7
        probabilities[1, 13] = 0.3
        result = aggregate_component_probabilities(probabilities, self.contract)
        np.testing.assert_allclose(result["verb_probabilities"].sum(axis=1), 1.0)
        self.assertEqual(
            result["object_values"],
            ["component", "measuring_rod", "screwdriver", "subsystem"],
        )
        self.assertAlmostEqual(result["object_supported_mass"][0], 1.0)
        self.assertAlmostEqual(result["object_supported_mass"][1], 0.0)
        np.testing.assert_allclose(result["object_probabilities"][1], 0.0)

    def test_tracked_json_is_canonical_valid_json(self):
        value = json.loads(CONTRACT_PATH.read_text())
        self.assertEqual(value["contract_id"], "inhard_structured_label_v1")


if __name__ == "__main__":
    unittest.main()
