import unittest
from pathlib import Path

import numpy as np

from har.structured_contract import load_contract
from har.structured_reporting import (
    selective_tuple_metrics,
    structured_calibration_metrics,
    structured_component_metrics,
    support_conditioned_tuple_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


class StructuredReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract(ROOT / "docs/inhard_structured_contract_v1.json")

    def test_fixed_unknown_and_null_fields_cannot_inflate_tuple_metrics(self):
        labels = np.array([2, 3, 0, 4, 13])
        predictions = np.array([2, 8, 0, 4, 13])
        recordings = np.array(["A", "A", "A", "A", "A"])
        result = support_conditioned_tuple_metrics(
            labels, predictions, recordings, self.contract
        )
        self.assertEqual(result["pooled"]["updates"], 2)
        self.assertEqual(result["pooled"]["accuracy"], 0.5)
        self.assertEqual(result["recording_macro"]["eligible_recordings"], 1)

    def test_cross_verb_error_counts_as_tuple_error_not_object_success(self):
        labels = np.array([2, 2])
        predictions = np.array([2, 3])
        recordings = np.array(["A", "A"])
        result = structured_component_metrics(
            labels, predictions, recordings, self.contract
        )
        self.assertEqual(
            result["decomposed_meta_action_tuple"]["pooled"]["accuracy"], 0.5
        )
        self.assertEqual(result["object_diagnostic"]["correct_verb_updates"], 1)
        self.assertEqual(
            result["object_diagnostic"]["object_accuracy_given_correct_verb"], 1.0
        )

    def test_recording_macro_skips_empty_recordings_instead_of_adding_zero(self):
        labels = np.array([2, 3, 0, 4])
        predictions = np.array([2, 8, 0, 4])
        recordings = np.array(["eligible", "eligible", "empty", "empty"])
        result = support_conditioned_tuple_metrics(
            labels, predictions, recordings, self.contract
        )["recording_macro"]
        self.assertEqual(result["eligible_recordings"], 1)
        self.assertEqual(result["excluded_empty_recordings"], 1)
        self.assertEqual(result["accuracy"], 0.5)

    def test_calibration_uses_component_distributions_and_supported_objects_only(self):
        labels = np.array([2, 8, 0])
        probabilities = np.zeros((3, 14), dtype=np.float64)
        probabilities[0, 2] = 0.8
        probabilities[0, 8] = 0.2
        probabilities[1, 8] = 0.75
        probabilities[1, 2] = 0.25
        probabilities[2, 0] = 1.0
        result = structured_calibration_metrics(
            probabilities, labels, self.contract
        )
        self.assertEqual(result["verb"]["updates"], 3)
        self.assertEqual(result["object_given_ground_truth_verb"]["updates"], 2)
        self.assertAlmostEqual(
            result["object_given_ground_truth_verb"]["accuracy"], 1.0
        )

    def test_abstention_reports_coverage_and_effective_correctness(self):
        labels = np.array([2, 3, 8, 0])
        predictions = np.array([2, 8, 8, 0])
        confidence = np.array([0.95, 0.8, 0.6, 1.0])
        result = selective_tuple_metrics(
            labels, predictions, confidence, self.contract
        )
        self.assertEqual(result["eligible_updates"], 3)
        at_09 = next(row for row in result["thresholds"] if row["threshold"] == 0.9)
        self.assertAlmostEqual(at_09["coverage"], 1 / 3)
        self.assertEqual(at_09["selective_accuracy"], 1.0)
        self.assertAlmostEqual(at_09["effective_correctness"], 1 / 3)

    def test_misaligned_inputs_fail(self):
        with self.assertRaisesRegex(ValueError, "align"):
            support_conditioned_tuple_metrics(
                np.array([2]), np.array([2, 3]), np.array(["A"]), self.contract
            )


if __name__ == "__main__":
    unittest.main()
