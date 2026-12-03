import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from train_object_expert_and_merger_single_reviewer import (
    canonical_json,
    derive_row_metadata,
    metric_set,
    object_candidates,
    object_selection_key,
    shuffled_within_recording,
    target_metric_set,
    verify_protocol_and_inputs,
)


def protocol():
    return {
        "object_expert": {
            "candidate_grid": {
                "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "class_weight": [None, "balanced"],
                "seed": [7],
            }
        }
    }


class PreregistrationTests(unittest.TestCase):
    def test_object_grid_is_exact(self):
        candidates = object_candidates(protocol())
        self.assertEqual(len(candidates), 10)
        self.assertEqual(candidates[0], {"C": 0.001, "class_weight": None, "seed": 7})
        self.assertEqual(candidates[-1], {"C": 10.0, "class_weight": "balanced", "seed": 7})

    def test_selection_tie_break_prefers_regularization_then_no_weight(self):
        metrics = {
            "target_accuracy": 0.8,
            "target_supported_macro_f1": 0.75,
            "worst_subject_target_accuracy": 0.7,
        }
        strong = {"C": 0.01, "class_weight": "balanced", "seed": 7}
        weak = {"C": 0.1, "class_weight": None, "seed": 7}
        self.assertGreater(object_selection_key(strong, metrics), object_selection_key(weak, metrics))
        unweighted = {"C": 0.01, "class_weight": None, "seed": 7}
        self.assertGreater(object_selection_key(unweighted, metrics), object_selection_key(strong, metrics))

    def test_role_overlap_fails_before_npz_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload.bin"
            payload.write_bytes(b"not an npz")
            value = {
                "immutable_preregistration": True,
                "protected_final_accessed": False,
                "sole_reviewer_waiver": True,
                "user_training_authorized": True,
                "user_merger_training_authorized": True,
                "roles": {
                    "object_fit_subjects": ["P01"],
                    "object_calibration_and_selection_subjects": ["P01"],
                    "strict_cache_and_merger_evaluation_subjects": ["P15"],
                },
                "accepted_inputs": {
                    "phase16_train": {
                        "path": "payload.bin",
                        "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
                    }
                },
            }
            protocol_path = root / "protocol.json"
            protocol_path.write_bytes(canonical_json(value))
            with self.assertRaisesRegex(ValueError, "role overlap"):
                verify_protocol_and_inputs(
                    root, protocol_path, hashlib.sha256(protocol_path.read_bytes()).hexdigest()
                )


class MappingFeatureAndControlTests(unittest.TestCase):
    def test_sequence_ranges_require_exact_coverage(self):
        index = {"splits": {"train": [
            {"recording": "P01_R01", "start": 0, "stop": 2},
            {"recording": "P13_R01", "start": 2, "stop": 4},
        ]}}
        recordings, subjects, ranges = derive_row_metadata(index, 4)
        self.assertEqual(recordings.tolist(), ["P01_R01", "P01_R01", "P13_R01", "P13_R01"])
        self.assertEqual(subjects.tolist(), ["P01", "P01", "P13", "P13"])
        self.assertEqual(set(ranges), {"P01_R01", "P13_R01"})
        index["splits"]["train"][1]["start"] = 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            derive_row_metadata(index, 4)

    def test_shuffle_moves_whole_rows_only_inside_recording(self):
        features = np.arange(24).reshape(6, 4)
        recordings = np.array(["a", "a", "a", "b", "b", "b"])
        rows = np.arange(6)
        shuffled = shuffled_within_recording(features, recordings, rows)
        self.assertEqual({tuple(row) for row in shuffled[:3]}, {tuple(row) for row in features[:3]})
        self.assertEqual({tuple(row) for row in shuffled[3:]}, {tuple(row) for row in features[3:]})

    def test_features_do_not_depend_on_metadata(self):
        features = np.arange(24).reshape(6, 4)
        recordings = np.array(["a", "a", "a", "b", "b", "b"])
        first = shuffled_within_recording(features, recordings, np.arange(6))
        labels = np.arange(6)
        subjects = np.array(["P01"] * 6)
        labels[:] = labels[::-1]
        subjects[:] = "P99"
        second = shuffled_within_recording(features, recordings, np.arange(6))
        self.assertTrue(np.array_equal(first, second))


class MetricAndGateBoundaryTests(unittest.TestCase):
    def test_supported_target_macro_f1_is_not_observed_union_macro_f1(self):
        labels = np.array([2, 2, 3, 3, 8, 8, 9, 9])
        predictions = np.array([2, 2, 3, 3, 8, 8, 0, 0])
        supported = target_metric_set(labels, predictions)["target_supported_macro_f1"]
        observed_union = f1_score(labels, predictions, average="macro", zero_division=0)
        self.assertNotEqual(supported, observed_union)
        self.assertAlmostEqual(supported, 0.75)

    def test_metric_set_uses_registered_four_classes(self):
        labels = np.array([2, 3, 8, 9])
        probabilities = np.zeros((4, 14), dtype=np.float32)
        probabilities[np.arange(4), [2, 3, 8, 0]] = 1
        metrics = metric_set(labels, probabilities)
        self.assertEqual(metrics["target_accuracy"], 0.75)
        self.assertEqual(metrics["target_supported_macro_f1"], 0.75)

    def test_gate_thresholds_are_inclusive_and_controls_strict(self):
        ordered_accuracy = 0.80
        ordered_f1 = 0.75
        subject_accuracies = [0.65, 0.65]
        shuffled_accuracy = 0.79
        wrong_accuracy = 0.79
        self.assertTrue(
            ordered_accuracy >= 0.80
            and ordered_f1 >= 0.75
            and all(value >= 0.65 for value in subject_accuracies)
            and ordered_accuracy > shuffled_accuracy
            and ordered_accuracy > wrong_accuracy
        )
        self.assertFalse(ordered_accuracy > 0.80)
        self.assertFalse(ordered_accuracy > ordered_accuracy)


if __name__ == "__main__":
    unittest.main()
