import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from har.prediction_cache import (
    SCHEMA_NAME,
    load_prediction_cache,
    save_prediction_cache,
    validate_prediction_cache,
)
from har.reliability_fusion import CausalFactorizedReliabilityStacker
from har.target_fusion import promotion_decision


class PredictionCacheTests(unittest.TestCase):
    def cache(self):
        rows, classes = 3, 4
        arrays = {
            "subject": np.array(["P3", "P3", "P4"]),
            "recording": np.array(["P3_R1", "P3_R1", "P4_R1"]),
            "timestamp": np.array([0.0, 0.5, 0.0]),
            "window_position": np.array([0, 1, 0]),
            "split": np.array(["train", "train", "validation"]),
            "fold": np.array(["f0", "f0", "f1"]),
            "sequence_id": np.array([0, 0, 1]),
            "sequence_start": np.array([0, 0, 0]),
            "sequence_stop": np.array([2, 2, 1]),
            "label": np.array([0, 1, 2]),
            "skeleton_raw_logits": np.zeros((rows, classes), np.float32),
            "skeleton_calibrated_logits": np.zeros((rows, classes), np.float32),
            "object_raw_logits": np.zeros((rows, classes), np.float32),
            "object_calibrated_logits": np.zeros((rows, classes), np.float32),
            "object_available": np.ones(rows, bool),
            "object_fresh": np.ones(rows, bool),
            "object_quality": np.ones(rows, np.float32),
        }
        manifest = {
            "schema": SCHEMA_NAME,
            "schema_version": 1,
            "class_names": ["a", "b", "c", "d"],
            "expert_training_subjects_by_fold": {
                "f0": {"skeleton": ["P1"], "object": ["P2"]},
                "f1": {"skeleton": ["P1"], "object": ["P2"]},
            },
            "source_hashes": {"data": "a" * 64},
            "checkpoint_hashes": {"skeleton": "b" * 64, "object": "c" * 64},
            "protected_final_included": False,
        }
        return arrays, manifest

    def test_round_trip_and_immutable_save(self):
        arrays, manifest = self.cache()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expert_predictions.npz"
            saved = save_prediction_cache(path, arrays, manifest)
            loaded, loaded_manifest = load_prediction_cache(path)
            self.assertEqual(saved, loaded_manifest)
            self.assertTrue(np.array_equal(loaded["label"], arrays["label"]))
            with self.assertRaises(FileExistsError):
                save_prediction_cache(path, arrays, manifest)

    def test_missing_field_and_within_subject_provenance_fail_closed(self):
        arrays, manifest = self.cache()
        del arrays["timestamp"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            validate_prediction_cache(arrays, manifest)
        arrays, manifest = self.cache()
        manifest["expert_training_subjects_by_fold"]["f0"]["object"].append("P3")
        with self.assertRaisesRegex(ValueError, "within-subject leakage"):
            validate_prediction_cache(arrays, manifest)

    def test_blank_row_and_training_provenance_fail_closed(self):
        for field in ("subject", "recording", "split", "fold", "sequence_id"):
            arrays, manifest = self.cache()
            if field == "sequence_id":
                arrays[field] = arrays[field].astype(str)
            arrays[field][0] = " "
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "nonblank"
            ):
                validate_prediction_cache(arrays, manifest)
        for training_subjects in ([" "], ["P1", "P1"]):
            arrays, manifest = self.cache()
            manifest["expert_training_subjects_by_fold"]["f0"]["skeleton"] = (
                training_subjects
            )
            with self.subTest(training_subjects=training_subjects), self.assertRaisesRegex(
                ValueError, "blank or duplicate"
            ):
                validate_prediction_cache(arrays, manifest)

    def test_non_integral_and_non_boolean_fields_fail_closed(self):
        for field in ("label", "window_position", "sequence_start", "sequence_stop"):
            arrays, manifest = self.cache()
            arrays[field] = arrays[field].astype(np.float64)
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "integers"
            ):
                validate_prediction_cache(arrays, manifest)
        for field in ("object_available", "object_fresh"):
            arrays, manifest = self.cache()
            arrays[field] = arrays[field].astype(np.int64)
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "booleans"
            ):
                validate_prediction_cache(arrays, manifest)

    def test_non_monotonic_window_positions_fail_closed(self):
        arrays, manifest = self.cache()
        arrays["window_position"][:2] = [1, 0]
        with self.assertRaisesRegex(ValueError, "window positions must be monotonic"):
            validate_prediction_cache(arrays, manifest)


class CausalStackerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = CausalFactorizedReliabilityStacker(((0, 1), (2, 3)))
        self.skeleton = torch.softmax(torch.randn(1, 8, 6), dim=2)
        self.object = torch.softmax(torch.randn(1, 8, 6), dim=2)
        self.boundary = torch.rand(1, 8)
        self.valid = torch.ones(1, 8, dtype=torch.bool)
        self.quality = torch.ones(1, 8)

    def test_exact_fallback_family_confinement_and_mass(self):
        missing = torch.zeros_like(self.valid)
        fused, weights, residual = self.model(
            self.skeleton, self.object, self.boundary, missing, missing, self.quality
        )
        self.assertTrue(torch.equal(fused, self.skeleton))
        self.assertTrue(torch.equal(weights, torch.zeros_like(weights)))
        self.assertTrue(torch.equal(residual, torch.zeros_like(residual)))
        fused, weights, _ = self.model(
            self.skeleton, self.object, self.boundary, self.valid, self.valid, self.quality
        )
        self.assertLessEqual(float(weights.detach().max()), 0.8)
        self.assertTrue(torch.equal(fused[:, :, 4:], self.skeleton[:, :, 4:]))
        for family in ((0, 1), (2, 3)):
            self.assertTrue(torch.allclose(
                fused[:, :, family].sum(2), self.skeleton[:, :, family].sum(2)
            ))
        self.assertTrue(torch.allclose(fused.sum(2), torch.ones(1, 8)))

    def test_future_cannot_change_past(self):
        with torch.no_grad():
            original = self.model(
                self.skeleton, self.object, self.boundary, self.valid, self.valid, self.quality
            )
            changed = self.object.clone()
            changed[:, 5:] = torch.flip(changed[:, 5:], dims=(1,))
            perturbed = self.model(
                self.skeleton, changed, self.boundary, self.valid, self.valid, self.quality
            )
        for original_value, perturbed_value in zip(original, perturbed):
            self.assertTrue(torch.equal(original_value[:, :5], perturbed_value[:, :5]))

    def test_invalid_and_low_quality_evidence_fall_back_exactly(self):
        invalid = self.object.clone()
        invalid[:, 2] = float("nan")
        low_quality = torch.zeros_like(self.quality)
        for object_values, quality, expected_mask in (
            (invalid, self.quality, torch.tensor([[False, False, True, False, False, False, False, False]])),
            (self.object, low_quality, torch.ones_like(self.valid)),
        ):
            fused, weights, residual = self.model(
                self.skeleton,
                object_values,
                self.boundary,
                self.valid,
                self.valid,
                quality,
            )
            self.assertTrue(torch.equal(fused[expected_mask], self.skeleton[expected_mask]))
            self.assertTrue(torch.equal(weights[expected_mask], torch.zeros_like(weights[expected_mask])))
            self.assertTrue(torch.equal(residual[expected_mask], torch.zeros_like(residual[expected_mask])))


class PromotionPolicyTests(unittest.TestCase):
    def metrics(self, accuracy=0.78, macro=0.73, f1_50=0.60):
        return {
            "event_accuracy": accuracy,
            "event_macro_f1": macro,
            "worst_subject_macro_f1": 0.70,
            "f1_at_50": f1_50,
            "edit": 70.0,
            "background_fp": 0.10,
            "per_class_f1": [0.70] * 4,
            "per_subject_accuracy": [0.75, 0.80],
        }

    def contracts(self):
        return {
            "provenance": True,
            "no_leakage": True,
            "causal": True,
            "exact_fallback": True,
            "controls": True,
            "protected_final_excluded": True,
        }

    def test_promote_review_and_hard_stop(self):
        baseline = self.metrics()
        candidate = self.metrics(0.83, 0.79, 0.64)
        self.assertEqual(
            promotion_decision(
                baseline, candidate, contracts=self.contracts(), bootstrap_probability=0.95
            )["decision"],
            "Promote",
        )
        self.assertEqual(
            promotion_decision(
                baseline, candidate, contracts=self.contracts(), bootstrap_probability=0.80
            )["decision"],
            "Review",
        )
        contracts = self.contracts()
        contracts["causal"] = False
        self.assertEqual(
            promotion_decision(
                baseline, candidate, contracts=contracts, bootstrap_probability=0.99
            )["decision"],
            "Stop",
        )

    def test_primary_boundaries(self):
        baseline = self.metrics(0.75, 0.70)
        below_macro = self.metrics(0.80, 0.749)
        result = promotion_decision(
            baseline,
            below_macro,
            contracts=self.contracts(),
            bootstrap_probability=0.90,
        )
        self.assertFalse(result["target_reached"])
        self.assertFalse(result["primary_gain"])
        self.assertEqual(result["decision"], "Stop")

        headline = self.metrics(0.80, 0.75)
        result = promotion_decision(
            baseline,
            headline,
            contracts=self.contracts(),
            bootstrap_probability=0.90,
        )
        self.assertTrue(result["target_reached"])
        self.assertEqual(result["decision"], "Promote")

        gain_baseline = self.metrics(0.70, 0.60)
        gain_candidate = self.metrics(0.75, 0.65)
        result = promotion_decision(
            gain_baseline,
            gain_candidate,
            contracts=self.contracts(),
            bootstrap_probability=0.90,
        )
        self.assertTrue(result["primary_gain"])
        self.assertEqual(result["decision"], "Promote")

    def test_noise_band_secondary_miss_enters_review(self):
        baseline = self.metrics(0.75, 0.70, 0.60)
        candidate = self.metrics(0.81, 0.76, 0.59)
        result = promotion_decision(
            baseline,
            candidate,
            contracts=self.contracts(),
            bootstrap_probability=0.70,
        )
        self.assertEqual(result["decision"], "Review")
        self.assertIn("f1_at_50", result["secondary_metrics_within_noise_band"])

    def test_material_regression_and_hard_floor_boundaries(self):
        baseline = self.metrics(0.75, 0.70)
        candidate = self.metrics(0.81, 0.76)
        candidate["worst_subject_macro_f1"] = (
            baseline["worst_subject_macro_f1"] - 0.05
        )
        self.assertEqual(
            promotion_decision(
                baseline,
                candidate,
                contracts=self.contracts(),
                bootstrap_probability=0.90,
            )["decision"],
            "Stop",
        )

        for field, boundary, failing in (
            ("per_class_f1", 0.60, 0.599),
            ("per_subject_accuracy", 0.65, 0.649),
        ):
            candidate = self.metrics(0.81, 0.76)
            candidate[field][0] = boundary
            self.assertNotEqual(
                promotion_decision(
                    baseline,
                    candidate,
                    contracts=self.contracts(),
                    bootstrap_probability=0.90,
                )["decision"],
                "Stop",
            )
            candidate[field][0] = failing
            self.assertEqual(
                promotion_decision(
                    baseline,
                    candidate,
                    contracts=self.contracts(),
                    bootstrap_probability=0.90,
                )["decision"],
                "Stop",
            )

    def test_bootstrap_boundaries(self):
        baseline = self.metrics()
        candidate = self.metrics(0.83, 0.79, 0.64)
        self.assertEqual(
            promotion_decision(
                baseline,
                candidate,
                contracts=self.contracts(),
                bootstrap_probability=0.70,
            )["decision"],
            "Review",
        )
        self.assertEqual(
            promotion_decision(
                baseline,
                candidate,
                contracts=self.contracts(),
                bootstrap_probability=0.90,
            )["decision"],
            "Promote",
        )

    def test_exact_zero_quality_gain_enters_review(self):
        baseline = self.metrics(0.75, 0.625, 0.625)
        candidate = self.metrics(0.725, 0.6875, 0.60)
        candidate["worst_subject_macro_f1"] = 0.675
        candidate["background_fp"] = 0.1125
        result = promotion_decision(
            baseline,
            candidate,
            contracts=self.contracts(),
            bootstrap_probability=0.70,
        )
        self.assertEqual(result["quality_gain"], 0.0)
        self.assertTrue(result["primary_gain"])
        self.assertEqual(result["decision"], "Review")


if __name__ == "__main__":
    unittest.main()
