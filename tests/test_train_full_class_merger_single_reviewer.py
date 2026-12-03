import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_full_class_merger_single_reviewer import (
    MERGED_FEATURE_SETS,
    canonical_digest,
    canonical_json,
    causal_boundary_signal,
    deterministic_npz,
    directional_rows,
    enumerate_candidates,
    feature_matrix,
    metric_set,
    pooled_metrics,
    predict_candidate,
    promotion_policy,
    shuffled_within_recording,
    verify_inputs,
)


class IdentityProbabilityModel:
    class Logistic:
        classes_ = np.arange(4)

    named_steps = {"logistic": Logistic()}

    def predict_proba(self, features):
        values = np.exp(features[:, :4] - features[:, :4].max(1, keepdims=True))
        return values / values.sum(1, keepdims=True)


def protocol():
    return {
        "candidate_grid": {
            "blend_strengths": [0.25, 0.5, 0.75, 1.0],
            "logistic_regression_c": [0.01, 0.1, 1.0, 10.0],
            "target_class_weights": [1.0, 2.0, 4.0],
            "seeds": [7],
        },
        "selection": {
            "simplicity_order": [
                "merged_raw_logits",
                "merged_raw_logits_with_row_local_reliability",
                "skeleton_only_calibration_ablation",
                "object_only_ablation",
            ]
        },
    }


def small_data():
    skeleton_logits = np.array([
        [4, 1, 0, 0], [1, 4, 0, 0], [0, 0, 4, 1], [0, 0, 1, 4],
    ], dtype=np.float32)
    object_logits = skeleton_logits[:, ::-1].copy()
    skeleton_probabilities = np.exp(skeleton_logits)
    skeleton_probabilities /= skeleton_probabilities.sum(1, keepdims=True)
    return {
        "label": np.arange(4),
        "subject": np.array(["P15", "P15", "P16", "P16"]),
        "recording": np.array(["P15_R01", "P15_R02", "P16_R01", "P16_R02"]),
        "skeleton_raw_logits": skeleton_logits,
        "object_raw_logits": object_logits,
        "skeleton_probabilities": skeleton_probabilities,
        "object_available": np.ones(4, bool),
        "object_fresh": np.ones(4, bool),
        "object_quality": np.ones(4, np.float32),
        "object_valid": np.ones(4, bool),
        "causal_boundary_signal": np.zeros(4, np.float32),
    }


class ProtocolAndSafetyTests(unittest.TestCase):
    def test_grid_is_exactly_protocol_bound(self):
        candidates = enumerate_candidates(protocol(), MERGED_FEATURE_SETS)
        self.assertEqual(len(candidates), 2 * 4 * 3 * 4)
        self.assertEqual(candidates[0], {
            "feature_set": "merged_raw_logits",
            "c": 0.01,
            "target_class_weight": 1.0,
            "blend_strength": 0.25,
            "seed": 7,
        })
        self.assertEqual(candidates[-1], {
            "feature_set": "merged_raw_logits_with_row_local_reliability",
            "c": 10.0,
            "target_class_weight": 4.0,
            "blend_strength": 1.0,
            "seed": 7,
        })

    def test_forbidden_cache_path_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            forbidden = root / "outputs/oof_prediction_cache_phase38_s0/expert_predictions.npz"
            forbidden.parent.mkdir(parents=True)
            forbidden.write_bytes(b"x")
            protocol_path = root / "protocol.json"
            value = {
                "single_reviewer_waiver": True,
                "user_training_authorized": True,
                "development_training_authorized": True,
                "protected_final_accessed": False,
                "accepted_inputs": {
                    "expert_predictions_npz": {
                        "path": str(forbidden.relative_to(root)),
                        "sha256": hashlib.sha256(b"x").hexdigest(),
                    }
                },
            }
            protocol_path.write_bytes(canonical_json(value))
            with self.assertRaisesRegex(ValueError, "forbidden input path"):
                verify_inputs(root, protocol_path, hashlib.sha256(protocol_path.read_bytes()).hexdigest())

    def test_manifest_protected_final_fails_before_npz_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            npz_path = root / "payload.npz"
            npz_path.write_bytes(b"not an npz")
            manifest = {
                "protected_final_included": True,
                "scientific_provenance_eligible": True,
                "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                "rows": 3357,
                "continuous_rows": True,
            }
            manifest["manifest_sha256"] = canonical_digest(manifest)
            manifest_path.write_bytes(canonical_json(manifest))
            value = {
                "single_reviewer_waiver": True,
                "user_training_authorized": True,
                "development_training_authorized": True,
                "protected_final_accessed": False,
                "accepted_inputs": {
                    "expert_predictions_manifest": {
                        "path": "manifest.json",
                        "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                        "declared_manifest_sha256": manifest["manifest_sha256"],
                    },
                    "expert_predictions_npz": {
                        "path": "payload.npz",
                        "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                    },
                },
            }
            protocol_path = root / "protocol.json"
            protocol_path.write_bytes(canonical_json(value))
            with self.assertRaisesRegex(ValueError, "protected-final"):
                verify_inputs(root, protocol_path, hashlib.sha256(protocol_path.read_bytes()).hexdigest())


class FeaturesSplitsAndControlsTests(unittest.TestCase):
    def test_evaluation_subject_never_enters_fit_selection_or_refit(self):
        data = small_data()
        direction = {
            "train_subject": "P15",
            "evaluation_subject": "P16",
            "inner_fit_recordings": ["P15_R01"],
            "inner_selection_recordings": ["P15_R02"],
            "refit_recordings": ["P15_R01", "P15_R02"],
        }
        fit, selection, refit, held = directional_rows(data, direction)
        for rows in (fit, selection, refit):
            self.assertEqual(set(data["subject"][rows]), {"P15"})
        self.assertEqual(set(data["subject"][held]), {"P16"})

    def test_features_are_row_local_and_exclude_metadata(self):
        data = small_data()
        features = feature_matrix(data, "merged_raw_logits_with_row_local_reliability")
        self.assertEqual(features.shape, (4, 2 * 4 + 8))
        changed = dict(data)
        changed["label"] = data["label"][::-1]
        changed["subject"] = data["subject"][::-1]
        changed["recording"] = data["recording"][::-1]
        self.assertTrue(np.array_equal(
            features,
            feature_matrix(changed, "merged_raw_logits_with_row_local_reliability"),
        ))

    def test_boundary_is_causal_and_shuffle_stays_within_recording(self):
        probabilities = np.eye(5, dtype=np.float32)
        recordings = np.array(["a", "a", "a", "b", "b"])
        boundary = causal_boundary_signal(probabilities, recordings)
        changed = probabilities.copy()
        changed[3:] = changed[3:][::-1]
        self.assertTrue(np.array_equal(
            boundary[:3], causal_boundary_signal(changed, recordings)[:3]
        ))
        values = np.arange(10).reshape(5, 2)
        shuffled = shuffled_within_recording(values, recordings, np.arange(5))
        self.assertEqual({tuple(x) for x in shuffled[:3]}, {tuple(x) for x in values[:3]})
        self.assertEqual({tuple(x) for x in shuffled[3:]}, {tuple(x) for x in values[3:]})

    def test_missing_and_stale_fallback_are_bit_exact(self):
        data = small_data()
        candidate = {
            "feature_set": "merged_raw_logits",
            "blend_strength": 1.0,
        }
        fallback = predict_candidate(
            IdentityProbabilityModel(), candidate, data, np.arange(4),
            valid_override=np.zeros(4, bool),
        )
        self.assertTrue(np.array_equal(fallback, data["skeleton_probabilities"]))


class MetricsSerializationAndPromotionTests(unittest.TestCase):
    def test_pooled_metrics_use_concatenated_predictions(self):
        labels = [np.array([0, 2]), np.array([0, 1, 2])]
        probabilities = [
            np.eye(3, dtype=np.float32)[[0, 0]],
            np.eye(3, dtype=np.float32)[[1, 1, 2]],
        ]
        pooled = pooled_metrics(labels, probabilities)
        direct = metric_set(np.concatenate(labels), np.concatenate(probabilities))
        self.assertEqual(pooled, direct)
        self.assertNotEqual(
            pooled["overall_accuracy"],
            np.mean([metric_set(a, b)["overall_accuracy"] for a, b in zip(labels, probabilities)]),
        )

    def test_deterministic_npz_serialization(self):
        arrays = {"b": np.arange(3), "a": np.eye(2)}
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.npz"
            second = Path(directory) / "second.npz"
            deterministic_npz(first, arrays)
            deterministic_npz(second, arrays)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_promotion_requires_strict_gain_over_every_baseline(self):
        candidate = {"feature_set": "merged_raw_logits"}
        merged = {"target_accuracy": 0.81, "overall_accuracy": 0.69}
        baselines = {
            "original_skeleton_probabilities": {
                "target_accuracy": 0.80, "overall_accuracy": 0.70
            },
            "average": {"target_accuracy": 0.79, "overall_accuracy": 0.68},
        }
        decision = promotion_policy(merged, baselines, candidate)
        self.assertTrue(decision["promotion"])
        self.assertLess(decision["overall_accuracy_tradeoff_vs_skeleton"], 0)
        baselines["average"]["target_accuracy"] = 0.81
        self.assertFalse(promotion_policy(merged, baselines, candidate)["promotion"])


if __name__ == "__main__":
    unittest.main()
