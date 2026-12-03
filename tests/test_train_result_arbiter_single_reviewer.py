import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_result_arbiter_single_reviewer import (
    assert_feature_contract,
    candidate_key,
    canonical_digest,
    canonical_json,
    deterministic_arbitration,
    deterministic_npz,
    exact_row_mapping,
    finalize_manifest,
    metric_set,
    predict_candidate,
    promotion_decision,
    selector_target,
    shuffled_within_recording,
    verify_protocol_and_inputs,
)


class MappingTests(unittest.TestCase):
    def cache(self):
        return {
            "recording": np.array(["P15_R01", "P15_R01", "P16_R01", "P16_R01"]),
            "subject": np.array(["P15", "P15", "P16", "P16"]),
            "causal_update_ordinal": np.array([0, 1, 0, 1]),
            "label": np.array([2, 3, 8, 9]),
        }

    def index(self):
        return {"splits": {"train": [
            {"recording": "P15_R01", "start": 1, "stop": 3},
            {"recording": "P16_R01", "start": 4, "stop": 6},
        ]}}

    def test_exact_mapping(self):
        mapped = exact_row_mapping(
            self.cache(), self.index(), np.array([0, 2, 3, 0, 8, 9]), expected_rows=4
        )
        self.assertEqual(mapped.tolist(), [1, 2, 4, 5])

    def test_duplicate_label_and_order_rejection(self):
        cache = self.cache()
        with self.assertRaisesRegex(ValueError, "labels"):
            exact_row_mapping(cache, self.index(), np.array([0, 2, 0, 0, 8, 9]), expected_rows=4)
        cache["causal_update_ordinal"] = np.array([0, 0, 0, 1])
        with self.assertRaises(ValueError):
            exact_row_mapping(cache, self.index(), np.array([0, 2, 3, 0, 8, 9]), expected_rows=4)


class VerificationTests(unittest.TestCase):
    def test_protocol_role_fails_before_npz_or_pickle_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload.npz"
            payload.write_bytes(b"not-an-npz")
            manifest = root / "manifest.json"
            unsigned = {
                "scientific_provenance_eligible": True,
                "protected_final_included": False,
                "rows": 3357,
                "npz_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            }
            unsigned["manifest_sha256"] = canonical_digest(unsigned)
            manifest.write_bytes(canonical_json(unsigned))
            report = root / "report.json"
            report.write_text('{"calibration_metrics":{"target_accuracy":0.5353535353535354}}')
            protocol = {
                "immutable_preregistration": True,
                "sole_reviewer_waiver": True,
                "training_authorized": False,
                "merger_training_authorized": True,
                "protected_final_accessed": False,
                "run_policy": {
                    "one_shot": True,
                    "relaunch_or_post_held_tuning": False,
                    "output_directory": "outputs/result_arbiter_single_reviewer_20260731",
                },
                "accepted_inputs": {
                    "strict_cache_npz": {"path": "payload.npz", "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(), "role": "x"},
                    "strict_cache_manifest": {
                        "path": "manifest.json",
                        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        "declared_manifest_sha256": unsigned["manifest_sha256"],
                        "role": "x",
                    },
                    "object_report": {"path": "report.json", "sha256": hashlib.sha256(report.read_bytes()).hexdigest(), "role": "x"},
                },
            }
            protocol_path = root / "protocol.json"
            protocol_path.write_bytes(canonical_json(protocol))
            with self.assertRaisesRegex(ValueError, "authorization"):
                verify_protocol_and_inputs(
                    root, protocol_path, hashlib.sha256(protocol_path.read_bytes()).hexdigest()
                )


class FeatureMetricAndSelectionTests(unittest.TestCase):
    def test_no_metadata_or_qa_feature_names(self):
        assert_feature_contract(["strict_probability_0", "full_entropy", "object_quality"])
        for name in ("subject_id", "recording", "qa_annotation", "label", "row_ordinal"):
            with self.assertRaisesRegex(ValueError, "feature matrix"):
                assert_feature_contract([name])

    def test_supported_macro_f1_exact_helper(self):
        labels = np.array([2, 2, 3, 3, 8, 8, 9, 9])
        probabilities = np.zeros((8, 14), np.float32)
        probabilities[np.arange(8), [2, 2, 3, 3, 8, 8, 0, 0]] = 1
        self.assertAlmostEqual(metric_set(labels, probabilities)["target_supported_macro_f1"], 0.75)

    def test_arbitration_strict_boundary_and_object_veto(self):
        strict = np.zeros((2, 14), np.float32)
        full = np.zeros((2, 14), np.float32)
        strict[:, [0, 2]] = [0.1, 0.9]
        full[:, [0, 2]] = [0.7, 0.3]
        obj = np.zeros((2, 14), np.float32)
        obj[:, 2] = [0.65, 0.649]
        result = deterministic_arbitration(strict, full, obj, np.ones(2, bool), 0.0, 0.65)
        self.assertTrue(np.array_equal(result[0], strict[0]))
        self.assertTrue(np.array_equal(result[1], full[1]))
        strict_margin = np.sort(strict[:1], axis=1)[:, -1] - np.sort(strict[:1], axis=1)[:, -2]
        full_margin = np.sort(full[:1], axis=1)[:, -1] - np.sort(full[:1], axis=1)[:, -2]
        boundary = float((strict_margin - full_margin).item())
        equal_margin = deterministic_arbitration(
            strict[:1], full[:1], obj[:1], np.ones(1, bool), boundary, None
        )
        self.assertTrue(np.array_equal(equal_margin[0], full[0]))

    def test_selector_target_and_tie_favor_full(self):
        labels = np.array([0, 0, 1])
        strict = np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1]])
        full = np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
        self.assertEqual(selector_target(labels, strict, full).tolist(), [1, 0, 0])

    def test_selection_tie_break_order(self):
        metrics = {
            "target_accuracy": 0.8,
            "overall_accuracy": 0.85,
            "target_supported_macro_f1": 0.7,
            "overall_macro_f1": 0.6,
            "used_strict": True,
        }
        deterministic = {"family": "deterministic", "threshold": 0.1, "object_use": False, "C": 0.0, "seed": 7}
        selector = {"family": "selector", "C": 0.01, "override_threshold": 0.65, "object_use": False, "seed": 7}
        self.assertGreater(candidate_key(deterministic, metrics), candidate_key(selector, metrics))
        weak = dict(selector, C=0.1)
        self.assertGreater(candidate_key(selector, metrics), candidate_key(weak, metrics))


class FallbackShuffleAndPromotionTests(unittest.TestCase):
    def data(self):
        strict = np.eye(14, dtype=np.float32)[[0, 1, 2, 3]]
        full = np.eye(14, dtype=np.float32)[[1, 1, 2, 2]]
        return {
            "strict": strict,
            "full": full,
            "object": np.zeros((4, 14), np.float32),
            "object_shuffled": np.zeros((4, 14), np.float32),
            "strict_logits": np.log(np.clip(strict, 1e-6, 1)),
            "full_logits": np.log(np.clip(full, 1e-6, 1)),
            "label": np.array([0, 1, 2, 3]),
        }

    def test_missing_skeleton_exact_fallback(self):
        candidate = {"family": "deterministic", "threshold": 0.0, "object_threshold": None, "object_use": False, "C": 0, "seed": 7}
        data = self.data()
        rows = np.arange(4)
        self.assertTrue(np.array_equal(predict_candidate(None, data, rows, candidate, strict_missing=True), data["full"]))
        self.assertTrue(np.array_equal(predict_candidate(None, data, rows, candidate, full_missing=True), data["strict"]))

    def test_object_missing_and_stale_exact_equivalence(self):
        candidate = {"family": "deterministic", "threshold": -0.2, "object_threshold": 0.5, "object_use": True, "C": 0, "seed": 7}
        data = self.data()
        rows = np.arange(4)
        missing = predict_candidate(None, data, rows, candidate, object_mode="missing")
        stale = predict_candidate(None, data, rows, candidate, object_mode="stale")
        self.assertTrue(np.array_equal(missing, stale))

    def test_shuffle_stays_inside_recording(self):
        values = np.arange(24).reshape(6, 4)
        recordings = np.array(["a", "a", "a", "b", "b", "b"])
        result = shuffled_within_recording(values, recordings)
        self.assertEqual({tuple(row) for row in result[:3]}, {tuple(row) for row in values[:3]})
        self.assertEqual({tuple(row) for row in result[3:]}, {tuple(row) for row in values[3:]})

    def test_promotion_boundaries_are_strict_where_registered(self):
        base = {"target_accuracy": 0.80, "overall_accuracy": 0.85}
        pooled = {name: dict(base) for name in (
            "strict_causal_skeleton", "full_context_skeleton", "auxiliary_object_target_action_expert",
            "full_probability_average", "factorized_half", "skeleton_only_learned_calibration_ablation",
            "selected_arbiter_object_shuffled",
        )}
        pooled["selected_arbiter"] = {"target_accuracy": 0.8183673469387756, "overall_accuracy": 0.855}
        per_subject = {
            "P15": {"selected_arbiter": {"target_accuracy": 0.80}},
            "P16": {"selected_arbiter": {"target_accuracy": 0.80}},
        }
        decision = promotion_decision(pooled, per_subject, {"x": True}, True)
        self.assertFalse(decision["promoted"])
        pooled["selected_arbiter"]["target_accuracy"] += 1e-6
        pooled["selected_arbiter_object_shuffled"]["target_accuracy"] = 0.81
        self.assertTrue(promotion_decision(pooled, per_subject, {"x": True}, True)["promoted"])

    def test_deterministic_npz_and_canonical_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arrays = {"b": np.arange(3), "a": np.eye(2, dtype=np.float32)}
            first, second = root / "first.npz", root / "second.npz"
            deterministic_npz(first, arrays)
            deterministic_npz(second, arrays)
            self.assertEqual(hashlib.sha256(first.read_bytes()).digest(), hashlib.sha256(second.read_bytes()).digest())
            report = {"promotion": {"promoted": False}}
            manifest = finalize_manifest(root, report)
            unsigned = dict(manifest)
            declared = unsigned.pop("manifest_sha256")
            self.assertEqual(declared, canonical_digest(unsigned))


if __name__ == "__main__":
    unittest.main()
