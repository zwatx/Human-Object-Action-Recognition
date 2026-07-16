import unittest

import numpy as np

from har.temporal_rgb import (
    calibrated_probability_fusion,
    shuffled_temporal_rgb_features,
    temporal_rgb_features,
)


class TemporalRGBFeatureTests(unittest.TestCase):
    def setUp(self):
        self.sequences = ({"start": 0, "stop": 3}, {"start": 3, "stop": 6})
        self.rgb = np.array(
            [[1, 0], [0, 1], [2, 1], [0, 2], [2, 0], [1, 3]],
            dtype=np.float32,
        )
        self.availability = np.array([1, 1, 0, 1, 0, 1], dtype=bool)
        self.fresh = np.array([1, 0, 0, 1, 0, 0], dtype=bool)

    def test_features_reset_derived_terms_at_recording_boundaries(self):
        features = temporal_rgb_features(
            self.rgb, self.sequences, self.availability, self.fresh
        )
        self.assertEqual(features.shape, (6, 7))
        np.testing.assert_array_equal(features[[0, 3], 2:5], 0.0)
        np.testing.assert_array_equal(features[1, 2:4], [-1.0, 1.0])
        self.assertAlmostEqual(float(features[1, 4]), 1.0)
        np.testing.assert_array_equal(features[:, -2], self.availability)
        np.testing.assert_array_equal(features[:, -1], self.fresh)

    def test_shuffle_is_deterministic_and_keeps_current_vector_fixed(self):
        first = shuffled_temporal_rgb_features(
            self.rgb,
            self.sequences,
            self.availability,
            self.fresh,
            seed=17,
        )
        second = shuffled_temporal_rgb_features(
            self.rgb,
            self.sequences,
            self.availability,
            self.fresh,
            seed=17,
        )
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:, :2], self.rgb)

    def test_shuffle_uses_only_recent_past_in_the_same_recording(self):
        rgb = np.stack(
            (np.arange(32, dtype=np.float32) + 1, np.ones(32, dtype=np.float32)), axis=1
        )
        sequences = ({"start": 0, "stop": 16}, {"start": 16, "stop": 32})
        features = shuffled_temporal_rgb_features(
            rgb, sequences, np.ones(32), np.ones(32), seed=9
        )
        inferred_history = features[:, :2] - features[:, 2:4]
        for start, stop in ((0, 16), (16, 32)):
            np.testing.assert_array_equal(inferred_history[start], rgb[start])
            for current in range(start + 1, stop):
                candidates = rgb[max(start, current - 12) : current]
                self.assertTrue(np.any(np.all(candidates == inferred_history[current], axis=1)))

    def test_shuffle_recomputes_delta_and_cosine_from_raw_vectors(self):
        features = shuffled_temporal_rgb_features(
            self.rgb,
            self.sequences,
            self.availability,
            self.fresh,
            seed=4,
        )
        history = features[:, :2] - features[:, 2:4]
        for index in (1, 2, 4, 5):
            current = self.rgb[index]
            expected_change = 1.0 - np.dot(current, history[index]) / (
                np.linalg.norm(current) * np.linalg.norm(history[index])
            )
            self.assertAlmostEqual(float(features[index, 4]), float(expected_change), places=6)

    def test_appending_future_updates_does_not_change_existing_features(self):
        prefix_sequences = ({"start": 0, "stop": 3},)
        deterministic_prefix = temporal_rgb_features(
            self.rgb[:3], prefix_sequences, self.availability[:3], self.fresh[:3]
        )
        shuffled_prefix = shuffled_temporal_rgb_features(
            self.rgb[:3], prefix_sequences, self.availability[:3], self.fresh[:3], seed=5
        )
        deterministic_full = temporal_rgb_features(
            self.rgb, self.sequences, self.availability, self.fresh
        )
        shuffled_full = shuffled_temporal_rgb_features(
            self.rgb, self.sequences, self.availability, self.fresh, seed=5
        )
        np.testing.assert_array_equal(deterministic_prefix, deterministic_full[:3])
        np.testing.assert_array_equal(shuffled_prefix, shuffled_full[:3])

    def test_rejects_nonfinite_and_noncontiguous_inputs(self):
        bad = self.rgb.copy()
        bad[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            temporal_rgb_features(bad, self.sequences, self.availability, self.fresh)
        with self.assertRaisesRegex(ValueError, "contiguously"):
            temporal_rgb_features(
                self.rgb,
                ({"start": 0, "stop": 2}, {"start": 3, "stop": 6}),
                self.availability,
                self.fresh,
            )


class TemporalRGBFusionTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = np.array(
            [[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]], dtype=np.float32
        )
        self.rgb = np.array(
            [[0.1, 0.3, 0.6], [0.7, 0.2, 0.1]], dtype=np.float32
        )
        self.skeleton_boundary = np.array([0.2, 0.8], dtype=np.float32)
        self.rgb_boundary = np.array([0.6, 0.4], dtype=np.float32)

    def test_available_rows_use_convex_temperature_calibrated_fusion(self):
        fused, boundary = calibrated_probability_fusion(
            self.skeleton,
            self.rgb,
            self.skeleton_boundary,
            self.rgb_boundary,
            np.ones(2, dtype=bool),
            rgb_weight=0.25,
            skeleton_temperature=2.0,
            rgb_temperature=0.5,
            skeleton_boundary_temperature=2.0,
        )
        skeleton_calibrated = np.sqrt(self.skeleton)
        skeleton_calibrated /= skeleton_calibrated.sum(axis=1, keepdims=True)
        rgb_calibrated = self.rgb**2
        rgb_calibrated /= rgb_calibrated.sum(axis=1, keepdims=True)
        expected = 0.75 * skeleton_calibrated + 0.25 * rgb_calibrated
        np.testing.assert_allclose(fused, expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(fused.sum(axis=1), 1.0)
        skeleton_boundary_calibrated = np.sqrt(
            np.stack((1 - self.skeleton_boundary, self.skeleton_boundary), axis=1)
        )
        skeleton_boundary_calibrated /= skeleton_boundary_calibrated.sum(
            axis=1, keepdims=True
        )
        expected_boundary = (
            0.75 * skeleton_boundary_calibrated[:, 1]
            + 0.25 * self.rgb_boundary
        )
        np.testing.assert_allclose(boundary, expected_boundary, rtol=1e-6, atol=1e-7)

    def test_missing_rgb_is_bit_exact_skeleton_for_classes_and_boundaries(self):
        fused, boundary = calibrated_probability_fusion(
            self.skeleton,
            self.rgb,
            self.skeleton_boundary,
            self.rgb_boundary,
            np.array([False, True]),
            rgb_weight=0.9,
            skeleton_temperature=3.0,
            rgb_temperature=0.25,
            skeleton_boundary_temperature=2.0,
            rgb_boundary_temperature=0.5,
        )
        self.assertTrue(np.array_equal(fused[0], self.skeleton[0]))
        self.assertEqual(fused[0].dtype, self.skeleton.dtype)
        self.assertEqual(boundary[0].tobytes(), self.skeleton_boundary[0].tobytes())

    def test_fusion_rejects_invalid_probability_contracts(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            calibrated_probability_fusion(
                self.skeleton * 0.5,
                self.rgb,
                self.skeleton_boundary,
                self.rgb_boundary,
                np.ones(2),
                rgb_weight=0.5,
            )
        with self.assertRaisesRegex(ValueError, "rgb_weight"):
            calibrated_probability_fusion(
                self.skeleton,
                self.rgb,
                self.skeleton_boundary,
                self.rgb_boundary,
                np.ones(2),
                rgb_weight=1.1,
            )


if __name__ == "__main__":
    unittest.main()
