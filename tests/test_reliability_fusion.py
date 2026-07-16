import unittest

import torch
import numpy as np

from phase16_train_fusion import delay_rgb
from phase16_eval_fusion import validate_eval_options
from har.reliability_fusion import (
    ReliabilityFusionGate,
    factorized_fusion,
    full_class_fusion,
    reliability_features,
    temperature_scale,
)


class ReliabilityFusionTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = torch.tensor(
            [[0.05, 0.10, 0.20, 0.15, 0.30, 0.20]], dtype=torch.float32
        )
        self.rgb = torch.tensor(
            [[0.05, 0.10, 0.05, 0.35, 0.15, 0.30]], dtype=torch.float32
        )
        self.families = ((2, 3), (4, 5))

    def test_factorized_fusion_preserves_family_and_singleton_mass(self):
        fused = factorized_fusion(self.skeleton, self.rgb, self.families, 1.0)
        self.assertTrue(torch.allclose(fused.sum(1), torch.ones(1)))
        self.assertTrue(torch.equal(fused[:, :2], self.skeleton[:, :2]))
        for family in self.families:
            self.assertTrue(
                torch.allclose(
                    fused[:, family].sum(1), self.skeleton[:, family].sum(1)
                )
            )

    def test_full_fixed_zero_weight_is_exact_skeleton(self):
        self.assertTrue(
            torch.equal(full_class_fusion(self.skeleton, self.rgb, 0.0), self.skeleton)
        )

    def test_missing_rgb_returns_skeleton_exactly(self):
        gate = ReliabilityFusionGate(self.families)
        fused, weights = gate(
            self.skeleton,
            self.rgb,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
        )
        self.assertTrue(torch.equal(fused, self.skeleton))
        self.assertTrue(torch.equal(weights, torch.zeros_like(weights)))

    def test_calibrated_reliability_inputs_do_not_change_skeleton_mass(self):
        gate = ReliabilityFusionGate(self.families)
        calibrated_skeleton = torch.softmax(self.skeleton.log() / 2.0, dim=1)
        fused, _ = gate(
            self.skeleton,
            self.rgb,
            torch.zeros(1),
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            reliability_skeleton_probabilities=calibrated_skeleton,
            reliability_rgb_probabilities=self.rgb,
        )
        self.assertTrue(torch.equal(fused[:, :2], self.skeleton[:, :2]))
        for family in self.families:
            self.assertTrue(
                torch.allclose(
                    fused[:, family].sum(1), self.skeleton[:, family].sum(1)
                )
            )

    def test_reliability_features_are_finite_and_causal_per_update(self):
        features = reliability_features(
            self.skeleton,
            self.rgb,
            self.families[0],
            torch.tensor([0.4]),
            torch.tensor([True]),
            torch.tensor([False]),
            0,
        )
        self.assertEqual(features.shape, (1, 9))
        self.assertTrue(torch.isfinite(features).all())

    def test_temperature_must_be_positive(self):
        self.assertTrue(torch.equal(temperature_scale(self.skeleton, 2.0), self.skeleton / 2))
        with self.assertRaises(ValueError):
            temperature_scale(self.skeleton, 0.0)

    def test_rgb_delay_never_crosses_recording_boundaries(self):
        features = np.arange(6, dtype=np.float32)[:, None]
        available = np.ones(6, dtype=bool)
        fresh = np.ones(6, dtype=bool)
        sequences = [
            {"start": 0, "stop": 3},
            {"start": 3, "stop": 6},
        ]
        delayed, delayed_available, _ = delay_rgb(
            features, available, fresh, sequences, 1
        )
        self.assertEqual(delayed[:, 0].tolist(), [0.0, 0.0, 1.0, 0.0, 3.0, 4.0])
        self.assertEqual(
            delayed_available.tolist(), [False, True, True, False, True, True]
        )

    def test_missing_rgb_is_only_exposed_for_gated_mode(self):
        validate_eval_options("gated", 0.5, True)
        with self.assertRaisesRegex(ValueError, "only for gated"):
            validate_eval_options("rgb", 0.5, True)


if __name__ == "__main__":
    unittest.main()
