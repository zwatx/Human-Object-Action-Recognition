import unittest

import numpy as np

from har.adaptive_cadence import (
    AdaptiveCadencePolicy,
    CadenceThresholds,
    fit_cadence_thresholds,
)


class AdaptiveCadenceTests(unittest.TestCase):
    def test_thresholds_are_fit_from_probability_quantiles(self):
        classes = np.array([[0.9, 0.1], [0.6, 0.4], [0.8, 0.2]])
        boundaries = np.array([0.1, 0.8, 0.4])
        result = fit_cadence_thresholds(classes, boundaries, quantile=0.5)
        self.assertAlmostEqual(result.boundary_probability, 0.4)
        self.assertAlmostEqual(result.class_uncertainty, 0.2)

    def test_burst_is_causal_bounded_and_budgeted(self):
        policy = AdaptiveCadencePolicy(
            CadenceThresholds(0.8, 0.4), base_updates=16
        )
        ends = []
        end = 15
        while end <= 240:
            ends.append(end)
            boundary = 0.9 if end in (15, 135) else 0.0
            policy.observe(end, np.array([0.9, 0.1]), boundary)
            end = policy.next_end(end)
        base = list(range(15, 241, 15))
        self.assertEqual(ends[:7], [15, 20, 25, 30, 35, 40, 45])
        self.assertLessEqual(len(ends), int(len(base) * 1.5))
        self.assertEqual(policy.extra_updates, len(ends) - len(base))

    def test_recent_label_change_triggers_after_observation(self):
        policy = AdaptiveCadencePolicy(
            CadenceThresholds(1.0, 1.0), base_updates=8
        )
        self.assertFalse(policy.observe(15, np.array([0.9, 0.1]), 0.0))
        self.assertEqual(policy.next_end(15), 30)
        self.assertTrue(policy.observe(30, np.array([0.1, 0.9]), 0.0))
        self.assertEqual(policy.next_end(30), 35)


if __name__ == "__main__":
    unittest.main()
