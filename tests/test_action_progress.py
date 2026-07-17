import unittest

import numpy as np
import torch

from har.action_progress import (
    CausalProgressHead,
    apply_isotonic_clock,
    build_progress_features,
    causal_action_age,
    completion_event_metrics,
    decode_completion_events,
    duration_clock,
    fit_isotonic_clock,
    interval_metrics,
    monotonic_progress,
    monotonic_violation_rate,
    progress_head_loss,
    progress_targets,
)


class ActionProgressTests(unittest.TestCase):
    def test_targets_separate_progress_from_completion_event(self):
        gt = np.array([-1, 0, 0, 0, -1, 1, 1, 2, 2], dtype=np.int64)
        result = progress_targets(gt, np.array([1, 3, 4, 6, 8]), fps=2.0)
        np.testing.assert_allclose(
            result["progress"], [0.0, 1.0, np.nan, 1.0, 1.0], equal_nan=True
        )
        np.testing.assert_allclose(
            result["remaining_seconds"], [1.0, 0.0, np.nan, 0.0, 0.0], equal_nan=True
        )
        self.assertEqual(result["completion"].tolist(), [0.0, 0.0, 1.0, 0.0, 1.0])

    def test_causal_age_resets_on_background_and_class_change(self):
        decoded = np.array([3, 0, 0, 1, 1, 3, 1])
        np.testing.assert_allclose(
            causal_action_age(decoded, background_id=3, update_seconds=0.5),
            [0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0],
        )

    def test_duration_and_isotonic_clocks_are_causal_and_bounded(self):
        decoded = np.array([0, 0, 1, 2])
        age = np.array([0.0, 1.0, 0.5, 0.0])
        progress, remaining = duration_clock(
            decoded, age, np.array([2.0, 4.0]), 3.0, background_id=2
        )
        np.testing.assert_allclose(progress, [0.0, 0.5, 0.125, 0.0])
        np.testing.assert_allclose(remaining, [2.0, 1.0, 3.5, 0.0])
        clock = fit_isotonic_clock(
            [0, 1, 2], [0.0, 0.4, 1.0], [2.0, 1.0, 0.0], [True] * 3
        )
        p, r = apply_isotonic_clock([0.5, 1.5], clock)
        self.assertTrue(np.all(np.diff(p) >= 0))
        self.assertTrue(np.all(np.diff(r) <= 0))

    def test_head_outputs_ordered_interval_and_masked_finite_loss(self):
        torch.manual_seed(0)
        model = CausalProgressHead()
        features = torch.randn(6, 143)
        outputs = model(features)
        self.assertTrue(torch.all(outputs[2] <= outputs[0]))
        self.assertTrue(torch.all(outputs[0] <= outputs[3]))
        loss = progress_head_loss(
            outputs,
            torch.linspace(0, 1, 6),
            torch.linspace(2, 0, 6),
            torch.tensor([True, True, True, True, False, False]),
            torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            completion_pos_weight=4.0,
        )
        self.assertTrue(torch.isfinite(loss["loss"]))

    def test_feature_contract_rejects_misalignment(self):
        hidden = np.zeros((3, 128), dtype=np.float32)
        probabilities = np.full((3, 14), 1 / 14, dtype=np.float32)
        result = build_progress_features(hidden, probabilities, np.arange(3))
        self.assertEqual(result.shape, (3, 143))
        with self.assertRaises(ValueError):
            build_progress_features(hidden, probabilities[:2], np.arange(3))

    def test_monotonic_decoder_does_not_cross_action_runs(self):
        values = np.array([0.2, 0.1, 0.8, 0.3, 0.2, 0.9], dtype=np.float32)
        decoded = np.array([0, 0, 0, 1, 1, 2])
        self.assertGreater(monotonic_violation_rate(values, decoded, 2), 0)
        fixed = monotonic_progress(values, decoded, 2)
        np.testing.assert_allclose(fixed, [0.2, 0.2, 0.8, 0.3, 0.3, 0.9])
        self.assertEqual(monotonic_violation_rate(fixed, decoded, 2), 0.0)

    def test_interval_and_completion_metrics_report_counts(self):
        interval = interval_metrics(
            [0.2, 0.8], [0.1, 0.7], [0.3, 0.9], [True, True]
        )
        self.assertEqual(interval["coverage"], 1.0)
        completion = completion_event_metrics(
            np.array([0, 1, 0, 0], dtype=float),
            np.array([0.1, 0.9, 0.2, 0.1]),
        )
        self.assertEqual(completion["f1"], 1.0)

    def test_completion_decoder_rejects_sustained_high_without_recent_rise(self):
        events = decode_completion_events(
            [0.1, 0.8, 0.9, 0.9],
            [0, 0, 0, 3],
            background_id=3,
        )
        self.assertEqual(events.tolist(), [False, False, False, False])

    def test_completion_decoder_requires_active_temporal_exit(self):
        events = decode_completion_events(
            [0.1, 0.8, 0.2],
            [0, 0, 0],
            background_id=3,
        )
        self.assertEqual(events.tolist(), [False, False, False])

    def test_completion_decoder_accepts_previous_update_rise_and_refractory(self):
        events = decode_completion_events(
            [0.1, 0.8, 0.2, 0.8],
            [0, 0, 1, 3],
            background_id=3,
        )
        # The action-to-action exit at update 2 uses the rise at update 1.
        # A new rise/exit at update 3 is suppressed by the one-update refractory.
        self.assertEqual(events.tolist(), [False, False, True, False])


if __name__ == "__main__":
    unittest.main()
