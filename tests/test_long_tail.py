import unittest

import numpy as np
import torch
import torch.nn.functional as F

from har.long_tail import (
    adjust_training_logits,
    build_transition_eligibility,
    build_transition_matrix,
    count_fit_segments,
    previous_endpoint_states,
)


class LongTailTests(unittest.TestCase):
    def test_segment_counts_use_only_supplied_fit_recordings(self):
        fit = [np.array([-1, -1, 0, 0, 1]), np.array([1, 1, -1])]
        held_out = np.array([2, 2, 2])
        counts = count_fit_segments(fit, num_classes=4, background_id=3)
        np.testing.assert_array_equal(counts, [1, 2, 0, 2])
        with_held_out = count_fit_segments(fit + [held_out], 4, 3)
        np.testing.assert_array_equal(with_held_out, [1, 2, 1, 2])

    def test_eligibility_unions_exact_skipped_endpoint_and_diagonal_edges(self):
        timelines = [np.array([0, 0, 1, 1, 2, 2])]
        endpoints = [np.array([0, 2])]
        eligible = build_transition_eligibility(
            timelines, endpoints, num_classes=4, background_id=3
        )
        self.assertTrue(eligible[0, 1])
        self.assertTrue(eligible[1, 2])
        self.assertTrue(eligible[0, 2])  # sparse endpoints skipped class 1
        self.assertTrue(eligible[3, 0])  # recording head begins from background
        np.testing.assert_array_equal(np.diag(eligible), np.ones(4, dtype=bool))
        self.assertFalse(eligible[2, 0])

    def test_transition_matrix_uses_destination_prior_or_max_prior(self):
        eligible = np.eye(3, dtype=bool)
        eligible[0, 1] = True
        matrix = build_transition_matrix(np.array([6, 3, 1]), eligible)
        self.assertEqual(matrix[0, 1], 0.3)
        self.assertEqual(matrix[1, 1], 0.3)
        self.assertEqual(matrix[2, 2], 0.1)
        self.assertEqual(matrix[0, 2], 0.6)
        self.assertEqual(matrix[2, 0], 0.6)

    def test_previous_states_reset_to_background_at_recording_heads(self):
        states = np.array([0, 1, 1, 2, -1])
        recordings = [{"start": 0, "stop": 3}, {"start": 3, "stop": 5}]
        previous = previous_endpoint_states(states, recordings, 3, 4)
        np.testing.assert_array_equal(previous, [3, 0, 1, 3, 2])

    def test_tau_zero_is_exact_cross_entropy_compatible(self):
        logits = torch.tensor([[1.0, -2.0], [0.5, 0.25]], requires_grad=True)
        labels = torch.tensor([0, 1])
        adjusted = adjust_training_logits(
            logits,
            torch.tensor([1, 0]),
            torch.tensor([[0.7, 0.3], [0.2, 0.8]]),
            tau=0,
        )
        self.assertIs(adjusted, logits)
        self.assertTrue(
            torch.equal(
                F.cross_entropy(adjusted, labels),
                F.cross_entropy(logits, labels),
            )
        )

    def test_positive_tau_selects_the_previous_state_row(self):
        logits = torch.zeros((2, 3), dtype=torch.float64)
        original = logits.clone()
        matrix = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
        adjusted = adjust_training_logits(logits, np.array([2, 0]), matrix, tau=0.5)
        expected = 0.5 * torch.log(torch.tensor(matrix[[2, 0]]))
        self.assertTrue(torch.equal(adjusted, expected))
        self.assertTrue(torch.equal(logits, original))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_numpy_float64_transition_matrix_runs_with_float32_mps_logits(self):
        logits = torch.zeros((2, 3), dtype=torch.float32, device="mps")
        matrix = np.full((3, 3), 1 / 3, dtype=np.float64)
        adjusted = adjust_training_logits(logits, np.array([0, 1]), matrix, tau=0.5)
        self.assertEqual(adjusted.device.type, "mps")
        self.assertEqual(adjusted.dtype, torch.float32)
        self.assertTrue(torch.isfinite(adjusted).all().item())

    def test_invalid_shapes_and_class_contracts_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            count_fit_segments([], 3, 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            count_fit_segments([np.array([0, 3])], 3, 2)
        with self.assertRaisesRegex(ValueError, "align"):
            build_transition_eligibility([np.array([0])], [], 3, 2)
        with self.assertRaisesRegex(ValueError, "boolean"):
            build_transition_matrix(np.ones(3), np.eye(3))
        with self.assertRaisesRegex(ValueError, "cover"):
            previous_endpoint_states(
                np.array([0, 1]), [{"start": 0, "stop": 1}], 2, 3
            )
        with self.assertRaisesRegex(ValueError, "align"):
            adjust_training_logits(
                torch.zeros(2, 3), np.array([0]), np.ones((3, 3)), tau=1
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            adjust_training_logits(
                torch.zeros(1, 2),
                np.array([0]),
                np.array([[1.0, 0.0], [1.0, 1.0]]),
                tau=1,
            )


if __name__ == "__main__":
    unittest.main()
