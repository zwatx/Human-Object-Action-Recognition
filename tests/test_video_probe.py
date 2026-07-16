import unittest

import numpy as np

from har.video_probe import causal_clip_indices, context_summary, feasibility_gate


class VideoProbeTests(unittest.TestCase):
    def test_clip_is_strictly_trailing_and_left_padded(self):
        indices, upper = causal_clip_indices(0.5, 0.0, 4, fps=6.0, frames=5)
        np.testing.assert_array_equal(indices, [0, 0, 0, 1, 2])
        self.assertTrue(np.all(upper <= 0.5))

    def test_history_shuffle_keeps_current_but_changes_order_summary(self):
        features = np.arange(20, dtype=np.float32).reshape(10, 2)
        sequences = [{"recording": "P13_R01", "start": 0, "stop": 10}]
        ordered = context_summary(features, sequences)
        shuffled = context_summary(features, sequences, shuffle_history=True)
        np.testing.assert_array_equal(ordered[:, :2], shuffled[:, :2])
        self.assertFalse(np.array_equal(ordered[-1, 2:], shuffled[-1, 2:]))

    def test_every_feasibility_condition_is_required(self):
        ordered = {"frame_macro_f1": 0.3, "f1_50": 0.2}
        shuffled = {"frame_macro_f1": 0.2, "f1_50": 0.18}
        candidate = {
            "frame_macro_f1": 0.33,
            "f1_50": 0.23,
            "causal_extraction_contract": "strict trailing clip",
        }
        subjects = {
            "P13": {"candidate": 0.3, "ordered_cls": 0.2},
            "P14": {"candidate": 0.25, "ordered_cls": 0.2},
        }
        self.assertTrue(feasibility_gate(candidate, ordered, shuffled, subjects)["passed"])
        candidate["f1_50"] = 0.219
        self.assertFalse(feasibility_gate(candidate, ordered, shuffled, subjects)["passed"])


if __name__ == "__main__":
    unittest.main()
