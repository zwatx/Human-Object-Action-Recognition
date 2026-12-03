import unittest

import numpy as np

from har.window_purity import gate_decision, summarize_recording


class WindowPurityTests(unittest.TestCase):
    def test_shorter_window_reduces_mixed_labels_and_preserves_events(self):
        gt = np.array(
            [-1] * 5 + [2] * 20 + [8] * 20 + [-1] * 10,
            dtype=np.int64,
        )
        segments = [
            {"class_id": 2, "start": 5, "end": 24},
            {"class_id": 8, "start": 25, "end": 44},
        ]
        short = summarize_recording(gt, segments, window=10, stride=5)
        long = summarize_recording(gt, segments, window=30, stride=5)
        self.assertLess(
            short["mixed_action_rate"],
            long["mixed_action_rate"],
        )
        self.assertEqual(short["target_event_retention"], 1.0)
        self.assertEqual(short["target_events_retained"], 2)

    def test_background_does_not_make_a_window_mixed_action(self):
        gt = np.array([-1] * 10 + [9] * 15, dtype=np.int64)
        segments = [{"class_id": 9, "start": 10, "end": 24}]
        result = summarize_recording(gt, segments, window=20, stride=5)
        self.assertEqual(result["mixed_action_windows"], 0)
        self.assertEqual(result["per_class"]["9"]["target_windows"], 3)

    def test_gate_requires_all_three_registered_checks(self):
        passing = {
            "windows": {
                "30": {
                    "mixed_action_rate": 0.15,
                    "target_event_retention": 0.96,
                    "short_target_event_retention": 0.95,
                    "per_class": {
                        "9": {"label_purity_ceiling_mean": 0.71}
                    },
                },
                "45": {
                    "mixed_action_rate": 0.20,
                    "target_event_retention": 0.96,
                    "short_target_event_retention": 0.95,
                    "per_class": {
                        "9": {"label_purity_ceiling_mean": 0.60}
                    },
                },
            }
        }
        result = gate_decision(passing)
        self.assertTrue(result["passed"])
        self.assertTrue(result["training_authorized"])

        failing = json_round_trip(passing)
        failing["windows"]["30"]["target_event_retention"] = 0.94
        result = gate_decision(failing)
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["decision"],
            "close_current_data_skeleton_development",
        )


def json_round_trip(value):
    import json

    return json.loads(json.dumps(value))


if __name__ == "__main__":
    unittest.main()
