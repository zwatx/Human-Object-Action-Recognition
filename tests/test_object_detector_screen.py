import unittest

from object_detector_screen import (
    choose_fit_threshold,
    evaluate_detector,
    select_best_frame_detection,
)


class ObjectDetectorScreenTests(unittest.TestCase):
    def test_fit_threshold_prefers_best_eligible_macro_f1(self):
        threshold = choose_fit_threshold(
            [0.9, 0.8, 0.7, 0.1, 0.05],
            ["screwdriver", "component", "screwdriver", "component", "component"],
            ["screwdriver", "component", "screwdriver", "screwdriver", "component"],
            minimum_coverage=0.6,
        )
        self.assertEqual(threshold, 0.7)

    def test_gate_requires_macro_recall_and_coverage(self):
        rows = []
        for index in range(10):
            truth = "screwdriver" if index < 5 else "component"
            rows.append(
                {
                    "role": "calibration",
                    "truth": truth,
                    "prediction": truth,
                    "score": 0.9,
                }
            )
        result = evaluate_detector(rows, 0.5)
        self.assertTrue(result["passed"])
        rows[-1]["score"] = 0.1
        rows[-2]["score"] = 0.1
        rows[-3]["score"] = 0.1
        self.assertFalse(evaluate_detector(rows, 0.5)["passed"])

    def test_context_selection_uses_best_score_with_stable_oldest_tie(self):
        rows = [
            {"context_position": 0, "score": 0.4, "prediction": "component"},
            {"context_position": 1, "score": 0.9, "prediction": "screwdriver"},
            {"context_position": 2, "score": 0.9, "prediction": "component"},
            {"context_position": 3, "score": 0.2, "prediction": "component"},
        ]
        selected = select_best_frame_detection(rows)
        self.assertEqual(selected["context_position"], 1)
        self.assertEqual(selected["prediction"], "screwdriver")

        rows[2]["context_position"] = 3
        with self.assertRaisesRegex(ValueError, "out of order"):
            select_best_frame_detection(rows)


if __name__ == "__main__":
    unittest.main()
