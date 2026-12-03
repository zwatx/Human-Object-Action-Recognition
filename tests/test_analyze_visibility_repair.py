import unittest

from analyze_visibility_repair import build_analysis
from har.target_visibility import visibility_context_review_id


class AnalyzeVisibilityRepairTests(unittest.TestCase):
    def test_reports_class_and_subject_concentration_without_opening_new_data(self):
        samples = [
            {
                "sample_id": "P13_R01-u00001-c2",
                "recording": "P13_R01",
                "subject": "P13",
                "role": "calibration",
                "class_id": 2,
                "class_label": "take_screwdriver",
            },
            {
                "sample_id": "P14_R01-u00002-c8",
                "recording": "P14_R01",
                "subject": "P14",
                "role": "calibration",
                "class_id": 8,
                "class_label": "take_component",
            },
        ]
        reviews = []
        for sample, decision in zip(samples, ("yes", "no"), strict=True):
            reviews.append(
                {
                    "review_id": visibility_context_review_id(sample["sample_id"]),
                    "status": "completed",
                    "reviewer_type": "human",
                    "object_identifiable": decision,
                }
            )
        analysis = build_analysis(
            {"samples": samples},
            {
                "kind": "target_visibility_context_repair",
                "evidence_level": "human_review_completed",
                "reviews": reviews,
            },
            {
                "visibility_gate": {
                    "status": "failed",
                    "passed": False,
                    "final_decision_counts": {
                        "yes": 1,
                        "no": 1,
                        "uncertain": 0,
                    },
                },
                "object_lane": {"status": "stopped"},
            },
        )
        self.assertEqual(analysis["repair"]["unresolved"], 1)
        self.assertEqual(analysis["concentration"]["component_residual"], 1)
        self.assertEqual(
            analysis["concentration"]["largest_residual_subject"], "P14"
        )
        self.assertFalse(analysis["object_lane"]["detector_run_authorized"])


if __name__ == "__main__":
    unittest.main()
