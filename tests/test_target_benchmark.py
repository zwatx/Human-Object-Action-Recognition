import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from har.target_benchmark import (
    TARGET_CLASS_IDS,
    classification_metrics,
    cluster_bootstrap,
    exact_mcnemar_pvalue,
    render_html,
    report_csv,
    target_run_ids,
    validate_calibration_recordings,
)


class TargetBenchmarkTests(unittest.TestCase):
    def test_target_runs_split_on_gap_label_and_recording(self):
        runs = target_run_ids(
            np.asarray([10, 11, 13, 14, 15, 16]),
            np.asarray([2, 2, 2, 3, 3, 3]),
            np.asarray(["P13_R01", "P13_R01", "P13_R01", "P13_R01", "P13_R01", "P14_R01"]),
        )
        np.testing.assert_array_equal(runs, [0, 0, 1, 2, 2, 3])

    def test_calibration_recordings_reject_sealed_subjects(self):
        validate_calibration_recordings(np.asarray(["P13_R01", "P14_R01"]))
        with self.assertRaisesRegex(ValueError, "sealed subject"):
            validate_calibration_recordings(np.asarray(["P13_R01", "P15_R01"]))
        with self.assertRaisesRegex(ValueError, "sealed subject"):
            validate_calibration_recordings(np.asarray(["P13_R01", "P02_R01"]))

    def test_metrics_report_action_axes_and_confusion(self):
        labels = np.asarray(TARGET_CLASS_IDS)
        predictions = np.asarray([8, 2, 9, 9])
        metrics = classification_metrics(labels, predictions)
        self.assertEqual(metrics["error_taxonomy"]["wrong_object_same_verb"], 1)
        self.assertEqual(metrics["error_taxonomy"]["wrong_verb_same_object"], 2)
        self.assertEqual(metrics["error_taxonomy"]["correct"], 1)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 4)
        self.assertEqual(metrics["per_class"]["9"]["support"], 1)

    def test_exact_mcnemar_uses_two_sided_binomial_tail(self):
        labels = np.asarray([2, 2, 2, 2])
        left = np.asarray([2, 2, 2, 2])
        right = np.asarray([3, 3, 3, 3])
        self.assertEqual(exact_mcnemar_pvalue(labels, left, right), 0.125)

    def test_bootstrap_is_deterministic_and_stratified(self):
        labels = np.repeat(np.asarray(TARGET_CLASS_IDS), 4)
        runs = np.arange(len(labels))
        predictions = {
            "ordered": labels.copy(),
            "localized_cls": np.roll(labels, 1),
        }
        first = cluster_bootstrap(
            labels, predictions, runs, resamples=100, seed=17
        )
        second = cluster_bootstrap(
            labels, predictions, runs, resamples=100, seed=17
        )
        self.assertEqual(first, second)
        self.assertEqual(first["runs_by_class"], {"2": 4, "3": 4, "8": 4, "9": 4})
        self.assertEqual(
            first["condition_intervals"]["ordered"]["macro_f1"],
            {"low": 1.0, "high": 1.0},
        )

    def test_outputs_are_portable_and_use_generic_language(self):
        metrics = classification_metrics(
            np.asarray(TARGET_CLASS_IDS), np.asarray(TARGET_CLASS_IDS)
        )
        interval = {"low": 1.0, "high": 1.0}
        report = {
            "metrics": {
                name: metrics
                for name in (
                    "ordered",
                    "localized_cls",
                    "temporal_shuffle",
                    "spatial_permutation",
                    "wrong_object",
                )
            },
            "uncertainty": {
                "resamples": 100,
                "runs": 4,
                "condition_intervals": {
                    name: {
                        "accuracy": interval,
                        "macro_f1": interval,
                        **{
                            f"class_{class_id}_f1": interval
                            for class_id in TARGET_CLASS_IDS
                        },
                    }
                    for name in (
                        "ordered",
                        "localized_cls",
                        "temporal_shuffle",
                        "spatial_permutation",
                        "wrong_object",
                    )
                },
            },
            "support": {
                "by_role": {
                    role: {
                        "available_target_updates_by_class": {
                            str(class_id): 1 for class_id in TARGET_CLASS_IDS
                        }
                    }
                    for role in ("fit", "calibration")
                }
            },
            "annotated_segments": {
                "by_role_and_class": {
                    role: {
                        str(class_id): {
                            "count": 1,
                            "total": 1.0,
                            "median": 1.0,
                            "mean": 1.0,
                            "p90": 1.0,
                        }
                        for class_id in TARGET_CLASS_IDS
                    }
                    for role in ("fit", "calibration")
                }
            },
            "scoped_metrics": {
                "subject": {"P13": {"ordered": metrics, "localized_cls": metrics}},
                "recording": {
                    "P13_R01": {"ordered": metrics, "localized_cls": metrics}
                },
            },
            "conclusion": {
                "best_condition_by_macro_f1": "ordered",
                "ordered_minus_localized_cls_macro_f1": 0.0,
            },
        }
        rendered = render_html(report)
        self.assertNotIn("phase", rendered.lower())
        self.assertIn("Take screwdriver", rendered)
        first_csv = report_csv(report)
        self.assertEqual(first_csv, report_csv(report))
        self.assertTrue(first_csv.startswith("section,condition,scope"))


if __name__ == "__main__":
    unittest.main()
