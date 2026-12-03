import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from har.evaluate import object_identity_metrics, plot_confusion, plot_per_class, simulate_online_delay


class EvaluationPlotTests(unittest.TestCase):
    def test_absent_class_keeps_its_taxonomy_position(self):
        truth = np.array([0, 2])
        labels = ["first", "absent", "last"]
        with tempfile.TemporaryDirectory() as temporary:
            matrix = plot_confusion(truth, truth, labels, Path(temporary))
            rows = plot_per_class(truth, truth, labels, [1, 0, 1], Path(temporary))
        np.testing.assert_array_equal(matrix, np.diag([1, 0, 1]))
        self.assertEqual({row["label"]: row["accuracy"] for row in rows},
                         {"first": 1.0, "absent": 0.0, "last": 1.0})

    def test_clip_prefix_uses_actual_time_dimension(self):
        x = torch.arange(64).reshape(1, 1, 64, 1)
        seen = []

        def predict(_model, batch, _device):
            seen.append(int(batch.max()))
            return torch.ones((len(batch), 1))

        with tempfile.TemporaryDirectory() as temporary, patch("har.evaluate.batched_forward", side_effect=predict):
            simulate_online_delay(torch.nn.Identity(), x, torch.zeros(1), None, "cpu", Path(temporary))
        self.assertEqual(seen[:2], [5, 11])
        self.assertEqual(seen[-1], 63)


class ObjectIdentityMetricsTests(unittest.TestCase):
    labels = ["take_a", "take_b", "put_a", "put_b", "other"]
    groups = {
        "take": ["take_a", "take_b"],
        "put": ["put_a", "put_b"],
    }

    def metrics(self, y_true, y_pred, groups=None):
        return object_identity_metrics(
            np.asarray(y_true),
            np.asarray(y_pred),
            self.labels,
            groups=self.groups if groups is None else groups,
        )

    def test_same_family_error_is_object_confusion_not_cross_verb(self):
        metrics = self.metrics([0], [1])

        self.assertEqual(metrics["take"]["n"], 1)
        self.assertEqual(metrics["take"]["verb_recall"], 1.0)
        self.assertEqual(metrics["take"]["object_acc_given_verb"], 0.0)
        self.assertEqual(metrics["take"]["object_confusion_rate"], 1.0)
        self.assertEqual(metrics["pooled"]["object_confusion_rate"], 1.0)
        self.assertEqual(metrics["pooled"]["cross_verb_rate"], 0.0)

    def test_grouped_cross_verb_error_is_not_object_confusion(self):
        metrics = self.metrics([0], [2])

        self.assertEqual(metrics["take"]["verb_recall"], 0.0)
        self.assertEqual(metrics["take"]["object_confusion_rate"], 0.0)
        self.assertEqual(metrics["pooled"]["object_confusion_rate"], 0.0)
        self.assertEqual(metrics["pooled"]["cross_verb_rate"], 1.0)

    def test_grouped_to_ungrouped_error_is_the_partition_remainder(self):
        metrics = self.metrics([0], [4])

        pooled = metrics["pooled"]
        self.assertEqual(pooled["verb_recall"], 0.0)
        self.assertEqual(pooled["object_confusion_rate"], 0.0)
        self.assertEqual(pooled["cross_verb_rate"], 0.0)
        self.assertEqual(pooled["takeput_supergroup_confusion_rate"], 0.0)

    def test_legacy_supergroup_combines_within_and_between_group_errors(self):
        metrics = self.metrics(
            [0, 0, 0],
            [1, 2, 4],
        )

        pooled = metrics["pooled"]
        self.assertEqual(pooled["n"], 3)
        self.assertAlmostEqual(pooled["object_confusion_rate"], 1 / 3)
        self.assertAlmostEqual(pooled["cross_verb_rate"], 1 / 3)
        self.assertAlmostEqual(pooled["takeput_supergroup_confusion_rate"], 2 / 3)

    def test_empty_and_unknown_groups_report_zero_without_affecting_pool(self):
        metrics = self.metrics(
            [0],
            [0],
            groups={
                "take": ["take_a", "take_b"],
                "empty": [],
                "unknown": ["not_a_label"],
            },
        )

        for name in ("empty", "unknown"):
            self.assertEqual(
                metrics[name],
                {
                    "n": 0,
                    "verb_recall": 0.0,
                    "object_acc_given_verb": 0.0,
                    "object_confusion_rate": 0.0,
                },
            )
        self.assertEqual(metrics["pooled"]["n"], 1)
        self.assertEqual(metrics["pooled"]["verb_recall"], 1.0)
        self.assertEqual(metrics["pooled"]["object_acc_given_verb"], 1.0)


if __name__ == "__main__":
    unittest.main()
