import unittest

import numpy as np

from har.compare import confusion_free, cross_verb_free, row


class McNemarComparisonTests(unittest.TestCase):
    labels = ["take_a", "take_b", "put_a", "put_b", "other"]
    groups = {
        "take": ["take_a", "take_b"],
        "put": ["put_a", "put_b"],
    }

    def test_row_b_is_a_only_and_c_is_b_only(self):
        result = row(
            "asymmetric",
            np.ones(4, dtype=bool),
            np.array([True, True, True, False]),
            np.array([True, False, False, True]),
        )

        self.assertEqual(result["n"], 4)
        self.assertEqual(result["acc_a"], 0.75)
        self.assertEqual(result["acc_b"], 0.5)
        self.assertEqual(result["b"], 2)
        self.assertEqual(result["c"], 1)

    def test_event_helpers_distinguish_confusion_cross_verb_and_remainder(self):
        y_true = np.array([0, 0, 0, 2, 4])
        y_pred = np.array([0, 1, 2, 4, 0])

        confusion_mask, confusion_ok = confusion_free(
            self.labels, y_true, y_pred, self.groups
        )
        cross_mask, cross_ok = cross_verb_free(
            self.labels, y_true, y_pred, self.groups
        )

        np.testing.assert_array_equal(
            confusion_mask, np.array([True, True, True, True, False])
        )
        np.testing.assert_array_equal(cross_mask, confusion_mask)
        np.testing.assert_array_equal(
            confusion_ok, np.array([True, False, True, True, True])
        )
        np.testing.assert_array_equal(
            cross_ok, np.array([True, True, False, True, True])
        )

    def test_event_rows_count_entering_as_b_and_leaving_as_c(self):
        y_true = np.array([0, 0, 0, 2])
        confusion_pred_a = np.array([0, 0, 1, 4])
        confusion_pred_b = np.array([1, 1, 0, 4])

        pooled, confusion_ok_a = confusion_free(
            self.labels, y_true, confusion_pred_a, self.groups
        )
        _, confusion_ok_b = confusion_free(
            self.labels, y_true, confusion_pred_b, self.groups
        )
        confusion = row(
            "pooled_confusion_event", pooled, confusion_ok_a, confusion_ok_b
        )

        cross_pred_a = np.array([0, 0, 2, 4])
        cross_pred_b = np.array([2, 2, 0, 4])
        _, cross_ok_a = cross_verb_free(
            self.labels, y_true, cross_pred_a, self.groups
        )
        _, cross_ok_b = cross_verb_free(
            self.labels, y_true, cross_pred_b, self.groups
        )
        cross = row("pooled_cross_verb_event", pooled, cross_ok_a, cross_ok_b)

        # `row` scores the complement of each error event. A-only good clips
        # therefore enter the event under B (`b`), while B-only good clips
        # leave the event under B (`c`).
        self.assertEqual((confusion["b"], confusion["c"]), (2, 1))
        self.assertEqual((cross["b"], cross["c"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
