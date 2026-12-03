import unittest

import numpy as np

from phase38_target_diagnostics import _paired_breakdown


class Phase38TargetDiagnosticsTests(unittest.TestCase):
    def test_paired_breakdown_counts_discordant_predictions(self):
        result = _paired_breakdown(
            np.asarray([2, 3, 8, 9]),
            np.asarray([2, 8, 8, 2]),
            np.asarray([3, 3, 2, 2]),
        )
        self.assertEqual(result["both_correct"], 0)
        self.assertEqual(result["ordered_only_correct"], 2)
        self.assertEqual(result["control_only_correct"], 1)
        self.assertEqual(result["both_wrong"], 1)
        self.assertEqual(result["control_minus_ordered_correct"], -1)

    def test_paired_breakdown_rejects_misaligned_arrays(self):
        with self.assertRaisesRegex(ValueError, "aligned vectors"):
            _paired_breakdown(np.asarray([2]), np.asarray([2, 3]), np.asarray([2]))


if __name__ == "__main__":
    unittest.main()
