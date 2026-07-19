import unittest

import numpy as np

from har.residual_life import fit_residual_life_table, predict_residual_life


class ResidualLifeTableTests(unittest.TestCase):
    def _arrays(self):
        return {
            "decoded": np.asarray([0, 0, 0, 0, 0, 0, 13], dtype=np.int64),
            "age": np.asarray([0, 0, 0.5, 0.5, 1, 1, 0], dtype=np.float32),
            "boundary": np.asarray([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9], dtype=np.float32),
            "progress": np.asarray([0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.5], dtype=np.float32),
            "remaining": np.asarray([2, 1.8, 1.2, 0.8, 0.3, 0.1, 1], dtype=np.float32),
            "active": np.ones(7, dtype=bool),
        }

    def _fit(self, arrays, fit_mask=None):
        if fit_mask is None:
            fit_mask = np.ones(len(arrays["decoded"]), dtype=bool)
        return fit_residual_life_table(
            arrays["decoded"],
            arrays["age"],
            arrays["boundary"],
            arrays["progress"],
            arrays["remaining"],
            arrays["active"],
            fit_mask,
            boundary_bins=2,
            min_support=1,
        )

    def test_fit_mask_strictly_excludes_holdout_targets(self):
        arrays = self._arrays()
        fit_mask = np.asarray([True, True, True, True, False, False, False])
        first = self._fit(arrays, fit_mask)
        arrays["progress"][~fit_mask] = 0.0
        arrays["remaining"][~fit_mask] = 99.0
        second = self._fit(arrays, fit_mask)
        self.assertEqual(first, second)
        self.assertEqual(first["fit_rows"], 4)

    def test_boundary_conditioning_and_class_age_ablation_differ(self):
        arrays = self._arrays()
        table = self._fit(arrays)
        common = (
            table,
            arrays["decoded"],
            arrays["age"],
            arrays["boundary"],
            np.asarray([0], dtype=np.int64),
            np.asarray([7], dtype=np.int64),
            13,
        )
        boundary = predict_residual_life(*common, use_boundary=True)
        ablation = predict_residual_life(*common, use_boundary=False)
        self.assertNotEqual(boundary["raw_progress"][0], boundary["raw_progress"][1])
        self.assertEqual(ablation["raw_progress"][0], ablation["raw_progress"][1])
        self.assertEqual(boundary["progress"][-1], 0.0)
        self.assertEqual(boundary["remaining_seconds"][-1], 0.0)

    def test_prediction_is_monotonic_within_each_decoded_run(self):
        arrays = self._arrays()
        table = self._fit(arrays)
        # Reverse ages create a deliberately decreasing raw lookup sequence.
        prediction = predict_residual_life(
            table,
            np.asarray([0, 0, 0], dtype=np.int64),
            np.asarray([1.0, 0.5, 0.0], dtype=np.float32),
            np.asarray([0.9, 0.9, 0.9], dtype=np.float32),
            np.asarray([0], dtype=np.int64),
            np.asarray([3], dtype=np.int64),
            13,
        )
        self.assertTrue(np.any(np.diff(prediction["raw_progress"]) < 0))
        self.assertTrue(np.all(np.diff(prediction["progress"]) >= 0))
        self.assertEqual(prediction["recording_post_violation_rates"], [0.0])

    def test_invalid_boundary_probability_is_rejected(self):
        arrays = self._arrays()
        arrays["boundary"][0] = 1.1
        with self.assertRaisesRegex(ValueError, "boundary probabilities"):
            self._fit(arrays)


if __name__ == "__main__":
    unittest.main()
