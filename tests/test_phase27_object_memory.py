import unittest

import numpy as np

from phase27_object_memory_screen import (
    CLASS_TO_FAMILY,
    object_memory_predictions,
    posterior_rows_preserved_within_segments,
    shuffled_within_predicted_segments,
)


SEQUENCES = [
    {"recording": "P13_R02", "start": 0, "stop": 6},
    {"recording": "P14_R01", "start": 6, "stop": 8},
]


class Phase27ObjectMemoryTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = np.asarray([2, 2, 2, 3, 3, 13, 6, 6], dtype=np.int64)
        self.probabilities = np.zeros((8, 14), dtype=np.float32)
        self.probabilities[0, 8] = 0.90
        self.probabilities[1, 2] = 0.95
        self.probabilities[2, 11] = 1.00
        self.probabilities[3, 7] = 0.80
        self.probabilities[4, 3] = 0.90
        self.probabilities[5, 2] = 1.00
        self.probabilities[6, 11] = 0.70
        self.probabilities[7, 6] = 0.80

    def test_memory_is_causal_segment_local_and_family_constrained(self):
        available = np.asarray([True, True, False, True, True, True, True, True])
        observed = object_memory_predictions(
            self.skeleton, self.probabilities, available, SEQUENCES
        )
        np.testing.assert_array_equal(observed, [8, 2, 2, 7, 3, 13, 11, 6])
        for base, refined in zip(self.skeleton, observed):
            if int(base) in CLASS_TO_FAMILY:
                self.assertEqual(CLASS_TO_FAMILY[int(base)], CLASS_TO_FAMILY[int(refined)])
            else:
                self.assertEqual(int(base), int(refined))

    def test_missing_rgb_is_exactly_the_temporal_skeleton(self):
        observed = object_memory_predictions(
            self.skeleton,
            self.probabilities,
            np.zeros(len(self.skeleton), dtype=bool),
            SEQUENCES,
        )
        self.assertEqual(observed.dtype, self.skeleton.dtype)
        self.assertEqual(observed.tobytes(), self.skeleton.tobytes())

    def test_shuffle_is_deterministic_and_preserves_rows_inside_each_segment(self):
        probabilities = np.arange(8 * 14, dtype=np.float32).reshape(8, 14)
        first = shuffled_within_predicted_segments(
            probabilities, self.skeleton, SEQUENCES
        )
        second = shuffled_within_predicted_segments(
            probabilities, self.skeleton, SEQUENCES
        )
        np.testing.assert_array_equal(first, second)
        self.assertTrue(
            posterior_rows_preserved_within_segments(
                probabilities, first, self.skeleton, SEQUENCES
            )
        )

        corrupted = first.copy()
        corrupted[[0, 6]] = corrupted[[6, 0]]
        self.assertFalse(
            posterior_rows_preserved_within_segments(
                probabilities, corrupted, self.skeleton, SEQUENCES
            )
        )

    def test_recording_boundary_resets_an_identical_class_segment(self):
        skeleton = np.asarray([2, 2, 2, 2], dtype=np.int64)
        sequences = [
            {"recording": "P13_R02", "start": 0, "stop": 2},
            {"recording": "P14_R01", "start": 2, "stop": 4},
        ]
        probabilities = np.zeros((4, 14), dtype=np.float32)
        probabilities[:2, 8] = 1.0
        probabilities[2:, 6] = 1.0
        observed = object_memory_predictions(
            skeleton, probabilities, np.ones(4, dtype=bool), sequences
        )
        np.testing.assert_array_equal(observed, [8, 8, 6, 6])

    def test_misaligned_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "do not align"):
            object_memory_predictions(
                self.skeleton,
                self.probabilities[:-1],
                np.ones(len(self.skeleton), dtype=bool),
                SEQUENCES,
            )


if __name__ == "__main__":
    unittest.main()
