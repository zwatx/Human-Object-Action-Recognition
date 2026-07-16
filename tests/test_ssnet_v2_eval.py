import tempfile
import unittest
from pathlib import Path

import numpy as np

import ssnet_v2_eval
from ssnet_eval import validate_tcn_alignment


class SSNetV2EvalTests(unittest.TestCase):
    def setUp(self):
        self.index = {
            "splits": {
                "train": [
                    {"recording": "P01_R01", "start": 0, "stop": 2},
                    {"recording": "P15_R01", "start": 2, "stop": 5},
                    {"recording": "P16_R01", "start": 8, "stop": 10},
                ],
                "val": [{"recording": "P02_R01", "start": 0, "stop": 4}],
            }
        }

    def test_selection_is_p15_p16_train_and_final_is_val(self):
        split, sequences = ssnet_v2_eval.evaluation_sequences(self.index, "selection")
        self.assertEqual(split, "train")
        self.assertEqual([row["recording"] for row in sequences], ["P15_R01", "P16_R01"])
        split, sequences = ssnet_v2_eval.evaluation_sequences(self.index, "final")
        self.assertEqual(split, "val")
        self.assertEqual([row["recording"] for row in sequences], ["P02_R01"])

    def test_flattened_offsets_rebase_noncontiguous_source_slices(self):
        _, sequences = ssnet_v2_eval.evaluation_sequences(self.index, "selection")
        starts, stops = ssnet_v2_eval.flattened_sequence_offsets(sequences)
        self.assertEqual(starts.tolist(), [0, 3])
        self.assertEqual(stops.tolist(), [3, 5])

    def test_tcn_alignment_rejects_hash_grid_label_and_boundary_mismatch(self):
        sequence = [{"recording": "P15_R01", "start": 0, "stop": 2}]
        labels = np.array([0, 1])
        boundaries = np.array([0.0, 1.0])
        validate_tcn_alignment(sequence, sequence, labels, labels, boundaries, boundaries, "same", "same")
        cases = [
            (sequence, labels, boundaries, "different", "encoder"),
            ([{"recording": "P16_R01", "start": 0, "stop": 2}], labels, boundaries, "same", "grid"),
            (sequence, labels[::-1], boundaries, "same", "class targets"),
            (sequence, labels, boundaries[::-1], "same", "boundary targets"),
        ]
        for available, temporal_labels, temporal_boundaries, temporal_hash, message in cases:
            with self.subTest(message=message), self.assertRaises(ValueError):
                validate_tcn_alignment(
                    available, sequence, temporal_labels, labels,
                    temporal_boundaries, boundaries, temporal_hash, "same",
                )

    def test_explicit_zero_temperature_is_rejected(self):
        self.assertEqual(ssnet_v2_eval.resolve_temperature(None, 1.5), 1.5)
        with self.assertRaisesRegex(ValueError, "positive"):
            ssnet_v2_eval.resolve_temperature(0.0, 1.5)

    def test_saved_artifact_is_pickle_free_and_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            np.savez_compressed(
                path,
                class_probabilities=np.ones((5, 2)),
                boundary_probabilities=np.ones(5),
                decoded_class_ids=np.ones(5),
                target_class_ids=np.ones(5),
                boundary_targets=np.ones(5),
                sequence_starts=np.array([0, 3]),
                sequence_stops=np.array([3, 5]),
            )
            ssnet_v2_eval.validate_prediction_artifact(path, 5)
            with np.load(path, allow_pickle=False) as values:
                self.assertEqual(len(values["target_class_ids"]), 5)


if __name__ == "__main__":
    unittest.main()
