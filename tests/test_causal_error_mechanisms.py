import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_causal_error_mechanisms import bind_artifacts, fixed_predictions, oracle_breakdown, recording_context
from har.evidence import EvidenceError, sha256_file


class CausalErrorMechanismsTests(unittest.TestCase):
    def test_context_resets_and_excludes_transition_at_window_start(self):
        # The first recording has a change the endpoints do not show.
        first = {"truth": np.array([2, 2, 3, 2, 2, 2]), "ends": np.array([1, 3, 5]), "fps": 2}
        second = {"truth": np.array([-1, -1, -1, -1]), "ends": np.array([1, 3]), "fps": 2}
        edges = [0, 0.5, 1, 2, 4]
        memories = {"local": 0, "history": 1}
        first_context = recording_context(first, 3, memories, edges)
        second_context = recording_context(second, 3, memories, edges)
        self.assertEqual(first_context["local"].tolist(), ["homogeneous", "mixed", "homogeneous"])
        self.assertEqual(first_context["history"].tolist(), ["homogeneous", "mixed", "mixed"])
        self.assertEqual(first_context["nearest_boundary"].tolist(), [1, 0, 2])
        self.assertEqual(second_context["history"].tolist(), ["homogeneous", "homogeneous"])
        self.assertEqual(second_context["history_history"].tolist(), ["startup", "full"])
        self.assertEqual(second_context["nearest_boundary"].tolist(), [4, 4])

    def test_member_oracle_and_probability_mean_can_each_recover_distinct_rows(self):
        # The first row pools to the true runner-up despite zero correct heads.
        # The second row is correct for one head and averages to a wrong class.
        left = np.array([[0.51, 0.49, 0.0], [0.55, 0.45, 0.0]])
        right = np.array([[0.0, 0.49, 0.51], [0.0, 0.95, 0.05]])
        truth = np.array([1, 0])
        count = ((np.stack([left, right]).argmax(axis=2)) == truth).sum(axis=0)
        mean = ((left + right) / 2).argmax(axis=1)
        self.assertEqual(mean.tolist(), [1, 1])
        self.assertEqual(oracle_breakdown(count, mean == truth),
                         {"gains": 1, "losses": 1, "net": 0, "both_correct": 0, "both_wrong": 0})

    def test_stale_receipt_rejects_replaced_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source.json"
            path.write_text('{"selection_opened": false}')
            records = {"receipt": {"path": path.name, "sha256": sha256_file(path)}}
            self.assertEqual(bind_artifacts(root, records), {"receipt": path.resolve()})
            path.write_text('{"selection_opened": true}')
            with self.assertRaisesRegex(EvidenceError, "artifact drift"):
                bind_artifacts(root, records)

    def test_fixed_replay_rejects_same_length_predictions_in_wrong_recording_order(self):
        # Both rows have identical true labels, so labels alone cannot detect the swap.
        truth = np.array([0, 0])
        ids = np.array(["P13_R02", "P14_R01"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.npz"
            np.savez(path, calibration_labels=truth, calibration_recording=ids[::-1])
            with self.assertRaisesRegex(AssertionError, "archive recording alignment"):
                fixed_predictions({"heads": {}, "models": {}}, {}, path, {}, truth, ids)


if __name__ == "__main__":
    unittest.main()
