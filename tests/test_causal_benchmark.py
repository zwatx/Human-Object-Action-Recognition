import json
import unittest
from pathlib import Path

import numpy as np
import torch

from har.online_decoding import decode_recording, fit_transition_prior
from train_causal_benchmark_heads import feature_matrix, fit_head


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class CausalBenchmarkTests(unittest.TestCase):
    def test_registered_decoders_are_prefix_invariant(self):
        plan = json.loads((CONFIGS / "causal_decoder_benchmark_20261125.json").read_text())
        rng = np.random.default_rng(20261125)
        probabilities = rng.dirichlet(np.ones(4), 60)
        boundary = rng.random(60)
        prior = np.array([0.2, 0.1, 0.5, 0.2])
        transitions = fit_transition_prior([np.array([0, 0, 1, 2, 2, 0])], 4)
        for method, variants in plan["settings"].items():
            for settings in variants:
                with self.subTest(method=method, settings=settings):
                    full = decode_recording(probabilities, boundary, method, settings,
                                            prior=prior, transitions=transitions)
                    for stop in (1, 2, 8, 26, 59):
                        prefix = decode_recording(probabilities[:stop], boundary[:stop], method, settings,
                                                  prior=prior, transitions=transitions)
                        np.testing.assert_array_equal(prefix, full[:stop])

    def test_lags_reset_at_each_recording(self):
        skeleton = np.array([[0], [1], [2], [8], [9]], dtype=np.float32)
        recordings = [{"start": 0, "stop": 3}, {"start": 3, "stop": 5}]
        difference = feature_matrix(skeleton, None, recordings, "difference")
        np.testing.assert_array_equal(difference[:, 1], [0, 1, 1, 0, 1])
        appearance = np.array([[3], [4], [5], [6], [7]], dtype=np.float32)
        delayed = feature_matrix(skeleton, appearance, recordings, "delayed_appearance")
        np.testing.assert_array_equal(delayed[:, 1], [3, 3, 3, 6, 6])

    def test_calibration_labels_do_not_affect_head_selection_or_predictions(self):
        rng = np.random.default_rng(177)
        plan = json.loads((CONFIGS / "causal_temporal_benchmark_20261125.json").read_text())
        plan.update(epochs=2, hidden_dim=3)
        condition = next(row for row in plan["conditions"] if row["name"] == "tcn_adjusted_ce")
        recordings = [{"recording": name, "start": 28 * i, "stop": 28 * (i + 1)}
                      for i, name in enumerate(("fit", "checkpoint", "calibration"))]
        inputs = rng.normal(size=(84, 8)).astype(np.float32)
        labels = rng.integers(0, 14, 84)
        boundaries = np.tile([0.0, 1.0], 42).astype(np.float32)
        edited = labels.copy()
        edited[56:] = (edited[56:] + 1) % 14
        folds = tuple([row] for row in recordings)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            base, weights, predictions = fit_head(
                plan, condition, 5, (inputs, None, labels, boundaries), recordings, folds
            )
            other, new_weights, new_predictions = fit_head(
                plan, condition, 5, (inputs, None, edited, boundaries), recordings, folds
            )
        finally:
            torch.set_num_threads(threads)
        self.assertEqual(base["history"], other["history"])
        self.assertEqual(base["best_epoch"], other["best_epoch"])
        for key in weights:
            torch.testing.assert_close(weights[key], new_weights[key], atol=0, rtol=0)
        np.testing.assert_array_equal(predictions["logits"], new_predictions["logits"])
        np.testing.assert_array_equal(new_predictions["labels"], edited[56:])


if __name__ == "__main__":
    unittest.main()
