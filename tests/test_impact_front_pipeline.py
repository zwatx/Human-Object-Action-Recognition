"""Tests for the sampled IMPACT timeline and causal external model inputs."""

import copy
import unittest

import numpy as np
import torch

from cache_impact_front_features import frame_annotations, hand_features, JOINT_KEYS
import train_impact_front as pilot


class ImpactTimelineTests(unittest.TestCase):
    def setUp(self):
        self.annotation = {"segments": [
            {"entity": "left", "start_frame": 0, "end_frame": 1, "verb": -1, "action_label": 0},
            {"entity": "left", "start_frame": 2, "end_frame": 3, "verb": 14, "action_label": 5},
            {"entity": "right", "start_frame": 0, "end_frame": 3, "verb": 19, "action_label": 8},
        ]}

    def test_inclusive_ends_and_independent_hand_timelines(self):
        np.testing.assert_array_equal(frame_annotations(self.annotation, 4), [[0, 20], [0, 20], [15, 20], [15, 20]])

    def test_reject_uncovered_and_overlapping_intervals(self):
        incomplete = copy.deepcopy(self.annotation)
        incomplete["segments"][0]["end_frame"] = 0
        with self.assertRaisesRegex(ValueError, "unannotated"):
            frame_annotations(incomplete, 4)
        overlap = copy.deepcopy(self.annotation)
        overlap["segments"][0]["end_frame"] = 2
        with self.assertRaisesRegex(ValueError, "overlapping"):
            frame_annotations(overlap, 4)

    def test_missing_and_uncertain_landmarks_remain_distinguishable(self):
        low_confidence = [0.5, 0.5, 0.2]
        joints = {name: low_confidence for name in JOINT_KEYS}
        joints["VNHLKWRI"] = [0.4, 0.6, 0.8]
        hands = [
            {"chirality": "left", "confidence": .9, "joints": joints},
            {"chirality": "unknown", "confidence": .9, "joints": joints},
        ]
        samples = [{"frame": 0, "seconds": 0, "hands": []},
                   {"frame": 15, "seconds": .5, "hands": hands}]
        features, coverage = hand_features(samples, np.array([0, 15]))
        self.assertFalse(features[0].any())
        np.testing.assert_allclose(features[1, :3], [.4, .6, .8])
        self.assertFalse(features[1, 3:].any())
        self.assertEqual(coverage, {"left": 1})
        with self.assertRaisesRegex(ValueError, "frame grid"):
            hand_features(samples, np.array([0, 16]))
        with self.assertRaisesRegex(ValueError, "presentation time"):
            hand_features([samples[0], {**samples[1], "seconds": .54}], np.array([0, 15]))


class ImpactCausalityTests(unittest.TestCase):
    def test_delay_restarts_at_recording_boundaries(self):
        rng = np.random.default_rng(5903)
        rows = [{"start": 0, "stop": 22}, {"start": 22, "stop": 40}]
        values = rng.normal(size=(40, pilot.HAND_WIDTH)).astype(np.float32)
        rgb = np.zeros((40, pilot.RGB_WIDTH), dtype=np.float32)
        data = (rgb, values, None, None, rows)
        delayed = pilot.features(data, "rgb_delayed_hand_temporal")[:, pilot.RGB_WIDTH:]
        for row in rows:
            a, b = row["start"], row["stop"]
            self.assertFalse(delayed[a:a + pilot.DELAY].any())
            np.testing.assert_array_equal(delayed[a + pilot.DELAY:b], values[a:b - pilot.DELAY])

    def test_streamed_and_batch_decisions_agree_with_future_perturbation(self):
        rng = np.random.default_rng(5903)
        inputs = rng.normal(size=(38, pilot.WIDTH)).astype(np.float32)
        records = [{"start": 0, "stop": 21}, {"start": 21, "stop": 38}]
        torch.manual_seed(5903)
        for arm in ("rgb_snapshot", "rgb_hand_temporal"):
            model = pilot.model_for(arm).eval()
            batched = pilot.infer(model, inputs, records, stream=False)
            streamed = pilot.infer(model, inputs, records, stream=True)
            np.testing.assert_allclose(streamed, batched, atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(streamed.argmax(-1), batched.argmax(-1))
            altered = inputs.copy()
            altered[12:21, :] += 8
            counterfactual = pilot.infer(model, altered, records, stream=False)
            np.testing.assert_array_equal(batched[:12], counterfactual[:12])
            np.testing.assert_array_equal(batched[21:], counterfactual[21:])


if __name__ == "__main__":
    unittest.main()
