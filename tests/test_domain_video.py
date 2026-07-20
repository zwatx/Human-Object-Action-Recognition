import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from har.domain_video import (
    domain_video_gate,
    factorized_fusion_gate,
    load_cache,
    validate_cache_config,
    validate_fusion_cache_config,
    shuffle_past_features,
)
from har.protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS, SELECTION_SUBJECTS


def index():
    recordings = [f"{subject}_R01" for subject in (*sorted(FIT_SUBJECTS), *sorted(CALIBRATION_SUBJECTS))]
    train = [
        {"recording": recording, "start": offset, "stop": offset + 2}
        for offset, recording in zip(range(0, 2 * len(recordings), 2), recordings)
    ]
    return {"splits": {"train": train, "val": []}}, recordings


class DomainVideoTests(unittest.TestCase):
    def test_history_shuffle_stays_inside_each_recording(self):
        features = np.arange(12)[:, None]
        sequences = ({"start": 0, "stop": 6}, {"start": 6, "stop": 12})
        shuffled = shuffle_past_features(features, sequences, seed=3)
        self.assertEqual(shuffled[0, 0], 0)
        self.assertEqual(shuffled[6, 0], 6)
        for start, stop in ((0, 6), (6, 12)):
            for current in range(start + 1, stop):
                self.assertIn(shuffled[current, 0], range(start, current))

    def test_fusion_gate_requires_every_control(self):
        skeleton = {
            "frame_accuracy": 0.6,
            "frame_macro_f1": 0.5,
            "f1_50": 0.5,
            "edit_score": 70.0,
        }
        candidate = {
            "frame_accuracy": 0.61,
            "frame_macro_f1": 0.54,
            "f1_50": 0.54,
            "edit_score": 69.5,
        }
        shuffled = {"frame_macro_f1": 0.51, "f1_50": 0.51}
        subjects = {subject: 0.01 for subject in SELECTION_SUBJECTS}
        self.assertTrue(
            factorized_fusion_gate(candidate, skeleton, shuffled, True, subjects)["passed"]
        )
        self.assertFalse(
            factorized_fusion_gate(candidate, skeleton, shuffled, False, subjects)["passed"]
        )

    def test_selection_cache_requires_passed_bound_gate(self):
        sequence_index, recordings = index()
        cache = {
            "cached_recordings": recordings,
            "phase34_gate_sha256": "abc",
            "selection_media_opened": True,
            "protected_final_media_opened": False,
        }
        gate = {"passed": True, "fusion_authorized": True}
        self.assertEqual(
            validate_fusion_cache_config(cache, sequence_index, gate, "abc"),
            recordings,
        )
        with self.assertRaisesRegex(ValueError, "passed Phase 34"):
            validate_fusion_cache_config(cache, sequence_index, {}, "abc")

    def test_cache_rejects_missing_domain_pretraining_and_held_out_media(self):
        sequence_index, recordings = index()
        cache = {
            "encoder": "videomae_v2_base",
            "pretraining_datasets": ["assembly101"],
            "cached_recordings": recordings,
            "selection_media_opened": False,
            "protected_final_media_opened": False,
            "views": ["workspace", "wrist"],
            "strictly_trailing": True,
            "feature_dim": 3,
        }
        self.assertEqual(validate_cache_config(cache, sequence_index), recordings)
        with self.assertRaisesRegex(ValueError, "Assembly101"):
            validate_cache_config({**cache, "pretraining_datasets": []}, sequence_index)
        with self.assertRaisesRegex(ValueError, "selection media"):
            validate_cache_config({**cache, "selection_media_opened": True}, sequence_index)

    def test_cache_loader_concatenates_views_and_rejects_future_frames(self):
        sequence_index, recordings = index()
        times = {recording: np.array([1.0, 2.0]) for recording in recordings}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "encoder": "videomae_v2_base",
                "pretraining_datasets": ["assembly101"],
                "cached_recordings": recordings,
                "selection_media_opened": False,
                "protected_final_media_opened": False,
                "views": ["workspace", "wrist"],
                "strictly_trailing": True,
                "feature_dim": 3,
            }
            (root / "cache_config.json").write_text(json.dumps(config))
            for recording in recordings:
                np.savez(
                    root / f"{recording}.npz",
                    workspace_features=np.ones((2, 3)),
                    wrist_features=np.full((2, 3), 2.0),
                    update_rgb_times=times[recording],
                    frame_time_upper_bounds=np.array([[[0.5], [0.5]], [[1.5], [1.5]]]),
                    available=np.ones((2, 2), dtype=bool),
                )
            features, _ = load_cache(root, sequence_index, times)
            self.assertEqual(features.shape, (2 * len(recordings), 6))
            np.testing.assert_array_equal(features[0], [1, 1, 1, 2, 2, 2])
            bad = root / f"{recordings[0]}.npz"
            with np.load(bad) as values:
                arrays = {name: values[name] for name in values.files}
            arrays["frame_time_upper_bounds"][0, 0, 0] = 1.1
            np.savez(bad, **arrays)
            with self.assertRaisesRegex(ValueError, "future video"):
                load_cache(root, sequence_index, times)

    def test_gate_requires_representation_and_shuffle_gains(self):
        ordered = {"frame_macro_f1": 0.4, "f1_50": 0.5}
        shuffled = {"frame_macro_f1": 0.42, "f1_50": 0.51}
        candidate = {"frame_macro_f1": 0.44, "f1_50": 0.54}
        subjects = {subject: {"candidate": 0.4, "ordered_cls": 0.4} for subject in CALIBRATION_SUBJECTS}
        self.assertTrue(domain_video_gate(candidate, ordered, shuffled, subjects)["passed"])
        candidate["f1_50"] = 0.529
        self.assertFalse(domain_video_gate(candidate, ordered, shuffled, subjects)["passed"])


if __name__ == "__main__":
    unittest.main()
