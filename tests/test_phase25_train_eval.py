import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import phase25_eval_progress
import phase25_train_progress
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)


def _protocol():
    return {
        "protocol_id": PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "checkpoint_role": "selection",
        "final_used_for_training_or_checkpointing": False,
    }


def _role_arrays(sequences, rows, seed=0):
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(rows, 143)).astype(np.float32)
    class_probabilities = np.full((rows, 14), 1 / 14, dtype=np.float32)
    boundary_probabilities = np.tile(
        np.asarray([0.1, 0.9, 0.1, 0.1], dtype=np.float32), rows // 4
    )
    target_progress = np.tile(
        np.asarray([0.0, 0.4, 0.8, 1.0], dtype=np.float32), rows // 4
    )
    target_remaining = np.tile(
        np.asarray([1.5, 1.0, 0.5, 0.0], dtype=np.float32), rows // 4
    )
    completion = np.tile(
        np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32), rows // 4
    )
    starts = np.asarray([row["start"] for row in sequences], dtype=np.int64)
    stops = np.asarray([row["stop"] for row in sequences], dtype=np.int64)
    recordings = np.asarray([row["recording"] for row in sequences], dtype="U")
    return {
        "artifact_version": np.int64(1),
        "features": features,
        "class_probabilities": class_probabilities,
        "boundary_probabilities": boundary_probabilities,
        "decoded_class_ids": np.zeros(rows, dtype=np.int64),
        "decoded_age_seconds": np.tile(
            np.asarray([0.0, 0.5, 1.0, 1.5], dtype=np.float32), rows // 4
        ),
        "target_progress": target_progress,
        "target_remaining_seconds": target_remaining,
        "active_mask": np.ones(rows, dtype=bool),
        "completion_targets": completion,
        "target_class_ids": np.zeros(rows, dtype=np.int64),
        "boundary_targets": completion.copy(),
        "update_frames": np.arange(rows, dtype=np.int64) * 15,
        "sequence_starts": starts,
        "sequence_stops": stops,
        "sequence_recordings": recordings,
        "background_id": np.int64(13),
    }


def make_cache(root: Path):
    root.mkdir()
    fit_sequences = []
    cursor = 0
    for subject in sorted(FIT_SUBJECTS):
        fit_sequences.append(
            {
                "recording": f"{subject}_R01",
                "subject": subject,
                "role": "fit",
                "start": cursor,
                "stop": cursor + 4,
            }
        )
        cursor += 4
    calibration_sequences = []
    cursor = 0
    for subject in sorted(CALIBRATION_SUBJECTS):
        calibration_sequences.append(
            {
                "recording": f"{subject}_R01",
                "subject": subject,
                "role": "calibration",
                "start": cursor,
                "stop": cursor + 8,
            }
        )
        cursor += 8
    index = {
        "artifact_version": 1,
        "roles": {"fit": fit_sequences, "calibration": calibration_sequences},
    }
    config = {
        "artifact_version": 1,
        "experiment": "phase25_causal_action_progress",
        "protocol": _protocol(),
        "cached_roles": ["fit", "calibration"],
        "excluded_roles": ["selection", "final"],
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "sequence_index.json").write_text(json.dumps(index))
    np.savez(root / "fit.npz", **_role_arrays(fit_sequences, len(FIT_SUBJECTS) * 4))
    np.savez(
        root / "calibration.npz",
        **_role_arrays(calibration_sequences, len(CALIBRATION_SUBJECTS) * 8, seed=1),
    )
    (root / "clock.json").write_text(
        json.dumps(
            {
                "class_median_duration_seconds": [2.0] * 13,
                "global_median_duration_seconds": 2.0,
                "isotonic": {
                    "progress_x": [0.0, 1.5],
                    "progress_y": [0.0, 1.0],
                    "remaining_x": [0.0, 1.5],
                    "remaining_y": [1.5, 0.0],
                },
            }
        )
    )


class Phase25TrainEvalTests(unittest.TestCase):
    def test_trainer_uses_fixed_fit_holdout_without_opening_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, run = root / "cache", root / "run"
            make_cache(data)
            (data / "calibration.npz").write_bytes(b"must not be opened by training")
            config = phase25_train_progress.train_progress(
                data, run, seed=0, epochs=1, batch_size=16, device="cpu"
            )
            self.assertEqual(
                set(config["internal_holdout_subjects"]), {"P11", "P12"}
            )
            self.assertEqual(
                set(config["internal_train_subjects"]), set(FIT_SUBJECTS) - {"P11", "P12"}
            )
            self.assertFalse(config["calibration_used_for_training_or_checkpointing"])
            self.assertFalse(config["selection_or_final_opened"])
            self.assertTrue((run / "best.pt").is_file())

    def test_evaluator_crossfits_subject_intervals_and_preserves_frozen_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, run, out = root / "cache", root / "run", root / "eval"
            make_cache(data)
            phase25_train_progress.train_progress(
                data, run, seed=0, epochs=1, batch_size=16, device="cpu"
            )
            report = phase25_eval_progress.evaluate_progress(
                data, run, out, batch_size=8, device="cpu"
            )
            self.assertEqual(set(report["subjects"]), {"P13", "P14"})
            self.assertEqual(
                report["subjects"]["P13"]["interval_80"]["source_subject"], "P14"
            )
            self.assertEqual(
                report["subjects"]["P14"]["interval_80"]["source_subject"], "P13"
            )
            self.assertTrue(
                report["frozen_identity"]["class_probabilities_identical"]
            )
            self.assertTrue(
                report["frozen_identity"]["boundary_probabilities_identical"]
            )
            self.assertEqual(
                report["completion_event"]["decoder"],
                phase25_eval_progress.COMPLETION_DECODER_CONFIG,
            )
            with np.load(data / "calibration.npz", allow_pickle=False) as source:
                with np.load(out / "progress_predictions.npz", allow_pickle=False) as saved:
                    np.testing.assert_array_equal(
                        source["class_probabilities"], saved["class_probabilities"]
                    )
                    np.testing.assert_array_equal(
                        source["boundary_probabilities"], saved["boundary_probabilities"]
                    )
                    self.assertIn("completion_probabilities", saved.files)
                    self.assertIn("completion_events", saved.files)
                    self.assertIn("boundary_only_completion_events", saved.files)

    def test_selection_or_final_cache_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "cache"
            make_cache(data)
            (data / "selection.npz").write_bytes(b"forbidden")
            with self.assertRaisesRegex(ValueError, "selection or final"):
                phase25_train_progress.validate_cache(data)

    def test_identity_validator_rejects_any_temporal_drift(self):
        classes = np.full((2, 14), 1 / 14, dtype=np.float32)
        boundaries = np.asarray([0.1, 0.2], dtype=np.float32)
        changed = classes.copy()
        changed[0, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, "changed frozen"):
            phase25_eval_progress.validate_frozen_identity(
                classes, boundaries, changed, boundaries
            )

    def test_calibration_loader_requires_finite_decoded_age(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "cache"
            make_cache(data)
            with np.load(data / "calibration.npz", allow_pickle=False) as values:
                arrays = {name: np.asarray(values[name]) for name in values.files}
            arrays["decoded_age_seconds"][0] = np.nan
            np.savez(data / "calibration.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "predictions or targets"):
                phase25_eval_progress.load_calibration_arrays(data)

    def test_completion_decoder_resets_at_each_recording(self):
        arrays = {
            "decoded_class_ids": np.asarray([0, 13, 0, 13], dtype=np.int64),
            "sequence_starts": np.asarray([0, 2], dtype=np.int64),
            "sequence_stops": np.asarray([2, 4], dtype=np.int64),
            "background_id": 13,
        }
        events = phase25_eval_progress.decode_completion_by_recording(
            arrays, np.asarray([0.8, 0.8, 0.8, 0.8], dtype=np.float32)
        )
        self.assertEqual(events.tolist(), [False, True, False, True])


if __name__ == "__main__":
    unittest.main()
