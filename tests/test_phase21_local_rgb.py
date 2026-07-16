import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import phase21_eval_local_rgb

from har.local_rgb_expert import (
    ARMS,
    CONTEXT_UPDATES,
    PROJECTION_DIM,
    LocalRGBContextDataset,
    LocalRGBDatasetData,
    LocalRGBRecording,
    build_arm_features,
    causal_context_indices,
    fit_normalization,
    load_local_rgb_dataset,
    projection_provenance,
    shuffled_centers_with_deltas,
)
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.stream_audit import sha256_file


def compact_dataset():
    sequences = (
        {"recording": "P01_R01", "start": 0, "stop": 5},
        {"recording": "P03_R01", "start": 5, "stop": 9},
    )
    recordings = []
    for sequence in sequences:
        length = sequence["stop"] - sequence["start"]
        cls = np.empty((length, 2, PROJECTION_DIM), dtype=np.float32)
        frame_cls = np.empty((length, 2, 768), dtype=np.float16)
        grid = np.empty((length, 2, 3, 3, PROJECTION_DIM), dtype=np.float32)
        center = np.empty((length, 2), dtype=np.float32)
        for local in range(length):
            global_row = sequence["start"] + local
            cls[local, 0] = 100 * global_row + 1
            cls[local, 1] = 100 * global_row + 2
            frame_cls[local, 0] = 100 * global_row + 1
            frame_cls[local, 1] = 100 * global_row + 2
            for frame in range(2):
                for cell in range(9):
                    grid[local, frame].reshape(9, PROJECTION_DIM)[cell] = (
                        1000 * global_row + 100 * frame + cell
                    )
            center[local] = [global_row / 10, (global_row + 1) / 10]
        delta = np.zeros_like(center)
        delta[1:] = np.diff(center, axis=0)
        recordings.append(
            LocalRGBRecording(
                recording=sequence["recording"],
                role="fit",
                start=sequence["start"],
                stop=sequence["stop"],
                arrays={
                    "frame_cls": frame_cls,
                    "projected_cls": cls,
                    "projected_grid": grid,
                    "center": center,
                    "center_delta": delta,
                    "availability": np.ones(length, dtype=bool),
                },
                provenance={},
            )
        )
    return LocalRGBDatasetData(
        sequence_index={"splits": {"train": list(sequences)}},
        sequences=sequences,
        labels=np.arange(9, dtype=np.int64) % 14,
        boundaries=np.zeros(9, dtype=np.float32),
        availability=np.ones(9, dtype=bool),
        recordings=tuple(recordings),
        provenance={},
    )


class Phase21FeatureTests(unittest.TestCase):
    def test_projection_is_registered(self):
        provenance = projection_provenance()
        self.assertEqual(provenance["output_dim"], 32)
        self.assertEqual(
            provenance["sha256"],
            "2f8d297c6fdb0acb8cb4cda9aba540d95cf757118d1b6065792b795be550be10",
        )

    def test_feature_shapes_and_oldest_newest_order(self):
        dataset = compact_dataset()
        cls, _ = build_arm_features(dataset, "ordered_cls")
        candidate, _ = build_arm_features(dataset, "ordered_grid_position")
        self.assertEqual(cls.shape, (9, 1536))
        self.assertEqual(candidate.shape, (9, 578))
        np.testing.assert_array_equal(cls[3, :768], np.full(768, 301, np.float32))
        np.testing.assert_array_equal(cls[3, 768:], np.full(768, 302, np.float32))
        self.assertEqual(candidate[3, 0], 3000)
        self.assertEqual(candidate[3, 8 * 32], 3008)
        self.assertEqual(candidate[3, 9 * 32], 3100)
        np.testing.assert_allclose(candidate[3, -2:], [0.3, 0.4])

    def test_all_five_arms_are_bounded_and_deterministic(self):
        dataset = compact_dataset()
        np.random.seed(1)
        first = {arm: build_arm_features(dataset, arm) for arm in ARMS}
        np.random.seed(999)
        second = {arm: build_arm_features(dataset, arm) for arm in ARMS}
        for arm in ARMS:
            np.testing.assert_array_equal(first[arm][0], second[arm][0])
            np.testing.assert_array_equal(first[arm][1], second[arm][1])
        ordered = first["ordered_grid_position"][0]
        permuted = first["relative_cell_permutation"][0]
        self.assertFalse(np.array_equal(ordered[:, :-2], permuted[:, :-2]))
        first_order = permuted[0, : 9 * PROJECTION_DIM].reshape(9, -1)[:, 0]
        second_order = (
            permuted[1, : 9 * PROJECTION_DIM].reshape(9, -1)[:, 0] - 1000
        )
        np.testing.assert_array_equal(first_order, second_order)
        other_recording_order = (
            permuted[5, : 9 * PROJECTION_DIM].reshape(9, -1)[:, 0] - 5000
        )
        self.assertFalse(np.array_equal(first_order, other_recording_order))
        for row in range(len(ordered)):
            for frame in range(2):
                start = frame * 9 * PROJECTION_DIM
                left = ordered[
                    row, start : start + 9 * PROJECTION_DIM
                ].reshape(9, -1)[:, 0]
                right = permuted[
                    row, start : start + 9 * PROJECTION_DIM
                ].reshape(9, -1)[:, 0]
                np.testing.assert_array_equal(np.sort(left), np.sort(right))

    def test_center_shuffle_stays_within_recording_and_recomputes_deltas(self):
        dataset = compact_dataset()
        centers, deltas = shuffled_centers_with_deltas(dataset)
        original = np.concatenate(
            [recording.arrays["center"] for recording in dataset.recordings]
        )
        for recording in dataset.recordings:
            rows = slice(recording.start, recording.stop)
            np.testing.assert_array_equal(
                np.sort(centers[rows, 0]), np.sort(original[rows, 0])
            )
            np.testing.assert_array_equal(deltas[recording.start], [0.0, 0.0])
            np.testing.assert_allclose(
                deltas[recording.start + 1 : recording.stop],
                np.diff(centers[rows], axis=0),
            )

    def test_fit_normalization_never_uses_reserved_rows(self):
        features = np.asarray([[1, 2], [3, 2], [101, 200]], dtype=np.float32)
        normalized, mean, std = fit_normalization(features, np.asarray([0, 1]))
        np.testing.assert_array_equal(mean, [2, 2])
        np.testing.assert_array_equal(std, [1, 1])
        np.testing.assert_array_equal(normalized[2], [99, 198])


class Phase21ContextTests(unittest.TestCase):
    def setUp(self):
        self.sequences = (
            {"recording": "P01_R01", "start": 0, "stop": 16},
            {"recording": "P03_R01", "start": 16, "stop": 25},
        )

    def test_context_is_causal_right_aligned_and_resets(self):
        contexts = causal_context_indices(self.sequences, 25)
        self.assertTrue(np.all(contexts[0, :-1] == -1))
        self.assertEqual(contexts[0, -1], 0)
        np.testing.assert_array_equal(contexts[15], np.arange(3, 16))
        self.assertTrue(np.all(contexts[16, :-1] == -1))
        self.assertEqual(contexts[16, -1], 16)
        for current, context in enumerate(contexts):
            used = context[context >= 0]
            self.assertEqual(used[-1], current)
            self.assertTrue(np.all(used[:-1] < current))

    def test_history_shuffle_preserves_endpoint_and_history_set(self):
        ordered = causal_context_indices(self.sequences, 25)
        shuffled = causal_context_indices(self.sequences, 25, shuffle_history=True)
        repeated = causal_context_indices(self.sequences, 25, shuffle_history=True)
        np.testing.assert_array_equal(shuffled, repeated)
        self.assertFalse(np.array_equal(ordered[15, :-1], shuffled[15, :-1]))
        for current in range(25):
            left = ordered[current][ordered[current] >= 0]
            right = shuffled[current][shuffled[current] >= 0]
            self.assertEqual(right[-1], current)
            np.testing.assert_array_equal(np.sort(left[:-1]), np.sort(right[:-1]))

    def test_context_dataset_gathers_lazily_with_left_padding(self):
        features = np.arange(25 * 2, dtype=np.float32).reshape(25, 2)
        contexts = causal_context_indices(self.sequences, 25)
        dataset = LocalRGBContextDataset(
            features,
            np.arange(25, dtype=np.int64) % 14,
            np.zeros(25, dtype=np.float32),
            np.asarray([0, 15, 16]),
            contexts,
        )
        first, label, boundary = dataset[0]
        self.assertEqual(tuple(first.shape), (CONTEXT_UPDATES, 2))
        self.assertTrue(np.all(first[:-1].numpy() == 0))
        np.testing.assert_array_equal(first[-1].numpy(), features[0])
        self.assertEqual(label.item(), 0)
        self.assertEqual(boundary.item(), 0.0)


class Phase21LoaderContractTests(unittest.TestCase):
    def _fixture(self, root: Path):
        embedding = root / "embedding"
        local = root / "local"
        embedding.mkdir()
        local.mkdir()
        train_subjects = (
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        )
        train = [
            {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
            for index, subject in enumerate(train_subjects)
        ]
        val = [
            {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
            for index, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        index = {"splits": {"train": train, "val": val}}
        index_path = embedding / "sequence_index.json"
        index_path.write_text(json.dumps(index))
        sequence_hash = sha256_file(index_path)
        protocol = protocol_contract(index)
        (embedding / "embedding_config.json").write_text(
            json.dumps(
                {
                    "protocol": protocol,
                    "sequence_index_sha256": sequence_hash,
                    "final_split_cached": False,
                }
            )
        )
        rows = len(train)
        np.savez(
            embedding / "train.npz",
            artifact_version=np.int64(1),
            embeddings=np.zeros((rows, 256), dtype=np.float32),
            y=np.zeros(rows, dtype=np.int64),
            boundary=np.zeros(rows, dtype=np.float32),
        )
        roles = {
            subject: role
            for role, subjects in (
                ("fit", FIT_SUBJECTS),
                ("calibration", CALIBRATION_SUBJECTS),
                ("selection", SELECTION_SUBJECTS),
            )
            for subject in subjects
        }
        entries = [{**row, "role": roles[row["recording"][:3]]} for row in train]
        (local / "cache_config.json").write_text(
            json.dumps(
                {
                    "protocol": protocol,
                    "source_sequence_index_sha256": sequence_hash,
                    "final_split_cached": False,
                    "protected_final_arrays_opened": False,
                    "protected_final_media_opened": False,
                    "cached_recordings": [row["recording"] for row in entries],
                    "encoder": {},
                }
            )
        )
        for row in entries:
            (local / f"{row['recording']}.npz").touch()
        return embedding, local, entries

    def _recording(self, path, entry, *_):
        return LocalRGBRecording(
            recording=entry["recording"],
            role=entry["role"],
            start=entry["start"],
            stop=entry["stop"],
            arrays={
                "availability": np.ones(1, dtype=bool),
                "frame_cls": np.zeros((1, 2, 768), dtype=np.float16),
                "projected_cls": np.zeros((1, 2, 32), dtype=np.float32),
                "projected_grid": np.zeros((1, 2, 3, 3, 32), dtype=np.float32),
                "center": np.zeros((1, 2), dtype=np.float32),
                "center_delta": np.zeros((1, 2), dtype=np.float32),
            },
            provenance={},
        )

    def test_loader_rejects_target_alignment_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            embedding, local, entries = self._fixture(Path(tmp))
            np.savez(
                embedding / "train.npz",
                artifact_version=np.int64(1),
                embeddings=np.zeros((len(entries) - 1, 256), dtype=np.float32),
                y=np.zeros(len(entries) - 1, dtype=np.int64),
                boundary=np.zeros(len(entries) - 1, dtype=np.float32),
            )
            with mock.patch(
                "har.local_rgb_expert.development_entries", return_value=entries
            ):
                with self.assertRaisesRegex(ValueError, "target arrays do not align"):
                    load_local_rgb_dataset(local, embedding)

    def test_loader_rejects_protected_final_before_opening_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            embedding, local, entries = self._fixture(Path(tmp))
            config_path = local / "cache_config.json"
            config = json.loads(config_path.read_text())
            config["protected_final_arrays_opened"] = True
            config_path.write_text(json.dumps(config))
            with mock.patch(
                "har.local_rgb_expert.development_entries", return_value=entries
            ), mock.patch("har.local_rgb_expert.np.load") as load:
                with self.assertRaisesRegex(ValueError, "development-only"):
                    load_local_rgb_dataset(local, embedding)
                load.assert_not_called()

    def test_loader_returns_explicit_aligned_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            embedding, local, entries = self._fixture(Path(tmp))
            with mock.patch(
                "har.local_rgb_expert.development_entries", return_value=entries
            ), mock.patch(
                "har.local_rgb_expert._load_projected_recording",
                side_effect=self._recording,
            ):
                dataset = load_local_rgb_dataset(local, embedding)
            self.assertEqual(len(dataset.sequences), len(entries))
            self.assertEqual(dataset.labels.shape, (len(entries),))
            self.assertEqual(dataset.boundaries.shape, (len(entries),))
            self.assertTrue(dataset.availability.all())
            self.assertEqual(len(dataset.recordings), len(entries))


class Phase21EvaluationPreclaimTests(unittest.TestCase):
    def test_input_manifest_drift_is_rejected_before_selection_claim(self):
        config = {"local_rgb": "/local", "embeddings": "/embeddings"}
        with mock.patch(
            "phase21_eval_local_rgb.input_hashes", return_value={"sha256": "current"}
        ):
            with self.assertRaisesRegex(ValueError, "byte manifest drifted"):
                phase21_eval_local_rgb._validate_input_manifest(
                    {**config, "input_hashes": {"sha256": "training"}}
                )

    def test_normalization_hash_drift_is_rejected_before_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "history.json").write_text("[]")
            np.savez(
                run / "normalization.npz",
                mean=np.zeros(2, dtype=np.float32),
                std=np.ones(2, dtype=np.float32),
            )
            config = {
                "feature_dim": 2,
                "history_sha256": sha256_file(run / "history.json"),
                "normalization_sha256": "not-the-current-hash",
            }
            with mock.patch("phase21_eval_local_rgb.validate_training_history"):
                with self.assertRaisesRegex(ValueError, "normalization hash drifted"):
                    phase21_eval_local_rgb._validate_frozen_run_artifacts(run, config)


if __name__ == "__main__":
    unittest.main()
