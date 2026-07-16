import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase21_cache_local_rgb as cache_script
from har.local_rgb import (
    array_manifest,
    canonical_array_digest,
    development_entries,
    load_validated_artifact,
    select_entries,
    validate_arrays,
    write_artifact,
)
from har.rgb import causal_glove_center, clamp_square_center


def valid_arrays(updates=2):
    ends = np.arange(1, updates + 1, dtype=np.int64) * 15
    update_times = ends.astype(np.float64) / 30.0
    available = np.ones((updates, 2), dtype=bool)
    source = np.ones((updates, 2), dtype=np.uint8)
    centers = np.full((updates, 2, 2), 0.5, dtype=np.float32)
    return {
        "ends": ends,
        "update_rgb_times": update_times,
        "frame_slot_times": np.maximum(update_times[:, None] - [[1 / 3, 1 / 6]], 0),
        "frame_time_upper_bounds": np.maximum(
            update_times[:, None] - [[1 / 6, 0]], 0
        ),
        "frame_indices": np.tile(np.array([1, 2], dtype=np.int64), (updates, 1)),
        "frame_cls": np.ones((updates, 2, 768), dtype=np.float16),
        "patch_grid": np.ones((updates, 2, 3, 3, 768), dtype=np.float16),
        "crop_center_norm": centers,
        "crop_center_delta_norm": np.zeros_like(centers),
        "crop_source": source,
        "localization_valid": source == 1,
        "available": available,
        "eof": np.zeros(updates, dtype=bool),
        "decode_unavailable": np.zeros(updates, dtype=bool),
    }


def artifact_contract(arrays):
    return {
        "recording": "P01_R01",
        "role": "fit",
        "sequence_slice": [0, len(arrays["ends"])],
        "ends": arrays["ends"],
        "update_rgb_times": arrays["update_rgb_times"],
        "encoder": {"revision": "registered"},
        "source": {
            "sequence_index_sha256": "index",
            "inhard_csv_sha256": "csv",
            "stream_sha256": "stream",
        },
    }


def artifact_sidecar(arrays, contract):
    available = np.all(arrays["available"], axis=1)
    fresh = np.all(arrays["localization_valid"], axis=1)
    fallback = available & ~fresh
    return {
        **{
            name: contract[name]
            for name in ("recording", "role", "sequence_slice", "encoder", "source")
        },
        "qc": {
            "available_updates": int(available.sum()),
            "availability_rate": float(available.mean()),
            "fresh_localization_updates": int(fresh.sum()),
            "fresh_localization_rate": float(fresh.mean()),
            "fallback_or_reuse_updates": int(fallback.sum()),
            "fallback_or_reuse_rate": float(fallback.mean()),
            "eof_updates": int(arrays["eof"].sum()),
            "decode_unavailable_updates": int(arrays["decode_unavailable"].sum()),
        },
        "prefix_check": {
            "metadata_equal": True,
            "crop_pixels_equal": True,
            "cls_min_cosine": 1.0,
            "patch_grid_min_cosine": 1.0,
            "threshold": 0.99999,
            "passed": True,
        },
    }


class LocalRGBCacheTests(unittest.TestCase):
    def test_registered_development_entries_are_exact_and_final_is_rejected(self):
        root = Path(__file__).resolve().parents[1]
        index_path = root / "data/processed_xsubject_phase16/sequence_index.json"
        if not index_path.exists():
            self.skipTest("registered sequence index is unavailable")
        entries = development_entries(json.loads(index_path.read_text()))
        self.assertEqual(len(entries), 29)
        self.assertEqual(sum(row["stop"] - row["start"] for row in entries), 23603)
        self.assertEqual(
            {role: sum(row["role"] == role for row in entries) for role in ("fit", "calibration", "selection")},
            {"fit": 22, "calibration": 3, "selection": 4},
        )
        with self.assertRaisesRegex(ValueError, "final"):
            select_entries(entries, ["P02_R01"])

    def test_causal_glove_center_only_evaluates_the_prefix_endpoint(self):
        frames = np.zeros((5, 8, 8, 3), dtype=np.uint8)
        with patch("har.rgb.glove_center", return_value=(3, 4)) as detector:
            self.assertEqual(causal_glove_center(frames), (3, 4))
        detector.assert_called_once()
        called_frames, called_index = detector.call_args.args
        self.assertIs(called_frames, frames)
        self.assertEqual(called_index, 4)
        self.assertIsNone(causal_glove_center(frames[:2]))

    def test_applied_crop_center_matches_integer_pixel_crop(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        center = clamp_square_center(frame, 151.9, 101.8, side=176)
        self.assertEqual(center, (151.0, 101.0))
        self.assertTrue(all(float(value).is_integer() for value in center))

    def test_window_sampling_is_prefix_causal_and_keeps_two_frames_ordered(self):
        frames = np.stack(
            [np.full((20, 20, 3), index, dtype=np.uint8) for index in range(8)]
        )
        prefixes = []

        def locate(prefix):
            prefixes.append(len(prefix))
            return 10, 10

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(cache_script, "decode_view_segment", return_value=frames)
            )
            stack.enter_context(
                patch.object(cache_script, "causal_glove_center", side_effect=locate)
            )
            stack.enter_context(
                patch.object(cache_script, "clamp_square_center", side_effect=lambda _, x, y: (x, y))
            )
            stack.enter_context(
                patch.object(
                    cache_script,
                    "square_crop",
                    side_effect=lambda frame, *_: frame,
                )
            )
            values = cache_script.causal_window_samples(
                Path("unused.mp4"), (20, 20, 0, 0), np.array([0.5]), 1.0
            )
        self.assertEqual(prefixes, [3])
        self.assertEqual(int(values["samples"][0][0][0, 0, 0]), 1)
        self.assertEqual(int(values["samples"][0][1][0, 0, 0]), 2)
        self.assertTrue(np.all(values["frame_time_upper_bounds"] <= 0.5))
        self.assertEqual(values["crop_source"].tolist(), [[1, 1]])

    def test_appended_future_decode_frames_cannot_change_prefix_outputs(self):
        short = np.stack(
            [np.full((20, 20, 3), index, dtype=np.uint8) for index in range(3)]
        )
        long = np.concatenate(
            [short, np.full((5, 20, 20, 3), 99, dtype=np.uint8)], axis=0
        )

        def run(frames):
            with patch.object(cache_script, "decode_view_segment", return_value=frames), patch.object(
                cache_script, "causal_glove_center", return_value=(10, 10)
            ), patch.object(
                cache_script, "clamp_square_center", side_effect=lambda _, x, y: (x, y)
            ), patch.object(
                cache_script, "square_crop", side_effect=lambda frame, *_: frame.copy()
            ):
                return cache_script.causal_window_samples(
                    Path("unused.mp4"), (20, 20, 0, 0), np.array([0.5]), 1.0
                )

        first, second = run(short), run(long)
        for name in first:
            if name == "samples":
                for left, right in zip(first[name][0], second[name][0]):
                    np.testing.assert_array_equal(left, right)
            else:
                np.testing.assert_array_equal(first[name], second[name])

    def test_fixed_fallback_is_not_misreported_as_reused_detection(self):
        frames = np.zeros((8, 200, 200, 3), dtype=np.uint8)
        with patch.object(cache_script, "decode_view_segment", return_value=frames), patch.object(
            cache_script, "causal_glove_center", return_value=None
        ):
            values = cache_script.causal_window_samples(
                Path("unused.mp4"), (200, 200, 0, 0), np.array([0.5, 0.8]), 1.0
            )
        self.assertEqual(values["crop_source"].tolist(), [[3, 3], [3, 3]])
        self.assertFalse(values["localization_valid"].any())

    def test_spatial_encoder_outputs_are_kept_per_frame(self):
        samples = [[np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)]]

        def encode(images):
            self.assertEqual(len(images), 2)
            cls = np.stack([np.full(768, index + 1, np.float32) for index in range(2)])
            grid = np.stack(
                [np.full((3, 3, 768), index + 3, np.float32) for index in range(2)]
            )
            return cls, grid

        cls, grid = cache_script.encode_samples(samples, np.ones((1, 2), bool), encode)
        self.assertEqual(cls.shape, (1, 2, 768))
        self.assertEqual(grid.shape, (1, 2, 3, 3, 768))
        self.assertEqual(float(cls[0, 0, 0]), 1.0)
        self.assertEqual(float(cls[0, 1, 0]), 2.0)
        self.assertEqual(float(grid[0, 0, 0, 0, 0]), 3.0)
        self.assertEqual(float(grid[0, 1, 0, 0, 0]), 4.0)

    def test_real_prefix_check_compares_pixels_metadata_and_features(self):
        arrays = valid_arrays(1)
        samples = [[
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.ones((4, 4, 3), dtype=np.uint8),
        ]]
        full = {**arrays, "samples": samples}

        def encode(images):
            values = np.asarray([image.mean() + 1 for image in images], np.float32)
            cls = np.repeat(values[:, None], 768, axis=1)
            grid = np.repeat(cls[:, None, None, :], 3, axis=1)
            grid = np.repeat(grid, 3, axis=2)
            return cls, grid

        cls, grid = cache_script.encode_samples(samples, arrays["available"], encode)
        with patch.object(cache_script, "causal_window_samples", return_value=full):
            result = cache_script.real_prefix_check(
                Path("unused.mp4"),
                (4, 4, 0, 0),
                arrays["update_rgb_times"],
                1.0,
                full,
                cls,
                grid,
                encode,
            )
        self.assertTrue(result["passed"])
        self.assertTrue(result["crop_pixels_equal"])
        self.assertGreaterEqual(result["patch_grid_min_cosine"], 0.99999)

    def test_aggregate_qc_requires_cross_split_coverage(self):
        entries = [
            {"recording": "P01_R01", "role": "fit"},
            {"recording": "P03_R01", "role": "fit"},
            {"recording": "P13_R01", "role": "calibration"},
            {"recording": "P15_R01", "role": "selection"},
        ]
        sidecars = {
            row["recording"]: {
                "updates": 10,
                "qc": {
                    "available_updates": 10,
                    "fresh_localization_updates": 10,
                    "fallback_or_reuse_updates": 0,
                },
                "prefix_check": {"passed": True},
            }
            for row in entries
        }
        arrays_by_recording = {
            row["recording"]: valid_arrays(10) for row in entries
        }
        result = cache_script.aggregate_qc(entries, arrays_by_recording, sidecars)
        self.assertEqual(result["scope"], "cross_split_smoke")
        self.assertTrue(result["gate"]["passed"])
        result = cache_script.aggregate_qc(entries[:3], arrays_by_recording, sidecars)
        self.assertEqual(result["scope"], "benchmark_only")
        self.assertFalse(result["gate"]["evaluated"])

    def test_coverage_breakdown_uses_source_endpoint_labels(self):
        entries = [
            {"recording": "FIT", "role": "fit", "stream": "FIT.npz"},
            {"recording": "CAL", "role": "calibration", "stream": "CAL.npz"},
            {"recording": "SEL", "role": "selection", "stream": "SEL.npz"},
        ]
        arrays_by_recording = {row["recording"]: valid_arrays(2) for row in entries}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for row in entries:
                gt = np.full(31, -1, dtype=np.int64)
                gt[[15, 30]] = [2, 8]
                np.savez(
                    root / row["stream"],
                    ends=arrays_by_recording[row["recording"]]["ends"],
                    gt=gt,
                )
            result = cache_script.coverage_breakdown(
                entries, arrays_by_recording, root
            )
        self.assertEqual(result["by_role"]["fit"]["updates"], 2)
        self.assertEqual(
            result["by_target_family"]["take_put_screwdriver"]["all_roles"]["updates"],
            3,
        )
        self.assertEqual(
            result["by_target_family"]["take_put_component"]["by_role"]["selection"]["updates"],
            1,
        )

    def test_canonical_hash_and_atomic_artifact_validation(self):
        little = np.array([[1, 2], [3, 4]], dtype="<i4")
        big = little.astype(">i4")
        fortran = np.asfortranarray(little)
        self.assertEqual(canonical_array_digest(little), canonical_array_digest(big))
        self.assertEqual(canonical_array_digest(little), canonical_array_digest(fortran))
        self.assertNotEqual(
            canonical_array_digest(little), canonical_array_digest(little.astype(np.int64))
        )
        arrays = valid_arrays()
        validate_arrays(arrays, 2)
        contract = artifact_contract(arrays)
        sidecar_input = artifact_sidecar(arrays, contract)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "P01_R01.npz"
            sidecar = write_artifact(path, arrays, sidecar_input)
            loaded, stored = load_validated_artifact(path, contract)
            self.assertEqual(stored, sidecar)
            self.assertEqual(stored["array_manifest"], array_manifest(loaded))
            stored["array_manifest"]["sha256"] = "0" * 64
            path.with_suffix(".json").write_text(json.dumps(stored))
            with self.assertRaisesRegex(ValueError, "manifest drifted"):
                load_validated_artifact(path, contract)

    def test_artifact_validation_binds_sidecar_and_exact_update_identity(self):
        arrays = valid_arrays()
        contract = artifact_contract(arrays)
        sidecar = artifact_sidecar(arrays, contract)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "P01_R01.npz"
            write_artifact(path, arrays, sidecar)
            stored = json.loads(path.with_suffix(".json").read_text())
            stored["recording"] = "P15_R01"
            stored["role"] = "selection"
            path.with_suffix(".json").write_text(json.dumps(stored))
            with self.assertRaisesRegex(ValueError, "recording contract drifted"):
                load_validated_artifact(path, contract)

            stored["recording"] = contract["recording"]
            stored["role"] = contract["role"]
            path.with_suffix(".json").write_text(json.dumps(stored))
            changed = {**contract, "ends": contract["ends"].copy()}
            changed["ends"][0] += 1
            with self.assertRaisesRegex(ValueError, "update ends drifted"):
                load_validated_artifact(path, changed)

    def test_validation_rejects_future_frame_and_nonzero_missing_sentinel(self):
        arrays = valid_arrays()
        arrays["frame_time_upper_bounds"][0, 1] = arrays["update_rgb_times"][0] + 0.1
        with self.assertRaisesRegex(ValueError, "after its update"):
            validate_arrays(arrays, 2)
        arrays = valid_arrays()
        arrays["available"][0, 0] = False
        with self.assertRaisesRegex(ValueError, "jointly available"):
            validate_arrays(arrays, 2)

    def test_validation_rejects_incoherent_semantic_metadata(self):
        arrays = valid_arrays()
        arrays["update_rgb_times"][1] = arrays["update_rgb_times"][0]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_arrays(arrays, 2)

        arrays = valid_arrays()
        arrays["crop_center_delta_norm"][1] = 0.1
        with self.assertRaisesRegex(ValueError, "do not reproduce"):
            validate_arrays(arrays, 2)

    def test_benchmark_cls_reconstructs_registered_stageb_control(self):
        root = Path(__file__).resolve().parents[1]
        localized = root / "data/phase21_local_rgb/P01_R01.npz"
        baseline = root / "data/rgb_stream_features/inhard_s1/P01_R01.npz"
        if not localized.exists() or not baseline.exists():
            self.skipTest("P01_R01 localized benchmark is unavailable")
        with np.load(localized, allow_pickle=False) as values:
            cls = np.asarray(values["frame_cls"], dtype=np.float32)
        with np.load(baseline, allow_pickle=False) as values:
            expected = np.asarray(values["feats"], dtype=np.float32)
        reconstructed = cls.mean(axis=1)
        reconstructed /= np.maximum(
            np.linalg.norm(reconstructed, axis=1, keepdims=True), 1e-8
        )
        cosine = np.sum(reconstructed * expected, axis=1)
        self.assertGreaterEqual(float(cosine.min()), 0.99999)


if __name__ == "__main__":
    unittest.main()
