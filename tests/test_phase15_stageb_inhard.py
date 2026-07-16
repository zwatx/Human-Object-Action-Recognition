import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import phase15_stageb_inhard as stageb
import phase15_t1_prepare as t1_prepare


class StageBRegressionTests(unittest.TestCase):
    def test_selection_and_qc_counts_are_explicit(self):
        self.assertEqual(len(stageb.select_recordings("train")), 29)
        self.assertEqual(len(stageb.select_recordings("val")), 9)
        self.assertEqual(len(stageb.select_recordings("all")), 38)
        with self.assertRaises(ValueError):
            stageb.select_recordings(recordings=["P01_R01", "P01_R01"])

        source = np.array(
            [
                stageb.CROP_SOURCE_DETECTION,
                stageb.CROP_SOURCE_REUSED,
                stageb.CROP_SOURCE_FALLBACK,
                stageb.CROP_SOURCE_NONE,
            ],
            dtype=np.uint8,
        )
        eof = np.array([False, False, False, True])
        zero = np.array([False, False, True, True])
        self.assertEqual(
            stageb.summarize_qc(source, eof, zero, np.zeros(4, dtype=bool)),
            {
                "true_detection_windows": 1,
                "reused_center_windows": 1,
                "fixed_fallback_windows": 1,
                "no_crop_windows": 0,
                "decode_unavailable_windows": 0,
                "zero_feature_windows": 2,
                "non_eof_zero_feature_windows": 1,
                "eof_windows": 1,
            },
        )

    def test_t1_live_lookup_enforces_shared_dimension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ends = np.array([15, 30])
            frame_time = 0.0084
            step = 4
            contract = {
                "artifact_version": np.int64(stageb.LIVE_ARTIFACT_VERSION),
                "source_kind": stageb.LIVE_SOURCE_KIND,
                "alignment_kind": stageb.LIVE_ALIGNMENT_KIND,
                "sampling_kind": stageb.LIVE_SAMPLING_KIND,
                "model": "dinov2",
                "stride": np.int64(15),
                "ends": ends,
                "rgb_times": stageb.rgb_times_for_ends(ends, step, frame_time),
                "bvh_frame_time_seconds": np.float64(frame_time),
                "bvh_decimation_step": np.int64(step),
            }
            np.savez(
                root / "P01_R01.npz",
                recording="P01_R01",
                feats=np.ones((2, 3), dtype=np.float32),
                **contract,
            )
            np.savez(
                root / "P01_R03.npz",
                recording="P01_R03",
                feats=np.ones((2, 4), dtype=np.float32),
                **contract,
            )
            lookup = t1_prepare.make_inhard_live_rgb_lookup(root, stride=15)
            self.assertEqual(
                lookup("P01_R01", ends, 60, frame_time, step).shape, (2, 3)
            )
            with self.assertRaises(ValueError):
                lookup("P01_R03", ends, 60, frame_time, step)

    def test_window_crops_leaves_post_eof_windows_empty(self):
        frames = np.zeros((8, 20, 20, 3), dtype=np.uint8)
        detector_inputs = []

        def detect(past_frames, index):
            detector_inputs.append((len(past_frames), index))
            return 10, 10

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(stageb, "decode_view_segment", return_value=frames)
            )
            stack.enter_context(
                patch.object(stageb, "glove_center", side_effect=detect)
            )
            stack.enter_context(
                patch.object(stageb, "square_crop", side_effect=lambda frame, *_: frame)
            )
            crops, source, eof, unavailable = stageb.window_crops(
                Path("unused.mp4"), (0, 0, 20, 20), np.array([0.5, 2.0]), 1.0
            )

        self.assertEqual(len(crops[0]), 2)
        self.assertEqual(crops[1], [])
        self.assertEqual(source.tolist(), [stageb.CROP_SOURCE_DETECTION, stageb.CROP_SOURCE_NONE])
        self.assertEqual(eof.tolist(), [False, True])
        self.assertEqual(unavailable.tolist(), [False, False])
        self.assertEqual(detector_inputs, [(3, 2)])

    def test_window_crops_marks_truncated_decode_without_recycling_last_frame(self):
        frames = np.zeros((3, 20, 20, 3), dtype=np.uint8)
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(stageb, "decode_view_segment", return_value=frames)
            )
            stack.enter_context(
                patch.object(stageb, "glove_center", return_value=(10, 10))
            )
            stack.enter_context(
                patch.object(stageb, "square_crop", side_effect=lambda frame, *_: frame)
            )
            crops, source, eof, unavailable = stageb.window_crops(
                Path("unused.mp4"), (0, 0, 20, 20), np.array([0.5, 0.8]), 1.0
            )

        self.assertEqual(len(crops[0]), 2)
        self.assertEqual(crops[1], [])
        self.assertEqual(
            source.tolist(),
            [stageb.CROP_SOURCE_DETECTION, stageb.CROP_SOURCE_NONE],
        )
        self.assertEqual(eof.tolist(), [False, False])
        self.assertEqual(unavailable.tolist(), [False, True])

    def test_exact_bvh_clock_mapping_and_alignment_guard(self):
        np.testing.assert_allclose(
            stageb.rgb_times_for_ends(np.array([15, 30]), 4, 0.0084),
            np.array([0.504, 1.008]),
            rtol=0.0,
            atol=1e-12,
        )
        rows = pd.DataFrame({
            "Action_start_rgb_sec": [0.504, 1.008],
            "Action_start_bvh_frame": [60, 120],
            "Action_end_rgb_sec": [0.756, 1.260],
            "Action_end_bvh_frame": [90, 150],
        })
        qc = stageb.alignment_qc(rows, 0.0084)
        self.assertLess(qc["max_abs_residual_seconds"], 1e-12)
        rows.loc[0, "Action_start_rgb_sec"] += 0.021
        with self.assertRaisesRegex(ValueError, "clocks disagree"):
            stageb.alignment_qc(rows, 0.0084)

    def test_causal_frame_index_always_uses_the_prior_six_hz_slot(self):
        slot = 1.0 / stageb.CROP_FPS
        self.assertEqual(stageb.causal_frame_index(slot, 0.0, 10), 0)
        self.assertEqual(stageb.causal_frame_index(slot + 1e-9, 0.0, 10), 0)
        self.assertEqual(stageb.causal_frame_index(2 * slot - 1e-9, 0.0, 10), 0)
        self.assertEqual(stageb.causal_frame_index(2 * slot, 0.0, 10), 1)
        self.assertIsNone(stageb.causal_frame_index(0.0, 0.0, 10))

    def test_aggregate_sidecar_qc_includes_cached_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_qc = {key: 0 for key in stageb.QC_KEYS}
            for rec, windows, detections, reused, residual in (
                ("P01_R01", 2, 2, 0, 0.004),
                ("P01_R03", 3, 2, 1, 0.003),
            ):
                qc = dict(base_qc)
                qc["true_detection_windows"] = detections
                qc["reused_center_windows"] = reused
                (root / f"{rec}.json").write_text(json.dumps({
                    "recording": rec,
                    "windows": windows,
                    "qc": qc,
                    "alignment_qc": {"max_abs_residual_seconds": residual},
                }))
                np.savez(root / f"{rec}.npz", sentinel=np.array([1]))
            (root / "P02_R01.json").write_text(json.dumps({
                "recording": "P02_R01",
                "windows": 1,
                "qc": base_qc,
                "alignment_qc": {"max_abs_residual_seconds": 0.001},
            }))
            aggregate = stageb.aggregate_sidecar_qc(
                root, ["P01_R01", "P01_R03", "P02_R01"]
            )
            self.assertEqual(aggregate["recording_count"], 2)
            self.assertEqual(aggregate["windows"], 5)
            self.assertEqual(aggregate["totals"]["true_detection_windows"], 4)
            self.assertEqual(aggregate["totals"]["reused_center_windows"], 1)
            self.assertEqual(aggregate["missing_recordings"], ["P02_R01"])
            self.assertEqual(aggregate["max_abs_alignment_residual_seconds"], 0.004)

    def test_low_disk_aborts_before_fetch_and_still_cleans_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb_dir = root / "rgb"
            rgb_dir.mkdir()
            argv = [
                "phase15_stageb_inhard.py",
                "--csv", str(root / "InHARD.csv"),
                "--out", str(root / "out2"),
                "--recordings", "P01_R01",
            ]
            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(patch.object(stageb, "RGB_DIR", rgb_dir))
                stack.enter_context(
                    patch.object(stageb.pd, "read_csv", return_value=pd.DataFrame())
                )
                stack.enter_context(patch.object(stageb, "load_encoder", return_value=object()))
                stack.enter_context(patch.object(stageb, "get_device", return_value="cpu"))
                stack.enter_context(patch.object(stageb, "locate_target", return_value=(123, 1)))
                stack.enter_context(
                    patch.object(
                        shutil,
                        "disk_usage",
                        return_value=SimpleNamespace(
                            total=100, used=0, free=10_000_000_000
                        ),
                    )
                )
                fetch = stack.enter_context(patch.object(stageb, "fetch_block"))
                reset = stack.enter_context(patch.object(stageb, "reset_volumes"))
                with self.assertRaises(SystemExit):
                    stageb.main()
                fetch.assert_not_called()
                reset.assert_called_once_with()

    def test_remote_exception_deletes_video_and_cleans_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb_dir = root / "rgb"
            rgb_dir.mkdir()
            video = rgb_dir / "P01_R01.mp4"

            def fail_after_fetch(_block):
                video.write_bytes(b"partial")
                raise RuntimeError("injected fetch failure")

            argv = [
                "phase15_stageb_inhard.py",
                "--csv", str(root / "InHARD.csv"),
                "--out", str(root / "out"),
                "--recordings", "P01_R01",
            ]
            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(patch.object(stageb, "RGB_DIR", rgb_dir))
                stack.enter_context(
                    patch.object(stageb.pd, "read_csv", return_value=pd.DataFrame())
                )
                stack.enter_context(patch.object(stageb, "load_encoder", return_value=object()))
                stack.enter_context(patch.object(stageb, "get_device", return_value="cpu"))
                stack.enter_context(patch.object(stageb, "locate_target", return_value=(123, 1)))
                stack.enter_context(
                    patch.object(
                        shutil,
                        "disk_usage",
                        return_value=SimpleNamespace(
                            total=100, used=0, free=100_000_000_000
                        ),
                    )
                )
                stack.enter_context(
                    patch.object(stageb, "fetch_block", side_effect=fail_after_fetch)
                )
                reset = stack.enter_context(patch.object(stageb, "reset_volumes"))
                with self.assertRaisesRegex(RuntimeError, "injected fetch failure"):
                    stageb.main()

                self.assertFalse(video.exists())
                reset.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
