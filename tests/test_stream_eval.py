import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from har import stream_eval


class StreamEvalRegressionTests(unittest.TestCase):
    def test_onset_confirmation_uses_observed_grid_and_stops_at_segment_end(self):
        segments = [
            {"class_id": 1, "start": 0, "end": 5, "duration_frames": 6},
            {"class_id": 2, "start": 6, "end": 10, "duration_frames": 5},
            {"class_id": 1, "start": 11, "end": 20, "duration_frames": 10},
        ]
        report = stream_eval.onset_stats(segments, [0, 5, 10, 15, 20, 25], [1, 1, 2, 0, 1, 1], 5, 2, 10)
        self.assertEqual(report["detected"], 1)
        self.assertEqual(report["skipped_short_segments"], 1)
        self.assertEqual(report["latencies_sec"], [0.5])

    def test_window2_recomputes_oracle_features(self):
        """W72 and W128 must not reuse the same oracle feature assignment."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            poses = root / "poses"
            out = root / "out"
            data.mkdir()
            poses.mkdir()

            classes = [{"id": 0, "label": "action"}]
            (data / "classes.json").write_text(json.dumps(classes))
            (data / "val_meta.json").write_text(
                json.dumps(
                    [
                        {
                            "file": "scan/one",
                            "row": 0,
                            "start_frame": 0,
                            "end_frame": 80,
                        },
                        {
                            "file": "scan/one",
                            "row": 1,
                            "start_frame": 81,
                            "end_frame": 120,
                        },
                    ]
                )
            )
            features = root / "features.npz"
            np.savez(features, val=np.array([[10.0], [20.0]], dtype=np.float32))
            segments_path = root / "segments.json"
            segments_path.write_text(
                json.dumps({
                    "database": {
                        "scan/one": {"subset": "testing", "annotation": []}
                    }
                })
            )
            np.save(poses / "scan__one.npy", np.zeros((121, 17, 3), dtype=np.float32))

            segments = [
                {
                    "class_id": 0,
                    "start": 0,
                    "end": 80,
                    "duration_frames": 81,
                    "label": "action",
                },
                {
                    "class_id": 0,
                    "start": 81,
                    "end": 120,
                    "duration_frames": 40,
                    "label": "action",
                },
            ]
            seen_rgb = []

            def fake_windows(_pose, window, _stride):
                self.assertIn(window, (72, 128))
                return np.zeros((1, 3, 64, 17), dtype=np.float32), np.array([120])

            def fake_predict(_model, _windows, _device, rgb=None, **_kwargs):
                seen_rgb.append(np.array(rgb, copy=True))
                return np.ones((1, 1), dtype=np.float32)

            argv = [
                "stream_eval",
                "--dataset", "ikea",
                "--data", str(data),
                "--run", str(root / "run"),
                "--segments", str(segments_path),
                "--pose-cache", str(poses),
                "--window", "72",
                "--window2", "128",
                "--stride", "120",
                "--thresholds", "0",
                "--rgb-oracle",
                "--oracle-data", str(data),
                "--oracle-features", str(features),
                "--out", str(out),
            ]
            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(
                    patch.object(
                        stream_eval,
                        "load_model",
                        return_value=(object(), classes, {"rgb_dim": 1}),
                    )
                )
                stack.enter_context(
                    patch.object(
                        stream_eval,
                        "ikea_timeline",
                        return_value=(np.zeros(121, dtype=np.int64), segments),
                    )
                )
                stack.enter_context(patch.object(stream_eval, "ikea_windows", fake_windows))
                stack.enter_context(patch.object(stream_eval, "predict_windows", fake_predict))
                stack.enter_context(patch.object(stream_eval, "plot_timeline"))
                stack.enter_context(patch.object(stream_eval, "plot_latency_cdf"))
                stack.enter_context(patch.object(stream_eval, "plot_metrics_vs_threshold"))
                stack.enter_context(patch("builtins.print"))
                stream_eval.main()

            self.assertEqual(len(seen_rgb), 2)
            np.testing.assert_array_equal(seen_rgb[0], [[20.0]])
            np.testing.assert_array_equal(seen_rgb[1], [[10.0]])

    def test_t1_meta_is_rejected_for_oracle_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feats = root / "features.npz"
            np.savez(feats, val=np.ones((1, 2), dtype=np.float32))
            meta_path = root / "val_meta.json"
            meta_path.write_text(json.dumps([{"row": -1, "file": "recording"}]))
            with self.assertRaises(SystemExit):
                stream_eval.load_oracle_features(feats, root, "testing")

            meta_path.write_text(json.dumps([{"row": 7, "file": "recording"}]))
            values, meta = stream_eval.load_oracle_features(feats, root, "testing")
            self.assertEqual(meta[0]["row"], 7)
            np.testing.assert_array_equal(values, np.ones((1, 2), dtype=np.float32))

            np.savez(
                feats,
                val=np.ones((1, 2), dtype=np.float32),
                source_kind="live",
            )
            with self.assertRaises(SystemExit):
                stream_eval.load_oracle_features(feats, root, "testing")

            np.savez(feats, val=np.ones((2, 2), dtype=np.float32))
            with self.assertRaises(SystemExit):
                stream_eval.load_oracle_features(feats, root, "testing")

    def test_decoder_can_emit_background_at_tau_zero(self):
        probs = np.array([[0.05, 0.05, 0.90]], dtype=np.float64)
        conf, pred = stream_eval.decoded_predictions(
            probs, np.eye(3, dtype=np.float64), has_bg_output=True
        )
        self.assertEqual(pred.tolist(), [-1])
        self.assertEqual(
            stream_eval.threshold_predictions(conf, pred, tau=0.0).tolist(), [-1]
        )

    def test_median_smoothing_rejects_nonpositive_window(self):
        probs = np.array([[0.2, 0.8], [0.6, 0.4]], dtype=np.float32)
        with self.assertRaises(SystemExit):
            stream_eval.smooth_probs(probs, "median", 0)
        smoothed = stream_eval.smooth_probs(probs, "median", 3)
        self.assertTrue(np.isfinite(smoothed).all())
        np.testing.assert_allclose(smoothed[1], [0.4, 0.6])

    def test_live_features_require_exact_recording_grid_and_dimension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "P01_R01.npz"
            frame_time = 0.0084
            step = 4
            ends = np.array([15, 30])
            np.savez(
                path,
                artifact_version=np.int64(stream_eval.LIVE_ARTIFACT_VERSION),
                source_kind=stream_eval.LIVE_SOURCE_KIND,
                alignment_kind=stream_eval.LIVE_ALIGNMENT_KIND,
                sampling_kind=stream_eval.LIVE_SAMPLING_KIND,
                model=stream_eval.LIVE_MODEL,
                recording="P01_R01",
                stride=np.int64(15),
                ends=ends,
                rgb_times=ends * step * frame_time,
                bvh_frame_time_seconds=np.float64(frame_time),
                bvh_decimation_step=np.int64(step),
                feats=np.ones((2, 3), dtype=np.float32),
            )
            loaded = stream_eval.load_live_features(
                root, "P01_R01", ends, expected_dim=3, expected_stride=15,
                expected_frame_time=frame_time, expected_decimation_step=step,
            )
            self.assertEqual(loaded.shape, (2, 3))
            with self.assertRaises(ValueError):
                stream_eval.load_live_features(root, "P01_R01", np.array([15, 45]))
            with self.assertRaises(ValueError):
                stream_eval.load_live_features(
                    root, "P01_R01", np.array([15, 30]), expected_dim=4
                )

            np.savez(path, ends=ends, feats=np.ones((2, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "missing required arrays"):
                stream_eval.load_live_features(root, "P01_R01", ends)

    def test_live_features_reject_inconsistent_rgb_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ends = np.array([15, 30])
            np.savez(
                root / "P01_R01.npz",
                artifact_version=np.int64(stream_eval.LIVE_ARTIFACT_VERSION),
                source_kind=stream_eval.LIVE_SOURCE_KIND,
                alignment_kind=stream_eval.LIVE_ALIGNMENT_KIND,
                sampling_kind=stream_eval.LIVE_SAMPLING_KIND,
                model=stream_eval.LIVE_MODEL,
                recording="P01_R01",
                stride=np.int64(15),
                ends=ends,
                rgb_times=np.array([0.5, 1.0]),
                bvh_frame_time_seconds=np.float64(0.0084),
                bvh_decimation_step=np.int64(4),
                feats=np.ones((2, 3), dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "RGB timestamps"):
                stream_eval.load_live_features(root, "P01_R01", ends)


if __name__ == "__main__":
    unittest.main()
