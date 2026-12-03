import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from har.causal_seg import endpoint_targets
from har.stream_audit import (
    audit_stream_predictions,
    paired_bootstrap_deltas,
    percentile_bootstrap,
)


class StreamAuditTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        (self.data / "streams").mkdir(parents=True)
        self.gt = np.asarray([-1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
        self.ends = np.asarray([1, 3, 5], dtype=np.int64)
        self.labels, self.boundaries = endpoint_targets(self.gt, self.ends, 2)
        np.savez_compressed(
            self.data / "streams" / "R1.npz",
            artifact_version=np.int64(1),
            recording=np.asarray("R1"),
            gt=self.gt,
            ends=self.ends,
        )
        (self.data / "classes.json").write_text(json.dumps([
            {"id": 0, "label": "zero"},
            {"id": 1, "label": "one"},
            {"id": 2, "label": "background"},
        ]))
        self.index = self.root / "sequence_index.json"
        self.index.write_text(json.dumps({
            "artifact_version": 1,
            "splits": {"val": [{
                "recording": "R1", "start": 0, "stop": 3,
                "stream": "streams/R1.npz", "frames": 7, "updates": 3,
                "segments": [],
            }]},
        }))
        self.probabilities = np.asarray([
            [0.05, 0.05, 0.90],
            [0.60, 0.30, 0.10],
            [0.35, 0.55, 0.10],
        ], dtype=np.float32)
        self.boundary_probabilities = np.zeros(3, dtype=np.float32)
        # With sustain=2, each one-update candidate is rejected.
        self.deployed = np.asarray([2, 2, 2], dtype=np.int64)
        self.prediction = self.root / "stream_predictions.npz"
        self._write_prediction()
        self.report = self.root / "stream_report.json"
        self.report.write_text(json.dumps({
            "data": str(self.data),
            "embedding_data": str(self.root),
            "window": 3,
            "decoder_sustain": 2,
            "boundary_threshold": 0.5,
            "decoder_refractory_updates": 0,
            "recordings": 1,
            "prediction_artifact": {
                "artifact_version": 1,
                "path": "stream_predictions.npz",
                "updates": 3,
            },
            "metrics": [{
                "f1_50": 0.0,
                "recall_by_duration_bucket": {"lt_1s": {"recall": 0.0}},
                "transition_recovery": {"background_to_action": {"stable_detections": 0}},
                "decoded_transition_events": {},
                "boundary_recall_by_transition_kind": {},
                "boundary_counts": {"tp": 0, "fp": 0, "fn": 2},
                "calibration": {"boundary": {"ece": 0.5}},
            }],
        }))

    def tearDown(self):
        self.temporary.cleanup()

    def _write_prediction(self, **overrides):
        arrays = {
            "artifact_version": np.int64(1),
            "class_probabilities": self.probabilities,
            "boundary_probabilities": self.boundary_probabilities,
            "decoded_class_ids": self.deployed,
            "target_class_ids": self.labels,
            "boundary_targets": self.boundaries,
            "sequence_starts": np.asarray([0], dtype=np.int64),
            "sequence_stops": np.asarray([3], dtype=np.int64),
            "sequence_recordings": np.asarray(["R1"]),
            "background_id": np.int64(2),
        }
        arrays.update(overrides)
        np.savez_compressed(self.prediction, **arrays)

    def audit(self, samples=40):
        return audit_stream_predictions(
            self.prediction, self.report, self.index, self.data,
            bootstrap_samples=samples, seed=7,
        )

    def test_rejects_source_alignment_drift(self):
        self._write_prediction(target_class_ids=np.asarray([2, 1, 1]))
        with self.assertRaisesRegex(ValueError, "target classes disagree"):
            self.audit()

    def test_rejects_report_prediction_hash_before_loading_array(self):
        report = json.loads(self.report.read_text())
        report["prediction_artifact"]["sha256"] = "0" * 64
        self.report.write_text(json.dumps(report))
        with patch("har.stream_audit.np.load") as load:
            with self.assertRaisesRegex(ValueError, "prediction artifact SHA-256"):
                self.audit()
            load.assert_not_called()

    def test_reports_raw_deployed_and_boundary_oracle_behavior(self):
        result = self.audit()
        metrics = result["metrics"]
        self.assertGreater(metrics["raw_argmax"]["f1_50"], metrics["deployed_decoded"]["f1_50"])
        oracle = metrics["oracle_2x2"]
        self.assertGreater(
            oracle["predicted_class_gt_interval_boundary"]["f1_50"],
            oracle["predicted_class_predicted_boundary"]["f1_50"],
        )
        self.assertIn("endpoint", result["scope"]["oracle_limit"])
        self.assertEqual(len(result["provenance"]["source_streams"][0]["sha256"]), 64)

    def test_top_k_actionness_and_per_class_segments(self):
        metrics = self.audit()["metrics"]
        self.assertAlmostEqual(metrics["top_k_endpoint_accuracy"]["top_1"], 1.0)
        self.assertGreaterEqual(metrics["top_k_endpoint_accuracy"]["top_2"], metrics["top_k_endpoint_accuracy"]["top_1"])
        self.assertAlmostEqual(metrics["actionness"]["auroc"], 1.0)
        self.assertAlmostEqual(metrics["actionness"]["auprc"], 1.0)
        self.assertEqual(len(metrics["per_class_segment_iou_50"]), 2)
        persisted = metrics["persisted_deployed_duration_transition_diagnostics"]
        self.assertIn("recall_by_duration_bucket", persisted)
        self.assertEqual(persisted["boundary_calibration"]["ece"], 0.5)

    def test_rejects_persisted_metric_mismatch(self):
        report = json.loads(self.report.read_text())
        report["metrics"][0]["f1_50"] = 0.25
        self.report.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "persisted report F1@50 disagrees"):
            self.audit()

    def test_bootstrap_is_deterministic_and_pairing_is_strict(self):
        rows = self.audit()["per_recording"]
        self.assertEqual(percentile_bootstrap(rows, 50, 3), percentile_bootstrap(rows, 50, 3))
        subject_rows = [
            {**rows[0], "recording": "P01_R01"},
            {**rows[0], "recording": "P01_R02"},
            {**rows[0], "recording": "P02_R01"},
        ]
        subject_result = percentile_bootstrap(subject_rows, 50, 3, "subject")
        self.assertEqual(subject_result, percentile_bootstrap(subject_rows, 50, 3, "subject"))
        self.assertEqual(subject_result["clusters"], 2)
        paired = paired_bootstrap_deltas(rows, rows, 50, 3)
        self.assertEqual(paired["point_estimate"], 0.0)
        mismatched = [{**rows[0], "recording": "different"}]
        with self.assertRaisesRegex(ValueError, "recording sets differ"):
            paired_bootstrap_deltas(rows, mismatched, 5, 0)

    def test_paired_audit_rejects_different_source_timeline(self):
        baseline = self.audit()
        baseline["provenance"]["source_streams"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different source timelines"):
            audit_stream_predictions(
                self.prediction,
                self.report,
                self.index,
                self.data,
                bootstrap_samples=5,
                seed=7,
                baseline_audit=baseline,
            )


if __name__ == "__main__":
    unittest.main()
