import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from har.target_fusion import (
    target_fusion_gate,
    target_metrics,
    wrong_object_features,
)
from phase38_target_fusion import validate_probe_prerequisite
from har.evidence import sha256_file


class TargetFusionTests(unittest.TestCase):
    def _probe_report(self, directory, *, decision="stop_before_target_fusion_screen"):
        predictions = Path(directory) / "predictions.npz"
        predictions.write_bytes(b"probe predictions")
        checks = {
            "ordered_strictly_beats_strongest_supported_control": False,
            "nonnegative_evidence_on_both_calibration_subjects": False,
            "target_verb_family_semantics_preserved": True,
            "temporal_shuffle_stays_within_recording_boundaries": True,
            "all_linear_probes_converged": True,
        }
        checks.update({"passed": 3, "failed": 2, "total": 5})
        return {
            "artifact_version": 1,
            "experiment": "phase38_target_action_frozen_feature_probe",
            "target_class_ids": [2, 3, 8, 9],
            "protocol": {
                "fit_subjects": ["P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12"],
                "calibration_subjects": ["P13", "P14"],
                "selection_used_for_fit_checkpoint_or_threshold": False,
                "protected_final_used_for_fit_checkpoint_or_threshold": False,
                "calibration_role_use": "evaluation_only_no_model_or_threshold_selection",
            },
            "controls": {
                "wrong_object_preserves_verb_family": True,
                "temporal_source_rows_sha256": "a" * 64,
                "wrong_object_fit_labels_sha256": "b" * 64,
            },
            "gate": {"decision": decision, "checks": checks},
            "prediction_artifact": {
                "path": predictions.as_posix(),
                "sha256": sha256_file(predictions),
                "format": "npz_allow_pickle_false",
            },
        }

    def test_probe_prerequisite_fails_closed_but_allows_labeled_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.json"
            path.write_text(json.dumps(self._probe_report(directory)))
            with self.assertRaisesRegex(RuntimeError, "registered B3 fusion is prohibited"):
                validate_probe_prerequisite(path, implementation_smoke=False)
            result = validate_probe_prerequisite(path, implementation_smoke=True)
            self.assertFalse(result["passed"])

    def test_probe_prerequisite_rejects_identity_and_prediction_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.json"
            report = self._probe_report(directory)
            report["target_class_ids"] = [0, 1, 2, 3]
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "identity"):
                validate_probe_prerequisite(path, implementation_smoke=True)
            report = self._probe_report(directory)
            path.write_text(json.dumps(report))
            Path(report["prediction_artifact"]["path"]).write_bytes(b"drift")
            with self.assertRaisesRegex(ValueError, "prediction receipt"):
                validate_probe_prerequisite(path, implementation_smoke=True)

    def test_target_metrics_keep_pair_confusion_and_subjects_visible(self):
        labels = np.array([2, 8, 3, 9, 2, 8, 3, 9])
        predictions = np.array([2, 2, 3, 9, 2, 8, 9, 9])
        subjects = np.array(["P13"] * 4 + ["P14"] * 4)
        result = target_metrics(labels, predictions, subjects)
        self.assertEqual(result["updates"], 8)
        self.assertEqual(result["family_confusion"]["2-8"]["errors"], 1)
        self.assertEqual(result["family_confusion"]["3-9"]["errors"], 1)
        self.assertEqual(set(result["by_subject"]), {"P13", "P14"})

    def test_wrong_object_control_swaps_within_subject_when_possible(self):
        features = np.arange(8, dtype=np.float32)[:, None]
        labels = np.array([2, 8, 3, 9, 2, 8, 3, 9])
        subjects = np.array(["P13"] * 4 + ["P14"] * 4)
        swapped, sources = wrong_object_features(
            features, labels, subjects, np.arange(8)
        )
        self.assertEqual(swapped[:, 0].tolist(), [1, 0, 3, 2, 5, 4, 7, 6])
        self.assertTrue(np.all(subjects[sources] == subjects))
        self.assertTrue(np.all(labels[sources] != labels))

    def test_gate_requires_controls_guardrails_and_both_subjects(self):
        def report(macro, confusion, subject_macro, stream_macro=0.4, edit=50.0):
            return {
                "target": {
                    "macro_f1": macro,
                    "family_confusion": {
                        "2-8": {"rate": confusion},
                        "3-9": {"rate": confusion},
                    },
                    "by_subject": {
                        "P13": {"macro_f1": subject_macro},
                        "P14": {"macro_f1": subject_macro},
                    },
                },
                "stream": {"frame_macro_f1": stream_macro, "edit_score": edit},
            }

        reports = {
            "skeleton": report(0.40, 0.25, 0.40),
            "rgb": report(0.42, 0.20, 0.42),
            "late_concat": report(0.44, 0.18, 0.44),
            "factorized": report(0.47, 0.15, 0.47, 0.39, 49.0),
            "wrong_object": report(0.41, 0.24, 0.41),
            "missing": report(0.40, 0.25, 0.40),
        }
        gate = target_fusion_gate(reports, missing_exact=True)
        self.assertTrue(gate["passed"])
        reports["factorized"] = report(0.43, 0.15, 0.43, 0.39, 49.0)
        self.assertFalse(target_fusion_gate(reports, missing_exact=True)["passed"])


if __name__ == "__main__":
    unittest.main()
