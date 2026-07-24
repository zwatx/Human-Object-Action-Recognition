import csv
import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from har.target_benchmark import (
    TARGET_CLASS_IDS,
    build_report,
    classification_metrics,
    cluster_bootstrap,
    render_html,
    report_csv,
    target_run_ids,
    validate_calibration_recordings,
)


class TargetBenchmarkTests(unittest.TestCase):
    def test_target_runs_split_on_gap_label_and_recording(self):
        runs = target_run_ids(
            np.asarray([10, 11, 13, 14, 15, 16]),
            np.asarray([2, 2, 2, 3, 3, 3]),
            np.asarray(["P13_R01", "P13_R01", "P13_R01", "P13_R01", "P13_R01", "P14_R01"]),
        )
        np.testing.assert_array_equal(runs, [0, 0, 1, 2, 2, 3])

    def test_calibration_recordings_reject_sealed_subjects(self):
        validate_calibration_recordings(np.asarray(["P13_R01", "P14_R01"]))
        with self.assertRaisesRegex(ValueError, "sealed subject"):
            validate_calibration_recordings(np.asarray(["P13_R01", "P15_R01"]))
        with self.assertRaisesRegex(ValueError, "sealed subject"):
            validate_calibration_recordings(np.asarray(["P13_R01", "P02_R01"]))

    def test_metrics_report_action_axes_and_confusion(self):
        labels = np.asarray(TARGET_CLASS_IDS)
        predictions = np.asarray([8, 2, 9, 9])
        metrics = classification_metrics(labels, predictions)
        self.assertEqual(metrics["error_taxonomy"]["wrong_object_same_verb"], 1)
        self.assertEqual(metrics["error_taxonomy"]["wrong_verb_same_object"], 2)
        self.assertEqual(metrics["error_taxonomy"]["correct"], 1)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 4)
        self.assertEqual(metrics["per_class"]["9"]["support"], 1)

    def test_bootstrap_is_deterministic_and_stratified(self):
        labels = np.repeat(np.asarray(TARGET_CLASS_IDS), 4)
        runs = np.arange(len(labels))
        predictions = {
            "ordered": labels.copy(),
            "localized_cls": np.roll(labels, 1),
        }
        first = cluster_bootstrap(
            labels, predictions, runs, resamples=100, seed=17
        )
        second = cluster_bootstrap(
            labels, predictions, runs, resamples=100, seed=17
        )
        self.assertEqual(first, second)
        self.assertEqual(first["runs_by_class"], {"2": 4, "3": 4, "8": 4, "9": 4})
        self.assertEqual(
            first["condition_intervals"]["ordered"]["macro_f1"],
            {"low": 1.0, "high": 1.0},
        )

    def test_outputs_are_portable_and_use_generic_language(self):
        labels = np.asarray(TARGET_CLASS_IDS)
        condition_names = (
            "ordered",
            "localized_cls",
            "temporal_shuffle",
            "spatial_permutation",
            "wrong_object",
        )
        condition_metrics = {
            name: classification_metrics(labels, np.roll(labels, index))
            for index, name in enumerate(condition_names)
        }
        metrics = condition_metrics["ordered"]
        interval = {"low": 1.0, "high": 1.0}
        report = {
            "metrics": condition_metrics,
            "uncertainty": {
                "resamples": 100,
                "runs": 4,
                "ordered_minus_condition_macro_f1_intervals": {
                    name: {"low": 0.0, "high": 0.0}
                    for name in (
                        "localized_cls",
                        "temporal_shuffle",
                        "spatial_permutation",
                        "wrong_object",
                    )
                },
                "condition_intervals": {
                    name: {
                        "accuracy": interval,
                        "macro_f1": interval,
                        **{
                            f"class_{class_id}_f1": interval
                            for class_id in TARGET_CLASS_IDS
                        },
                    }
                    for name in condition_names
                },
            },
            "paired_comparisons_vs_ordered": {
                name: {
                    "both_correct": 4,
                    "reference_only_correct": 0,
                    "candidate_only_correct": 0,
                    "both_wrong": 0,
                    "macro_f1_delta": 0.0,
                    "accuracy_delta": 0.0,
                }
                for name in (
                    "localized_cls",
                    "temporal_shuffle",
                    "spatial_permutation",
                    "wrong_object",
                )
            },
            "support": {
                "by_role": {
                    role: {
                        "available_target_updates_by_class": {
                            str(class_id): 1 for class_id in TARGET_CLASS_IDS
                        }
                    }
                    for role in ("fit", "calibration")
                }
            },
            "annotated_segments": {
                "by_role_and_class": {
                    role: {
                        str(class_id): {
                            "count": 1,
                            "total": 1.0,
                            "median": 1.0,
                            "mean": 1.0,
                            "p90": 1.0,
                        }
                        for class_id in TARGET_CLASS_IDS
                    }
                    for role in ("fit", "calibration")
                }
            },
            "scoped_metrics": {
                "subject": {"P13": {"ordered": metrics, "localized_cls": metrics}},
                "recording": {
                    "P13_R01": {"ordered": metrics, "localized_cls": metrics}
                },
            },
            "conclusion": {
                "best_condition_by_macro_f1": "ordered",
                "ordered_minus_localized_cls_macro_f1": 0.0,
            },
        }
        rendered = render_html(report)
        self.assertNotIn("phase", rendered.lower())
        self.assertIn("Take screwdriver", rendered)
        first_csv = report_csv(report)
        self.assertEqual(first_csv, report_csv(report))
        self.assertTrue(first_csv.startswith("section,condition,scope"))
        rows = list(csv.DictReader(io.StringIO(first_csv)))
        class_rows = [row for row in rows if row["section"] == "class"]
        self.assertEqual(len(class_rows), 20)
        self.assertEqual(
            {row["condition"] for row in class_rows},
            set(condition_names),
        )
        for row in class_rows:
            expected = report["metrics"][row["condition"]]["per_class"][
                row["class_id"]
            ]["f1"]
            self.assertEqual(float(row["value"]), expected)

    def test_build_report_enforces_frozen_evidence_boundary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.npz"
            labels = np.tile(np.asarray(TARGET_CLASS_IDS), 2)
            recordings = np.asarray(["P13_R01"] * 4 + ["P14_R01"] * 4)
            conditions = {
                name: labels.copy()
                for name in (
                    "ordered",
                    "localized_cls",
                    "temporal_shuffle",
                    "spatial_permutation",
                    "wrong_object",
                )
            }
            np.savez_compressed(
                predictions_path,
                target_class_ids=np.asarray(TARGET_CLASS_IDS),
                labels=labels,
                calibration_indices=np.arange(len(labels)),
                recordings=recordings,
                **conditions,
            )

            stream_root = root / "streams"
            stream_root.mkdir()
            sequences = []
            subjects = (
                "P01",
                "P03",
                "P04",
                "P08",
                "P09",
                "P10",
                "P11",
                "P12",
                "P13",
                "P14",
            )
            for subject in subjects:
                recording = f"{subject}_R01"
                np.savez_compressed(
                    stream_root / f"{recording}.npz",
                    bvh_frame_time_seconds=np.float64(0.01),
                    bvh_decimation_step=np.int64(4),
                )
                sequences.append(
                    {
                        "recording": recording,
                        "stream": f"streams/{recording}.npz",
                        "segments": [
                            {
                                "class_id": class_id,
                                "duration_frames": 10 + class_id,
                            }
                            for class_id in TARGET_CLASS_IDS
                        ],
                    }
                )
            sequence_index_path = root / "sequence_index.json"
            sequence_index_path.write_text(
                json.dumps({"splits": {"train": sequences, "val": []}}),
                encoding="utf-8",
            )

            prediction_sha256 = hashlib.sha256(
                predictions_path.read_bytes()
            ).hexdigest()
            manifest = {
                "gate": {"decision": "stop_before_target_fusion_screen"},
                "protocol": {
                    "calibration_subjects": ["P13", "P14"],
                    "selection_used_for_fit_checkpoint_or_threshold": False,
                    "protected_final_used_for_fit_checkpoint_or_threshold": False,
                },
                "prediction_artifact": {"sha256": prediction_sha256},
                "coverage": {"by_role": {}},
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = build_report(
                predictions_path,
                manifest_path,
                sequence_index_path,
                stream_root,
                resamples=100,
            )
            self.assertEqual(report["uncertainty"]["runs"], 8)
            self.assertNotIn(
                "exact_mcnemar_pvalue",
                report["paired_comparisons_vs_ordered"]["localized_cls"],
            )

            manifest["gate"]["decision"] = "continue"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recorded stop decision"):
                build_report(
                    predictions_path,
                    manifest_path,
                    sequence_index_path,
                    stream_root,
                    resamples=100,
                )

            manifest["gate"]["decision"] = "stop_before_target_fusion_screen"
            manifest["prediction_artifact"]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen probe manifest"):
                build_report(
                    predictions_path,
                    manifest_path,
                    sequence_index_path,
                    stream_root,
                    resamples=100,
                )


if __name__ == "__main__":
    unittest.main()
