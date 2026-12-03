import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phase38_target_probe import _write_predictions
from har.local_rgb_expert import LocalRGBDatasetData, LocalRGBRecording, PROJECTION_DIM
from har.target_probe import (
    TARGET_CLASS_IDS,
    run_target_probe,
    target_probe_rows,
    temporal_shuffle_within_recording,
    wrong_object_labels,
)


def synthetic_dataset():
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
        "P15",
        "P16",
    )
    roles = {subject: "fit" for subject in subjects[:8]}
    roles.update(
        {
            "P13": "calibration",
            "P14": "calibration",
            "P15": "selection",
            "P16": "selection",
        }
    )
    sequences, recordings, labels = [], [], []
    cursor = 0
    for subject_index, subject in enumerate(subjects):
        recording = f"{subject}_R01"
        local_labels = np.tile(np.asarray(TARGET_CLASS_IDS, dtype=np.int64), 3)
        start, stop = cursor, cursor + len(local_labels)
        sequences.append({"recording": recording, "start": start, "stop": stop})
        frame_cls = np.zeros((len(local_labels), 2, 768), dtype=np.float16)
        grid = np.zeros((len(local_labels), 2, 3, 3, PROJECTION_DIM), dtype=np.float32)
        for row, label in enumerate(local_labels):
            index = TARGET_CLASS_IDS.index(int(label))
            grid[row, :, :, :, index] = 4.0
            grid[row, :, :, :, 4 + subject_index % 2] += 0.1
            frame_cls[row, :, index] = 4.0
        recordings.append(
            LocalRGBRecording(
                recording=recording,
                role=roles[subject],
                start=start,
                stop=stop,
                arrays={
                    "frame_cls": frame_cls,
                    "projected_grid": grid,
                    "center": np.zeros((len(local_labels), 2), dtype=np.float32),
                    "availability": np.ones(len(local_labels), dtype=bool),
                },
                provenance={},
            )
        )
        labels.extend(local_labels)
        cursor = stop
    sequence_index = {"splits": {"train": sequences, "val": []}}
    # protocol_partitions requires the four exact final subjects in val.
    for final_index, subject in enumerate(("P02", "P05", "P06", "P07")):
        sequence_index["splits"]["val"].append(
            {"recording": f"{subject}_R01", "start": final_index, "stop": final_index + 1}
        )
    return LocalRGBDatasetData(
        sequence_index=sequence_index,
        sequences=tuple(sequences),
        labels=np.asarray(labels, dtype=np.int64),
        boundaries=np.zeros(len(labels), dtype=np.float32),
        availability=np.ones(len(labels), dtype=bool),
        recordings=tuple(recordings),
        provenance={},
    )


class TargetProbeTests(unittest.TestCase):
    def test_wrong_object_control_preserves_verb_family(self):
        swapped = wrong_object_labels(np.asarray(TARGET_CLASS_IDS, dtype=np.int64))
        np.testing.assert_array_equal(swapped, [8, 9, 2, 3])

    def test_temporal_shuffle_is_deterministic_and_never_crosses_recordings(self):
        dataset = synthetic_dataset()
        features = np.arange(len(dataset.labels) * 2, dtype=np.float32).reshape(-1, 2)
        first, first_source = temporal_shuffle_within_recording(features, dataset)
        second, second_source = temporal_shuffle_within_recording(features, dataset)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_source, second_source)
        for recording in dataset.recordings:
            rows = slice(recording.start, recording.stop)
            self.assertTrue(
                np.all(
                    (first_source[rows] >= recording.start)
                    & (first_source[rows] < recording.stop)
                )
            )

    def test_probe_is_fit_calibration_only_and_emits_gate_evidence(self):
        dataset = synthetic_dataset()
        rows = target_probe_rows(dataset)
        self.assertFalse(np.any(np.char.startswith(rows.recordings[rows.fit], "P15")))
        report, predictions = run_target_probe(dataset)
        self.assertEqual(
            set(predictions),
            {
                "ordered",
                "temporal_shuffle",
                "spatial_permutation",
                "wrong_object",
                "localized_cls",
            },
        )
        self.assertFalse(report["protocol"]["selection_used_for_fit_checkpoint_or_threshold"])
        self.assertFalse(
            report["protocol"][
                "protected_final_used_for_fit_checkpoint_or_threshold"
            ]
        )
        self.assertFalse(report["feature_contract"]["global_cls"]["supported"])
        self.assertTrue(
            report["gate"]["checks"][
                "temporal_shuffle_stays_within_recording_boundaries"
            ]
        )
        self.assertTrue(report["gate"]["checks"]["target_verb_family_semantics_preserved"])
        self.assertEqual(set(report["gate"]["by_subject"]), {"P13", "P14"})
        self.assertFalse(
            report["gate"]["checks"][
                "ordered_strictly_beats_strongest_supported_control"
            ]
        )
        self.assertEqual(report["gate"]["decision"], "stop_before_target_fusion_screen")
        for condition in report["conditions"].values():
            metrics = condition["metrics"]
            self.assertIn("object_accuracy_given_correct_verb", metrics)
            self.assertIn("same_family_confusion_rate", metrics)
            self.assertEqual(set(metrics["per_class"]), {"2", "3", "8", "9"})
            self.assertTrue(condition["model"]["converged"])
            self.assertIn("coefficient_sha256", condition["model"])
            for subject in ("P13", "P14"):
                self.assertIn(
                    "object_accuracy_given_correct_verb",
                    metrics["by_subject"][subject],
                )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.npz"
            _write_predictions(
                path,
                predictions,
                calibration_indices=rows.calibration,
                labels=dataset.labels[rows.calibration],
                recordings=rows.recordings[rows.calibration],
            )
            with np.load(path, allow_pickle=False) as artifact:
                np.testing.assert_array_equal(
                    artifact["calibration_indices"], rows.calibration
                )
                np.testing.assert_array_equal(
                    artifact["labels"], dataset.labels[rows.calibration]
                )
                self.assertEqual(
                    set(predictions),
                    set(artifact.files)
                    - {
                        "artifact_version",
                        "calibration_indices",
                        "labels",
                        "recordings",
                        "target_class_ids",
                    },
                )

    def test_probe_fails_closed_when_fit_lacks_a_target_class(self):
        dataset = synthetic_dataset()
        recordings = np.empty(len(dataset.labels), dtype="U16")
        for recording in dataset.recordings:
            recordings[recording.start : recording.stop] = recording.recording
        fit_subjects = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
        fit_class_nine = np.isin(
            np.asarray([recording[:3] for recording in recordings]), fit_subjects
        ) & (dataset.labels == 9)
        dataset.labels[fit_class_nine] = 3
        with self.assertRaisesRegex(ValueError, "fit rows lack classes.*9"):
            target_probe_rows(dataset)


if __name__ == "__main__":
    unittest.main()
