import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import phase19_eval_encoder as phase19
from har.causal_seg import endpoint_targets
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.stream_reporting import endpoint_subset_metrics


class _IndexedPredictionModel(torch.nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("predictions", torch.as_tensor(predictions))

    def forward(self, windows):
        indices = windows[:, 0, 0, 0].long()
        predictions = self.predictions[indices]
        logits = torch.full(
            (len(indices), phase19.NUM_CLASSES),
            -4.0,
            dtype=windows.dtype,
            device=windows.device,
        )
        logits.scatter_(1, predictions[:, None], 4.0)
        return logits + self.marker * 0.0


class Phase19EndpointEvaluatorTests(unittest.TestCase):
    def _fixture(self, root):
        data, run, out = root / "data", root / "run", root / "out"
        streams = data / "streams"
        streams.mkdir(parents=True)
        run.mkdir()
        train_subjects = (
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        )
        sequences, labels, cursor = [], [], 0
        for subject in train_subjects:
            if subject == "P15":
                gt = np.asarray([0, 0, 1, 1], dtype=np.int64)
                ends = np.asarray([0, 2, 3], dtype=np.int64)
            elif subject == "P16":
                gt = np.asarray([-1, 2, 2], dtype=np.int64)
                ends = np.asarray([0, 1, 2], dtype=np.int64)
            else:
                gt = np.asarray([int(subject[1:]) % 3], dtype=np.int64)
                ends = np.asarray([0], dtype=np.int64)
            recording = f"{subject}_R01"
            local_labels, _ = endpoint_targets(gt, ends, phase19.BACKGROUND_ID)
            path = streams / f"{recording}.npz"
            np.savez(
                path,
                gt=gt,
                ends=ends,
                recording=np.asarray(recording),
                split=np.asarray("train"),
            )
            sequences.append(
                {
                    "recording": recording,
                    "start": cursor,
                    "stop": cursor + len(ends),
                    "stream": f"streams/{path.name}",
                }
            )
            labels.extend(local_labels.tolist())
            cursor += len(ends)
        final_sequences = [
            {
                "recording": f"{subject}_R01",
                "start": index,
                "stop": index + 1,
                "stream": f"streams/{subject}_R01_FINAL.npz",
            }
            for index, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        sequence_index = {"splits": {"train": sequences, "val": final_sequences}}
        (data / "sequence_index.json").write_text(json.dumps(sequence_index))
        labels = np.asarray(labels, dtype=np.int64)
        windows = np.zeros((len(labels), 3, 4, 2), dtype=np.float32)
        windows[:, 0, 0, 0] = np.arange(len(labels))
        np.savez(data / "train.npz", X=windows, y=labels)
        # This sentinel is the protected final array and must never be opened.
        (data / "val.npz").write_bytes(b"must not be read")
        config = {
            "data": str(data.resolve()),
            "development_protocol": True,
            "protocol": protocol_contract(sequence_index),
            "spatial_operator": "ctr_dynamic",
            "parameter_count": 1,
            "seed": 0,
            "epochs": 2,
            "rgb_features": None,
            "skeleton_streams": None,
            "factorized_head": False,
            "progress_head": False,
            "adaptive_graph": False,
        }
        history = [
            {
                "epoch": 0,
                "train_loss": 1.2,
                "train_acc": 0.6,
                "val_loss": 1.0,
                "val_acc": 0.7,
            },
            {
                "epoch": 1,
                "train_loss": 0.8,
                "train_acc": 0.9,
                "val_loss": 1.1,
                "val_acc": 0.65,
            },
        ]
        (run / "config.json").write_text(json.dumps(config))
        (run / "history.json").write_text(json.dumps(history))
        (run / "best.pt").write_bytes(b"best")
        (run / "last.pt").write_bytes(b"last")
        classes = [
            {"id": index, "label": "background" if index == 13 else f"action_{index}"}
            for index in range(14)
        ]
        predictions = labels.copy()
        p15 = next(row for row in sequences if row["recording"].startswith("P15"))
        predictions[p15["start"] + 1] = 3
        return data, run, out, sequence_index, labels, predictions, classes

    def test_complete_train_alignment_and_no_final_array_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, run, out, index, labels, predictions, classes = self._fixture(Path(tmp))
            model = _IndexedPredictionModel(predictions)
            opened = []
            original_load = np.load

            def guarded_load(path, *args, **kwargs):
                path = Path(path)
                opened.append(path)
                if path.name == "val.npz" or "FINAL" in path.name:
                    raise AssertionError(f"protected final artifact opened: {path}")
                return original_load(path, *args, **kwargs)

            loaded_config = json.loads((run / "config.json").read_text())
            with (
                mock.patch.object(phase19.np, "load", side_effect=guarded_load),
                mock.patch.object(
                    phase19,
                    "load_model",
                    return_value=(model, classes, loaded_config),
                ),
            ):
                report = phase19.evaluate_encoder(data, run, out, batch_size=3, device="cpu")

            self.assertFalse(any(path.name == "val.npz" for path in opened))
            with np.load(out / "endpoint_predictions.npz", allow_pickle=False) as values:
                artifact_probabilities = np.asarray(values["class_probabilities"])
                artifact_targets = np.asarray(values["target_class_ids"])
                fit_mask = np.asarray(values["fit_mask"])
                selection_mask = np.asarray(values["selection_mask"])
                mixed_mask = np.asarray(values["mixed_window_mask"])
                action_mask = np.asarray(values["action_to_action_mask"])
                starts = np.asarray(values["selection_sequence_starts"])
                stops = np.asarray(values["selection_sequence_stops"])
                local_starts = np.asarray(values["selection_local_starts"])
                local_stops = np.asarray(values["selection_local_stops"])
                checkpoint_hash = str(
                    np.asarray(values["source_checkpoint_sha256"]).item()
                )
            self.assertEqual(artifact_probabilities.shape, (len(labels), 14))
            np.testing.assert_array_equal(artifact_targets, labels)
            np.testing.assert_array_equal(artifact_probabilities.argmax(1), predictions)
            self.assertEqual(int(fit_mask.sum()), len(FIT_SUBJECTS))
            self.assertEqual(int(selection_mask.sum()), 6)
            self.assertEqual(int((selection_mask & mixed_mask).sum()), 4)
            self.assertEqual(int((selection_mask & action_mask).sum()), 1)
            selected_sequences = [
                row
                for row in index["splits"]["train"]
                if row["recording"][:3] in SELECTION_SUBJECTS
            ]
            np.testing.assert_array_equal(starts, [row["start"] for row in selected_sequences])
            np.testing.assert_array_equal(stops, [row["stop"] for row in selected_sequences])
            np.testing.assert_array_equal(local_starts, [0, 3])
            np.testing.assert_array_equal(local_stops, [3, 6])
            expected = endpoint_subset_metrics(
                labels, predictions, selection_mask, phase19.NUM_CLASSES
            )
            self.assertEqual(report["metrics"]["selection"]["updates"], expected["updates"])
            self.assertAlmostEqual(
                report["metrics"]["selection"]["accuracy"], expected["accuracy"]
            )
            self.assertAlmostEqual(
                report["metrics"]["selection"]["macro_f1"], expected["macro_f1"]
            )
            self.assertEqual(report["overfit"]["checkpoint_epoch"], 0)
            self.assertAlmostEqual(
                report["overfit"]["selection_accuracy_drop_from_peak"], 0.05
            )
            self.assertEqual(
                checkpoint_hash, report["provenance"]["checkpoint"]["sha256"]
            )
            self.assertEqual(
                report["prediction_artifact"]["sha256"],
                phase19.sha256_file(out / "endpoint_predictions.npz"),
            )
            self.assertEqual(len(report["per_recording"]), 2)
            self.assertAlmostEqual(
                report["generalization_gap"],
                report["metrics"]["fit"]["accuracy"]
                - report["metrics"]["selection"]["accuracy"],
            )
            self.assertFalse((out / ".endpoint_predictions.npz.tmp").exists())

    def test_incomplete_or_final_tainted_run_fails_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, run, out, index, _, _, _ = self._fixture(Path(tmp))
            config_path = run / "config.json"
            history_path = run / "history.json"
            original_config = json.loads(config_path.read_text())
            original_history = json.loads(history_path.read_text())
            cases = (
                ("incomplete", original_config, original_history[:1]),
                (
                    "final_used",
                    {
                        **original_config,
                        "protocol": {
                            **original_config["protocol"],
                            "final_used_for_training_or_checkpointing": True,
                        },
                    },
                    original_history,
                ),
                (
                    "bad_operator",
                    {**original_config, "spatial_operator": "unregistered"},
                    original_history,
                ),
            )
            for name, config, history in cases:
                with self.subTest(name=name):
                    config_path.write_text(json.dumps(config))
                    history_path.write_text(json.dumps(history))
                    with mock.patch.object(phase19, "load_model") as load_model:
                        with self.assertRaises(ValueError):
                            phase19.evaluate_encoder(data, run, out, device="cpu")
                        load_model.assert_not_called()
            config_path.write_text(json.dumps(original_config))
            history_path.write_text(json.dumps(original_history))

    def test_train_index_cannot_alias_a_protected_final_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, run, out, index, _, _, _ = self._fixture(Path(tmp))
            index["splits"]["val"][0]["stream"] = index["splits"]["train"][0]["stream"]
            (data / "sequence_index.json").write_text(json.dumps(index))
            with (
                mock.patch.object(phase19.np, "load") as array_load,
                mock.patch.object(phase19, "load_model") as load_model,
            ):
                with self.assertRaisesRegex(ValueError, "protected final streams"):
                    phase19.evaluate_encoder(data, run, out, device="cpu")
                array_load.assert_not_called()
                load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
