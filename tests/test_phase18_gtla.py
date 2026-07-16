import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import check_phase18_gtla_gate
import phase18_train_gtla_tcn
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.causal_seg import CausalTCN
from har.stream_audit import sha256_file


def clean_index():
    train, cursor = [], 0
    for subject in (
        *sorted(FIT_SUBJECTS),
        *sorted(CALIBRATION_SUBJECTS),
        *sorted(SELECTION_SUBJECTS),
    ):
        train.append(
            {
                "recording": f"{subject}_R01",
                "start": cursor,
                "stop": cursor + 1,
                "stream": f"streams/{subject}_R01.npz",
            }
        )
        cursor += 1
    val = [
        {
            "recording": f"{subject}_R01",
            "start": index,
            "stop": index + 1,
            "stream": f"streams/{subject}_R01.npz",
        }
        for index, subject in enumerate(sorted(FINAL_SUBJECTS))
    ]
    return {"splits": {"train": train, "val": val}}


def classes():
    labels = [
        "Consult sheets",
        "Turn sheets",
        "Take screwdriver",
        "Put down screwdriver",
        "Picking in front",
        "Picking left",
        "Take measuring rod",
        "Put down measuring rod",
        "Take component",
        "Put down component",
        "Assemble system",
        "Take subsystem",
        "Put down subsystem",
        "background",
    ]
    return [{"id": index, "label": label} for index, label in enumerate(labels)]


def metric_row(**updates):
    row = {
        "frame_macro_f1": 0.40,
        "f1_50": 0.30,
        "edit_score": 50.0,
        "frame_accuracy": 0.60,
        "bg_fp_rate": 0.10,
        "rare_action_segment_recall_iou_50": 0.30,
        "rare_action_segment_support": 10,
        "sub_2s_recall": 0.30,
        "sub_2s_support": 10,
        "spurious_flips_per_100_stable_pairs": 2.0,
    }
    row.update(updates)
    return {"metrics": row}


class Phase18GTLATests(unittest.TestCase):
    def test_gate_history_binds_the_selected_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / "selection_report.json"
            rows = []
            for epoch, loss in enumerate((1.0, 1.2)):
                metrics = {
                    "optimization_loss": loss,
                    "raw_loss": loss,
                    "raw_class_loss": loss / 2,
                    "boundary_loss": loss / 2,
                    "class_accuracy": 0.5,
                }
                rows.append(
                    {"epoch": epoch, "fit": metrics, "selection": metrics}
                )
            (root / "history.json").write_text(json.dumps(rows))
            config = {
                "training_contract": {"epochs": 2},
                "checkpoint_metric": "selection_raw_ce_plus_boundary_bce",
                "best_epoch": 0,
                "best_selection_raw_loss": 1.0,
            }
            report = {"best_epoch": 0}
            check_phase18_gtla_gate.validate_history(report_path, config, report)
            report["best_epoch"] = 1
            with self.assertRaisesRegex(
                check_phase18_gtla_gate.GateError,
                "selected checkpoint history drifted",
            ):
                check_phase18_gtla_gate.validate_history(
                    report_path, config, report
                )
            report["best_epoch"] = 0
            config["best_epoch"] = 1
            with self.assertRaisesRegex(
                check_phase18_gtla_gate.GateError,
                "selected checkpoint history drifted",
            ):
                check_phase18_gtla_gate.validate_history(
                    report_path, config, report
                )

    def test_gate_reproduces_predictions_from_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "best.pt"
            model = CausalTCN(
                num_classes=14,
                input_dim=256,
                hidden_dim=8,
                dropout=0.0,
                dilations=(1, 2, 3),
                kernel_size=3,
            )
            torch.save(model.state_dict(), checkpoint)
            embeddings = np.zeros((3, 256), dtype=np.float32)
            sequences = [{"start": 0, "stop": 3}]
            probabilities, boundaries = phase18_train_gtla_tcn.infer_selection(
                model, embeddings, sequences, torch.device("cpu")
            )
            config = {
                "training_contract": {
                    "input_dim": 256,
                    "hidden_dim": 8,
                    "dropout": 0.0,
                    "dilations": [1, 2, 3],
                    "kernel_size": 3,
                }
            }
            check_phase18_gtla_gate.reproduce_predictions(
                root / "selection_report.json",
                checkpoint,
                config,
                classes(),
                embeddings,
                sequences,
                probabilities[0],
                boundaries[0],
            )
            changed = probabilities[0].copy()
            changed[:, 0] = 1.0
            with self.assertRaisesRegex(
                check_phase18_gtla_gate.GateError,
                "do not reproduce from best.pt",
            ):
                check_phase18_gtla_gate.reproduce_predictions(
                    root / "selection_report.json",
                    checkpoint,
                    config,
                    classes(),
                    embeddings,
                    sequences,
                    changed,
                    boundaries[0],
                )
            checkpoint.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(
                check_phase18_gtla_gate.GateError,
                "selected checkpoint is invalid",
            ):
                check_phase18_gtla_gate.reproduce_predictions(
                    root / "selection_report.json",
                    checkpoint,
                    config,
                    classes(),
                    embeddings,
                    sequences,
                    probabilities[0],
                    boundaries[0],
                )

    def test_registered_rare_actions_are_name_frozen(self):
        result = phase18_train_gtla_tcn.registered_rare_action_ids(classes())
        self.assertEqual(result, [11, 7, 6, 12, 0])
        changed = classes()
        changed[11]["label"] = "renamed"
        with self.assertRaisesRegex(ValueError, "missing"):
            phase18_train_gtla_tcn.registered_rare_action_ids(changed)

    def test_fit_statistics_use_only_explicit_streams_and_reset_heads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(
                root / "fit.npz",
                gt=np.array([-1, -1, 0, 0, 1]),
                ends=np.array([1, 4]),
            )
            sequence = {
                "recording": "P01_R01",
                "start": 0,
                "stop": 2,
                "stream": "fit.npz",
            }
            previous, counts, eligible, statistics, digest = (
                phase18_train_gtla_tcn.derive_fit_statistics(
                    root, [sequence], np.array([3, 1]), 4, 3
                )
            )
            np.testing.assert_array_equal(previous, [3, 3])
            np.testing.assert_array_equal(counts, [1, 1, 0, 1])
            self.assertTrue(eligible[3, 1])  # sparse endpoint transition
            self.assertEqual(statistics["fit_recordings"], ["P01_R01"])
            self.assertEqual(len(digest), 64)
            self.assertEqual(
                statistics["source_streams"][0]["path"],
                str((root / "fit.npz").resolve()),
            )

    def test_fit_statistics_reject_cached_label_drift_and_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(root / "fit.npz", gt=np.array([0]), ends=np.array([0]))
            sequence = {"recording": "P01_R01", "start": 0, "stop": 1, "stream": "fit.npz"}
            with self.assertRaisesRegex(ValueError, "drifted"):
                phase18_train_gtla_tcn.derive_fit_statistics(
                    root, [sequence], np.array([1]), 3, 2
                )
            sequence["stream"] = "../outside.npz"
            with self.assertRaisesRegex(ValueError, "escapes"):
                phase18_train_gtla_tcn.derive_fit_statistics(
                    root, [sequence], np.array([0]), 3, 2
                )

    def test_chunk_dataset_aligns_previous_states_after_head_padding(self):
        dataset = phase18_train_gtla_tcn.LongTailChunkDataset(
            np.zeros((3, 256), dtype=np.float32),
            np.array([0, 1, 1]),
            np.zeros(3, dtype=np.float32),
            np.array([3, 0, 1]),
            [{"recording": "P01_R01", "start": 0, "stop": 3}],
        )
        _features, _labels, _boundaries, previous, mask = dataset[0]
        self.assertEqual(previous[12:15].tolist(), [3, 0, 1])
        self.assertEqual(mask.nonzero().flatten().tolist(), [12, 13, 14])

    def test_registered_controls_share_priors_and_use_tau_point_five(self):
        counts = np.array([6, 3, 1])
        eligibility = np.eye(3, dtype=bool)
        eligibility[0, 1] = True
        ce, ce_tau = phase18_train_gtla_tcn.variant_contract("ce", counts, eligibility)
        frequency, frequency_tau = phase18_train_gtla_tcn.variant_contract(
            "frequency_only", counts, eligibility
        )
        previous, previous_tau = phase18_train_gtla_tcn.variant_contract(
            "previous_state", counts, eligibility
        )
        self.assertEqual(ce_tau, 0.0)
        self.assertEqual(frequency_tau, 0.5)
        self.assertEqual(previous_tau, 0.5)
        np.testing.assert_array_equal(frequency[0], frequency[2])
        self.assertEqual(previous[2, 1], 0.6)  # unsupported -> maximum prior
        np.testing.assert_array_equal(ce, previous)

    def test_tau_zero_epoch_reports_unadjusted_loss(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([1.0, -1.0]))

            def forward(self, features):
                shape = (*features.shape[:2], 2)
                return self.logits.expand(shape), torch.zeros(features.shape[:2])

        batch = (
            torch.zeros(1, 2, 1),
            torch.tensor([[0, 1]]),
            torch.zeros(1, 2),
            torch.tensor([[1, 0]]),
            torch.ones(1, 2, dtype=torch.bool),
        )
        row = phase18_train_gtla_tcn.run_epoch(
            Model(), [batch], torch.device("cpu"), 1.0, np.ones((2, 2)), 0.0
        )
        self.assertEqual(row["optimization_loss"], row["raw_loss"])

    def test_selection_inference_uses_raw_model_logits(self):
        class Model:
            def eval(self):
                return self

            def forward_stream(self, features, state):
                logits = torch.zeros((*features.shape[:2], 3))
                logits[..., 2] = 4.0
                return logits, torch.zeros(features.shape[:2]), features[:, -1:]

        probabilities, boundaries = phase18_train_gtla_tcn.infer_selection(
            Model(),
            np.zeros((2, 256), dtype=np.float32),
            [{"start": 0, "stop": 2}],
            torch.device("cpu"),
        )
        expected = torch.softmax(torch.tensor([0.0, 0.0, 4.0]), dim=0).numpy()
        np.testing.assert_allclose(probabilities[0], np.tile(expected, (2, 1)))
        np.testing.assert_array_equal(boundaries[0], [0.5, 0.5])

    def test_clean_artifact_rejects_cached_final_array_before_source_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            index = clean_index()
            (data / "sequence_index.json").write_text(json.dumps(index))
            (data / "embedding_config.json").write_text(
                json.dumps(
                    {
                        "encoder_frozen": True,
                        "embedding_dim": 256,
                        "protocol": protocol_contract(index),
                        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
                    }
                )
            )
            (data / "val.npz").touch()
            with self.assertRaisesRegex(ValueError, "must not cache"):
                phase18_train_gtla_tcn.validate_artifact(data, 0)

    def test_gate_attributes_gain_to_frequency_control(self):
        reports = {
            "ce": metric_row(),
            "frequency_only": metric_row(),
            "previous_state": metric_row(
                frame_macro_f1=0.406,
                rare_action_segment_recall_iou_50=0.325,
                sub_2s_recall=0.295,
                f1_50=0.296,
                edit_score=49.1,
                frame_accuracy=0.596,
                bg_fp_rate=0.104,
                spurious_flips_per_100_stable_pairs=2.4,
            ),
        }
        result = check_phase18_gtla_gate.evaluate_gate(reports)
        self.assertTrue(result["passes"])
        self.assertEqual(result["attribution_baseline"], "frequency_only")
        reports["previous_state"]["metrics"]["frame_macro_f1"] = 0.404
        self.assertFalse(check_phase18_gtla_gate.evaluate_gate(reports)["passes"])

    def test_gate_fails_when_registered_slices_have_no_support(self):
        reports = {
            variant: metric_row(rare_action_segment_support=0)
            for variant in phase18_train_gtla_tcn.VARIANTS
        }
        with self.assertRaisesRegex(check_phase18_gtla_gate.GateError, "lacks"):
            check_phase18_gtla_gate.evaluate_gate(reports)


if __name__ == "__main__":
    unittest.main()
