import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import check_phase20_mamp_probe_gate as gate
from har.mamp import mamp_model_contract
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
    protocol_contract,
    protocol_partitions,
)
from har.stream_audit import sha256_file
from har.stream_reporting import endpoint_subset_metrics


def sequence_index():
    fit_rows = {
        subject: 2270 if index < 4 else 2269
        for index, subject in enumerate(sorted(FIT_SUBJECTS))
    }

    def rows(subjects):
        result = []
        cursor = 0
        for subject in sorted(subjects):
            row_count = fit_rows.get(subject, 2)
            result.append(
                {
                    "recording": f"{subject}_R01",
                    "start": cursor,
                    "stop": cursor + row_count,
                    "stream": f"streams/{subject}_R01.npz",
                }
            )
            cursor += row_count
        return result

    return {
        "splits": {
            "train": rows(FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS),
            "val": rows(FINAL_SUBJECTS),
        }
    }


class ProbeEvidence:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.source = self.root / "data"
        self.run = self.root / "run"
        self.out = self.root / "probe"
        for path in (self.source, self.run, self.out):
            path.mkdir()
        self.index = sequence_index()
        (self.source / "sequence_index.json").write_text(json.dumps(self.index))
        rows = self.index["splits"]["train"][-1]["stop"]
        self.labels = np.arange(rows, dtype=np.int64) % 2
        np.savez(self.source / "train.npz", y=self.labels)

        torch.save({"weight": torch.tensor([0.0])}, self.run / "initial.pt")
        torch.save({"weight": torch.tensor([1.0])}, self.run / "last.pt")
        np.savez(
            self.run / "normalization.npz",
            mean=np.zeros(6, dtype=np.float32),
            std=np.ones(6, dtype=np.float32),
        )
        fit_indices = protocol_partitions(self.index)["fit"]["indices"]
        np.save(self.run / "fit_indices.npy", fit_indices)
        self.fit_source_rows_sha256 = gate._source_row_sha256(fit_indices)
        self.history = [
            {
                "epoch": epoch,
                "loss": 1.0 / (epoch + 1),
                "lr": gate._expected_learning_rate(epoch),
                "rows": gate.OPTIMIZER_ROWS,
                "optimizer_rows_sha256": self.fit_source_rows_sha256,
                "seconds": 1.0,
            }
            for epoch in range(gate.OFFICIAL_EPOCHS)
        ]
        (self.run / "history.json").write_text(json.dumps(self.history))
        model_contract = mamp_model_contract()
        self.state_contract = {
            "artifact_version": 1,
            "protocol_id": PROTOCOL_ID,
            "data": str(self.source),
            "out": str(self.run),
            "seed": 0,
            "epochs": gate.OFFICIAL_EPOCHS,
            "batch_size": gate.FROZEN_RECIPE["batch_size"],
            "accumulation_steps": gate.FROZEN_RECIPE["accumulation_steps"],
            "lr": gate.FROZEN_RECIPE["peak_lr"],
            "min_lr": gate.FROZEN_RECIPE["min_lr"],
            "warmup_epochs": gate.FROZEN_RECIPE["warmup_epochs"],
            "weight_decay": gate.FROZEN_RECIPE["weight_decay"],
            "betas": gate.FROZEN_RECIPE["betas"],
            "mask_ratio": gate.FROZEN_RECIPE["mask_ratio"],
            "mask_temperature": gate.FROZEN_RECIPE["mask_temperature"],
            "train_sha256": sha256_file(self.source / "train.npz"),
            "sequence_index_sha256": sha256_file(
                self.source / "sequence_index.json"
            ),
            "fit_indices_sha256": sha256_file(self.run / "fit_indices.npy"),
            "fit_source_rows_sha256": self.fit_source_rows_sha256,
            "normalization_sha256": sha256_file(
                self.run / "normalization.npz"
            ),
            "official_recipe": True,
            "device_type": "cpu",
            "model_contract": model_contract,
        }
        self.state = {
            "contract": copy.deepcopy(self.state_contract),
            "epoch": gate.OFFICIAL_EPOCHS - 1,
            "model": {"weight": torch.tensor([1.0])},
            "optimizer": {},
            "history": copy.deepcopy(self.history),
        }
        torch.save(self.state, self.run / "train_state.pt")
        self.config = {
            "artifact_version": 1,
            "experiment": "phase20_mamp_fit_only",
            "protocol_id": PROTOCOL_ID,
            "protocol": protocol_contract(self.index),
            "seed": 0,
            "epochs": gate.OFFICIAL_EPOCHS,
            "completed_epochs": gate.OFFICIAL_EPOCHS,
            "official_recipe": True,
            "promotion_eligible": True,
            "checkpoint_selection_used": False,
            "checkpoint_policy": "fixed_last_epoch",
            "fit_only": True,
            "optimizer_rows": gate.OPTIMIZER_ROWS,
            "protected_final_arrays_opened": False,
            "final_split_cached": False,
            "development_train_artifact_opened": True,
            "train_archive_physically_contains_reserved_rows": True,
            "train_npz_keys_accessed": ["X"],
            "labels_accessed": False,
            "calibration_or_selection_rows_used_by_optimizer": False,
            "parameter_count": 1,
            "device_type": "cpu",
            "model_contract": model_contract,
            "recipe": copy.deepcopy(gate.FROZEN_RECIPE),
            "provenance": {
                "source_data": str(self.source),
                "train_sha256": self.state_contract["train_sha256"],
                "sequence_index_sha256": self.state_contract[
                    "sequence_index_sha256"
                ],
                "fit_indices_sha256": self.state_contract["fit_indices_sha256"],
                "fit_source_rows_sha256": self.fit_source_rows_sha256,
                "normalization_sha256": self.state_contract[
                    "normalization_sha256"
                ],
            },
        }
        self.sync_run_artifacts()

        self.subject_ids = np.full(rows, "", dtype="U3")
        for row in protocol_partitions(self.index)["selection"]["sequences"]:
            self.subject_ids[row["start"] : row["stop"]] = row["recording"][:3]
        self.random_predictions = self.labels.copy()
        for subject in gate.SUBJECTS:
            selected = self.subject_ids == subject
            self.random_predictions[selected] = 0
        self.pretrained_predictions = self.labels.copy()
        self.prediction_path = self.out / "probe_predictions.npz"
        self.write_predictions()
        self.report = self.build_report()
        self.report_path = self.out / "probe_report.json"
        self.write_report()

    def sync_run_artifacts(self, report=None):
        for field, name in (
            ("initial_checkpoint_sha256", "initial.pt"),
            ("last_checkpoint_sha256", "last.pt"),
            ("history_sha256", "history.json"),
            ("train_state_sha256", "train_state.pt"),
        ):
            self.config[field] = sha256_file(self.run / name)
        (self.run / "config.json").write_text(json.dumps(self.config))
        if report is not None:
            report["pretraining"].update(
                {
                    "config_sha256": sha256_file(self.run / "config.json"),
                    "initial_checkpoint_sha256": self.config[
                        "initial_checkpoint_sha256"
                    ],
                    "last_checkpoint_sha256": self.config[
                        "last_checkpoint_sha256"
                    ],
                    "history_sha256": self.config["history_sha256"],
                    "train_state_sha256": self.config["train_state_sha256"],
                }
            )

    def write_history(self, history, report):
        (self.run / "history.json").write_text(json.dumps(history))
        self.sync_run_artifacts(report)

    def write_state(self, state, report):
        torch.save(state, self.run / "train_state.pt")
        self.sync_run_artifacts(report)

    def write_predictions(self, targets=None, subjects=None, extra=None):
        arrays = {
            "artifact_version": np.int64(1),
            "target_class_ids": self.labels if targets is None else targets,
            "random_predicted_class_ids": self.random_predictions,
            "pretrained_predicted_class_ids": self.pretrained_predictions,
            "selection_subject_ids": self.subject_ids if subjects is None else subjects,
        }
        if extra is not None:
            arrays["unexpected"] = extra
        np.savez(self.prediction_path, **arrays)

    def variant_metrics(self, predictions):
        partitions = protocol_partitions(self.index)
        class_count = int(self.labels.max()) + 1
        result = {}
        for role in ("fit", "selection"):
            mask = np.zeros(len(self.labels), dtype=bool)
            mask[partitions[role]["indices"]] = True
            row = endpoint_subset_metrics(
                self.labels, predictions, mask, class_count
            )
            result[role] = {
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
            }
        result["per_subject_selection_accuracy"] = {
            subject: float(
                np.mean(
                    self.labels[self.subject_ids == subject]
                    == predictions[self.subject_ids == subject]
                )
            )
            for subject in gate.SUBJECTS
        }
        return result

    def build_report(self):
        variants = {
            "random": self.variant_metrics(self.random_predictions),
            "pretrained": self.variant_metrics(self.pretrained_predictions),
        }
        deltas = {
            "selection_accuracy": variants["pretrained"]["selection"]["accuracy"]
            - variants["random"]["selection"]["accuracy"],
            "selection_macro_f1": variants["pretrained"]["selection"]["macro_f1"]
            - variants["random"]["selection"]["macro_f1"],
            "per_subject_selection_accuracy": {
                subject: variants["pretrained"]["per_subject_selection_accuracy"][subject]
                - variants["random"]["per_subject_selection_accuracy"][subject]
                for subject in gate.SUBJECTS
            },
        }
        return {
            "artifact_version": 1,
            "protocol": protocol_contract(self.index),
            "seed": 0,
            "variants": variants,
            "deltas": deltas,
            "pretraining": {
                "run": str(self.run),
                "official_recipe": True,
                "epochs": 120,
                "checkpoint_selection_used": False,
                "fit_only": True,
                "protected_final_arrays_opened": False,
                "final_split_cached": False,
                "config_sha256": sha256_file(self.run / "config.json"),
                "initial_checkpoint_sha256": sha256_file(self.run / "initial.pt"),
                "last_checkpoint_sha256": sha256_file(self.run / "last.pt"),
                "history_sha256": sha256_file(self.run / "history.json"),
                "train_state_sha256": sha256_file(self.run / "train_state.pt"),
                "model_contract": mamp_model_contract(),
            },
            "provenance": {
                "source_data": str(self.source),
                "train_sha256": sha256_file(self.source / "train.npz"),
                "sequence_index_sha256": sha256_file(
                    self.source / "sequence_index.json"
                ),
                "normalization_sha256": sha256_file(
                    self.run / "normalization.npz"
                ),
                "fit_indices_sha256": sha256_file(self.run / "fit_indices.npy"),
            },
            "prediction_artifact": {
                "path": str(self.prediction_path),
                "sha256": sha256_file(self.prediction_path),
            },
        }

    def write_report(self, report=None, path=None):
        path = self.report_path if path is None else Path(path)
        path.write_text(json.dumps(self.report if report is None else report))
        return path

    def refresh_prediction_hash(self, report=None):
        report = self.report if report is None else report
        report["prediction_artifact"]["sha256"] = sha256_file(self.prediction_path)


class Phase20MAMPProbeGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.evidence = ProbeEvidence(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_complete_evidence_passes_deterministically(self):
        first = gate.evaluate_report(self.evidence.report_path)
        second = gate.evaluate_report(self.evidence.report_path)

        self.assertEqual(first, second)
        self.assertTrue(first["passes"])
        self.assertEqual(first["decision"], "continue_to_paired_endpoint")
        self.assertTrue(all(first["checks"].values()))

    def test_each_registered_threshold_fails_closed(self):
        passing = {
            "selection_accuracy": 0.01,
            "selection_macro_f1": 0.02,
            "per_subject_selection_accuracy": {"P15": 0.0, "P16": 0.0},
        }
        self.assertTrue(gate.gate_checks(passing)["passes"])
        cases = (
            ("selection_accuracy", 0.009),
            ("selection_macro_f1", 0.019),
        )
        for name, value in cases:
            with self.subTest(name=name):
                deltas = copy.deepcopy(passing)
                deltas[name] = value
                result = gate.gate_checks(deltas)
                self.assertFalse(result["passes"])
                self.assertEqual(result["decision"], "stop_mamp_branch")
        for subject in gate.SUBJECTS:
            with self.subTest(subject=subject):
                deltas = copy.deepcopy(passing)
                deltas["per_subject_selection_accuracy"][subject] = -0.001
                result = gate.gate_checks(deltas)
                self.assertFalse(result["passes"])

    def test_every_provenance_hash_is_recomputed(self):
        fields = (
            "train_sha256",
            "sequence_index_sha256",
            "normalization_sha256",
            "fit_indices_sha256",
        )
        for field in fields:
            with self.subTest(field=field):
                report = copy.deepcopy(self.evidence.report)
                report["provenance"][field] = "0" * 64
                path = self.evidence.write_report(report)
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(path)
        report = copy.deepcopy(self.evidence.report)
        report["provenance"]["source_data"] = str(
            self.evidence.source / ".." / "data"
        )
        path = self.evidence.write_report(report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(path)

    def test_run_artifact_hashes_and_fit_rows_are_recomputed(self):
        for field in (
            "config_sha256",
            "initial_checkpoint_sha256",
            "last_checkpoint_sha256",
            "history_sha256",
            "train_state_sha256",
        ):
            with self.subTest(field=field):
                report = copy.deepcopy(self.evidence.report)
                report["pretraining"][field] = "f" * 64
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))

        np.save(self.evidence.run / "fit_indices.npy", np.array([0], dtype=np.int64))
        report = copy.deepcopy(self.evidence.report)
        report["provenance"]["fit_indices_sha256"] = sha256_file(
            self.evidence.run / "fit_indices.npy"
        )
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_protected_final_and_fit_only_flags_fail_closed(self):
        cases = {
            "checkpoint_selection_used": True,
            "fit_only": False,
            "protected_final_arrays_opened": True,
            "final_split_cached": True,
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                report = copy.deepcopy(self.evidence.report)
                report["pretraining"][field] = value
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))

        report = copy.deepcopy(self.evidence.report)
        report["protocol"]["final_used_for_training_or_checkpointing"] = True
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_nonofficial_recipe_and_epoch_drift_fail_closed(self):
        for field, value in (
            ("official_recipe", False),
            ("epochs", 119),
            ("epochs", 120.0),
        ):
            with self.subTest(field=field):
                report = copy.deepcopy(self.evidence.report)
                report["pretraining"][field] = value
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))

    def test_missing_history_fails_closed(self):
        (self.evidence.run / "history.json").unlink()
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.report_path)

    def test_history_integrity_drift_fails_closed(self):
        cases = {}
        truncated = copy.deepcopy(self.evidence.history[:-1])
        cases["truncated"] = truncated
        reordered = copy.deepcopy(self.evidence.history)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        cases["reordered"] = reordered
        nonfinite = copy.deepcopy(self.evidence.history)
        nonfinite[10]["loss"] = float("nan")
        cases["nonfinite"] = nonfinite
        wrong_rows = copy.deepcopy(self.evidence.history)
        wrong_rows[10]["optimizer_rows_sha256"] = "0" * 64
        cases["wrong_optimizer_rows_hash"] = wrong_rows

        for name, history in cases.items():
            with self.subTest(name=name):
                report = copy.deepcopy(self.evidence.report)
                self.evidence.write_history(history, report)
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))

    def test_train_state_epoch_and_history_drift_fail_closed(self):
        cases = {}
        wrong_epoch = copy.deepcopy(self.evidence.state)
        wrong_epoch["epoch"] = gate.OFFICIAL_EPOCHS - 2
        cases["epoch"] = wrong_epoch
        wrong_history = copy.deepcopy(self.evidence.state)
        wrong_history["history"] = wrong_history["history"][:-1]
        cases["history"] = wrong_history

        for name, state in cases.items():
            with self.subTest(name=name):
                report = copy.deepcopy(self.evidence.report)
                self.evidence.write_state(state, report)
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))

    def test_train_state_contract_drift_fails_closed(self):
        state = copy.deepcopy(self.evidence.state)
        state["contract"]["seed"] = False
        report = copy.deepcopy(self.evidence.report)
        self.evidence.write_state(state, report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_live_config_recipe_and_model_contract_drift_fail_closed(self):
        cases = {
            "recipe": ("recipe", "peak_lr", 2e-3),
            "model_contract": ("model_contract", "artifact_version", 2),
        }
        for name, (section, field, value) in cases.items():
            with self.subTest(name=name):
                original = copy.deepcopy(self.evidence.config[section])
                self.evidence.config[section][field] = value
                report = copy.deepcopy(self.evidence.report)
                self.evidence.sync_run_artifacts(report)
                with self.assertRaises(gate.GateError):
                    gate.evaluate_report(self.evidence.write_report(report))
                self.evidence.config[section] = original

        self.evidence.config["seed"] = False
        report = copy.deepcopy(self.evidence.report)
        self.evidence.sync_run_artifacts(report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_report_model_contract_drift_fails_closed(self):
        report = copy.deepcopy(self.evidence.report)
        report["pretraining"]["model_contract"]["artifact_version"] = False
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_reported_metrics_and_deltas_are_recomputed(self):
        report = copy.deepcopy(self.evidence.report)
        report["variants"]["pretrained"]["selection"]["accuracy"] -= 0.01
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

        report = copy.deepcopy(self.evidence.report)
        report["deltas"]["selection_macro_f1"] -= 0.01
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

        report = copy.deepcopy(self.evidence.report)
        del report["variants"]["random"]["per_subject_selection_accuracy"]["P16"]
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_prediction_target_misalignment_fails_even_with_current_hash(self):
        self.evidence.write_predictions(targets=np.roll(self.evidence.labels, 1))
        report = copy.deepcopy(self.evidence.report)
        self.evidence.refresh_prediction_hash(report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_selection_subject_contract_drift_fails(self):
        subjects = self.evidence.subject_ids.copy()
        subjects[subjects == "P16"] = "P15"
        self.evidence.write_predictions(subjects=subjects)
        report = copy.deepcopy(self.evidence.report)
        self.evidence.refresh_prediction_hash(report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_prediction_path_must_be_absolute_resolved_and_beneath_report(self):
        outside = self.evidence.root / "outside_predictions.npz"
        outside.write_bytes(self.evidence.prediction_path.read_bytes())
        report = copy.deepcopy(self.evidence.report)
        report["prediction_artifact"] = {
            "path": str(outside),
            "sha256": sha256_file(outside),
        }
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

        report = copy.deepcopy(self.evidence.report)
        report["prediction_artifact"]["path"] = str(
            self.evidence.out / "nested" / ".." / self.evidence.prediction_path.name
        )
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_run_artifact_symlink_cannot_escape(self):
        outside = self.evidence.root / "outside.pt"
        outside.write_bytes(b"outside")
        last = self.evidence.run / "last.pt"
        last.unlink()
        last.symlink_to(outside)
        report = copy.deepcopy(self.evidence.report)
        report["pretraining"]["last_checkpoint_sha256"] = sha256_file(outside)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_prediction_contract_rejects_extra_or_object_arrays(self):
        self.evidence.write_predictions(extra=np.array([1]))
        report = copy.deepcopy(self.evidence.report)
        self.evidence.refresh_prediction_hash(report)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

        self.evidence.write_predictions(
            subjects=self.evidence.subject_ids.astype(object)
        )
        report = copy.deepcopy(self.evidence.report)
        self.evidence.refresh_prediction_hash(report)
        with self.assertRaises(ValueError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_indexed_streams_cannot_alias_final_or_traverse(self):
        index_path = self.evidence.source / "sequence_index.json"
        self.evidence.index["splits"]["train"][0]["stream"] = (
            self.evidence.index["splits"]["val"][0]["stream"]
        )
        index_path.write_text(json.dumps(self.evidence.index))
        report = copy.deepcopy(self.evidence.report)
        report["provenance"]["sequence_index_sha256"] = sha256_file(index_path)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

        self.evidence.index["splits"]["train"][0]["stream"] = "../escape.npz"
        index_path.write_text(json.dumps(self.evidence.index))
        report["provenance"]["sequence_index_sha256"] = sha256_file(index_path)
        with self.assertRaises(gate.GateError):
            gate.evaluate_report(self.evidence.write_report(report))

    def test_cli_exits_nonzero_before_writing_on_evidence_failure(self):
        report = copy.deepcopy(self.evidence.report)
        report["provenance"]["train_sha256"] = "0" * 64
        self.evidence.write_report(report)
        output = self.evidence.out / "gate.json"
        with mock.patch(
            "sys.argv",
            [
                "check_phase20_mamp_probe_gate.py",
                str(self.evidence.report_path),
                "--out",
                str(output),
            ],
        ):
            with self.assertRaises(SystemExit) as raised:
                gate.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
