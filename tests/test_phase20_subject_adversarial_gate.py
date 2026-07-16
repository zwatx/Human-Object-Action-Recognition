import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import check_phase20_subject_adversarial_gate as gate
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.stream_audit import sha256_file
from har.stream_reporting import endpoint_subset_metrics


class SubjectAdversarialGateTests(unittest.TestCase):
    def build_fixture(self, root: Path, harm_direction=False):
        data = root / "data"
        report_dir = root / "report"
        data.mkdir()
        report_dir.mkdir()
        train = []
        cursor = 0
        for subject in sorted(FIT_SUBJECTS):
            train.append(
                {
                    "recording": f"{subject}_R01",
                    "start": cursor,
                    "stop": cursor + 2,
                    "stream": f"streams/{subject}_R01.npz",
                }
            )
            cursor += 2
        for subject in sorted(CALIBRATION_SUBJECTS):
            train.append(
                {
                    "recording": f"{subject}_R01",
                    "start": cursor,
                    "stop": cursor + 1,
                    "stream": f"streams/{subject}_R01.npz",
                }
            )
            cursor += 1
        selection_starts = {}
        for subject, length in zip(sorted(SELECTION_SUBJECTS), (1678, 1679)):
            selection_starts[subject] = (cursor, cursor + length)
            train.append(
                {
                    "recording": f"{subject}_R01",
                    "start": cursor,
                    "stop": cursor + length,
                    "stream": f"streams/{subject}_R01.npz",
                }
            )
            cursor += length
        final = [
            {
                "recording": f"{subject}_R01",
                "start": index,
                "stop": index + 1,
                "stream": f"streams/{subject}_R01.npz",
            }
            for index, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        sequence_index = {"splits": {"train": train, "val": final}}
        (data / "sequence_index.json").write_text(json.dumps(sequence_index))
        (data / "classes.json").write_text(json.dumps([{"id": i} for i in range(14)]))
        protocol = protocol_contract(sequence_index)
        labels = np.arange(cursor, dtype=np.int64) % 14
        np.savez(data / "train.npz", y=labels)

        fit_mask = np.zeros(cursor, dtype=bool)
        fit_mask[:16] = True
        selection_mask = np.zeros(cursor, dtype=bool)
        selection_mask[18:] = True
        subject_ids = np.full(cursor, "", dtype="U3")
        for subject, (start, stop) in selection_starts.items():
            subject_ids[start:stop] = subject
        control = labels.copy()
        control[18:118] = (control[18:118] + 1) % 14
        adversarial = labels.copy()
        if harm_direction:
            adversarial[selection_mask & (labels == 4)] = 5
        control_probabilities = np.eye(14, dtype=np.float32)[control]
        adversarial_probabilities = np.eye(14, dtype=np.float32)[adversarial]

        runs = {}
        for name in ("control", "adversarial"):
            run = root / name
            run.mkdir()
            (run / "config.json").write_text(json.dumps({"data": str(data.resolve())}))
            (run / "history.json").write_text("[]")
            (run / "train_state.pt").write_bytes(name.encode())
            torch.save(
                {"weight": torch.tensor([1.0 if name == "control" else 2.0])},
                run / "endpoint.pt",
            )
            runs[name] = run

        historical_run = root / "historical_run"
        historical_eval = root / "historical_eval"
        historical_run.mkdir()
        historical_eval.mkdir()
        torch.save(
            torch.load(runs["control"] / "endpoint.pt", weights_only=True),
            historical_run / "best.pt",
        )
        historical_history = [
            {"epoch": epoch, "train_loss": 1.0, "train_acc": 0.5}
            for epoch in range(45)
        ]
        (historical_run / "history.json").write_text(json.dumps(historical_history))
        with (historical_eval / "endpoint_predictions.npz").open("wb") as handle:
            np.savez_compressed(
                handle,
                class_probabilities=control_probabilities,
                predicted_class_ids=control,
                target_class_ids=labels,
                selection_mask=selection_mask,
                protocol_id=np.asarray("inhard_subject_dev_v1"),
                train_npz_sha256=np.asarray(sha256_file(data / "train.npz")),
                sequence_index_sha256=np.asarray(
                    sha256_file(data / "sequence_index.json")
                ),
                source_checkpoint_sha256=np.asarray(
                    sha256_file(historical_run / "best.pt")
                ),
            )

        artifact = report_dir / "endpoint_predictions.npz"
        with artifact.open("wb") as handle:
            np.savez_compressed(
                handle,
                artifact_version=np.int64(1),
                target_class_ids=labels,
                control_class_probabilities=control_probabilities,
                adversarial_class_probabilities=adversarial_probabilities,
                control_predicted_class_ids=control,
                adversarial_predicted_class_ids=adversarial,
                fit_mask=fit_mask,
                selection_mask=selection_mask,
                mixed_window_mask=np.zeros(cursor, dtype=bool),
                action_to_action_mask=np.zeros(cursor, dtype=bool),
                selection_subject_ids=subject_ids,
                protocol_id=np.asarray("inhard_subject_dev_v1"),
                train_npz_sha256=np.asarray(sha256_file(data / "train.npz")),
                sequence_index_sha256=np.asarray(sha256_file(data / "sequence_index.json")),
                control_config_sha256=np.asarray(sha256_file(runs["control"] / "config.json")),
                adversarial_config_sha256=np.asarray(sha256_file(runs["adversarial"] / "config.json")),
                control_endpoint_sha256=np.asarray(sha256_file(runs["control"] / "endpoint.pt")),
                adversarial_endpoint_sha256=np.asarray(sha256_file(runs["adversarial"] / "endpoint.pt")),
            )

        variants = {}
        for name, prediction in (("control", control), ("adversarial", adversarial)):
            variants[name] = {
                "metrics": {
                    "selection": endpoint_subset_metrics(
                        labels, prediction, selection_mask, 14
                    )
                },
                "per_subject_selection_accuracy": {
                    subject: float(
                        np.mean(labels[subject_ids == subject] == prediction[subject_ids == subject])
                    )
                    for subject in ("P15", "P16")
                },
                "selection_class_recall": {
                    str(class_id): float(
                        np.mean(
                            prediction[selection_mask & (labels == class_id)]
                            == class_id
                        )
                    )
                    for class_id in range(14)
                },
                "selection_direction_confusions": gate.evaluation._direction_confusions(
                    labels, prediction, selection_mask
                ),
            }
        deltas = {
            "selection_accuracy": variants["adversarial"]["metrics"]["selection"]["accuracy"]
            - variants["control"]["metrics"]["selection"]["accuracy"],
            "selection_macro_f1": variants["adversarial"]["metrics"]["selection"]["macro_f1"]
            - variants["control"]["metrics"]["selection"]["macro_f1"],
            "per_subject_selection_accuracy": {
                subject: variants["adversarial"]["per_subject_selection_accuracy"][subject]
                - variants["control"]["per_subject_selection_accuracy"][subject]
                for subject in ("P15", "P16")
            },
            "directional_class_recall": {
                str(class_id): variants["adversarial"]["selection_class_recall"][str(class_id)]
                - variants["control"]["selection_class_recall"][str(class_id)]
                for class_id in (4, 5)
            },
        }
        report = {
            "artifact_version": 1,
            "experiment": "phase20_class_conditioned_subject_adversarial",
            "seed": 0,
            "protocol": protocol,
            "variants": variants,
            "deltas": deltas,
            "historical_control_compatibility": {
                "amendment": "fit_only_paired_control_historical_compatibility_v1",
                "checkpoint_path": str(historical_run.resolve() / "best.pt"),
                "checkpoint_sha256": sha256_file(historical_run / "best.pt"),
                "checkpoint_tensor_exact_diagnostic": True,
                "checkpoint_max_abs_difference_diagnostic": 0.0,
                "prediction_path": str(
                    historical_eval.resolve() / "endpoint_predictions.npz"
                ),
                "prediction_sha256": sha256_file(
                    historical_eval / "endpoint_predictions.npz"
                ),
                "historical_epoch0": {
                    "action_loss": 1.0,
                    "action_accuracy": 0.5,
                },
                "control_epoch0": {
                    "action_loss": 1.0,
                    "action_accuracy": 0.5,
                },
                "historical_selection": {
                    metric: variants["control"]["metrics"]["selection"][metric]
                    for metric in ("accuracy", "macro_f1")
                },
                "control_selection": {
                    metric: variants["control"]["metrics"]["selection"][metric]
                    for metric in ("accuracy", "macro_f1")
                },
                "selection_prediction_agreement": 1.0,
                "checks": {
                    "epoch0_accuracy_exact": True,
                    "epoch0_loss_within_1e_6": True,
                    "selection_accuracy_within_0_01": True,
                    "selection_macro_f1_within_0_01": True,
                    "selection_prediction_agreement_at_least_0_90": True,
                },
                "passes": True,
            },
            "runs": {
                name: {
                    "path": str(run.resolve()),
                    "config_sha256": sha256_file(run / "config.json"),
                    "history_sha256": sha256_file(run / "history.json"),
                    "train_state_sha256": sha256_file(run / "train_state.pt"),
                    "endpoint_sha256": sha256_file(run / "endpoint.pt"),
                }
                for name, run in runs.items()
            },
            "prediction_artifact": {
                "path": str(artifact.resolve()),
                "sha256": sha256_file(artifact),
            },
            "provenance": {
                "train_sha256": sha256_file(data / "train.npz"),
                "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
                "classes_sha256": sha256_file(data / "classes.json"),
                "source_stream_manifest_sha256": gate.evaluation._json_sha256(
                    ["fixture-stream"]
                ),
                "protected_final_arrays_opened": False,
                "selection_rows_used_by_optimizer": False,
            },
        }
        report_path = report_dir / "endpoint_report.json"
        report_path.write_text(json.dumps(report))
        history = [
            {
                "fit_order_sha256": "a" * 64,
                "action_loss": 1.0,
                "action_accuracy": 0.5,
            }
            for _ in range(45)
        ]
        configs = {
            "control": {
                "initial_action_state_sha256": "b" * 64,
                "initial_subject_state_sha256": "c" * 64,
            },
            "adversarial": {
                "initial_action_state_sha256": "b" * 64,
                "initial_subject_state_sha256": "c" * 64,
            },
        }
        return report_path, configs, history, historical_run, historical_eval

    def run_gate(self, root, harm_direction=False):
        report, configs, history, historical_run, historical_eval = self.build_fixture(
            root, harm_direction
        )

        def validate(_run, arm, _data, _protocol):
            return configs[arm], history

        with (
            mock.patch.object(gate.evaluation, "FIT_ROWS", 16),
            mock.patch.object(gate.evaluation, "validate_run", side_effect=validate),
            mock.patch.object(gate.evaluation, "HISTORICAL_RUN", historical_run),
            mock.patch.object(gate.evaluation, "HISTORICAL_EVAL", historical_eval),
            mock.patch.object(
                gate.evaluation.phase19,
                "_context_masks",
                return_value=(
                    np.zeros(3375, dtype=bool),
                    np.zeros(3375, dtype=bool),
                    ["fixture-stream"],
                ),
            ),
        ):
            return gate.check_gate(report)

    def test_gate_recomputes_and_passes_all_six_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_gate(Path(temporary))
        self.assertTrue(result["passes"])
        self.assertEqual(len(result["checks"]), 6)
        self.assertEqual(result["decision"], "continue_to_temporal_token_gate")

    def test_directional_recall_regression_stops_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_gate(Path(temporary), harm_direction=True)
        self.assertFalse(result["passes"])
        self.assertFalse(result["checks"]["picking_in_front_recall_nonnegative"])
        self.assertEqual(result["decision"], "stop_subject_invariance_branch")

    def test_historical_compatibility_is_a_promotion_precondition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path, configs, history, historical_run, historical_eval = (
                self.build_fixture(root)
            )
            report = json.loads(report_path.read_text())
            compatibility = report["historical_control_compatibility"]
            compatibility["checks"][
                "selection_prediction_agreement_at_least_0_90"
            ] = False
            compatibility["passes"] = False
            report_path.write_text(json.dumps(report))

            def validate(_run, arm, _data, _protocol):
                return configs[arm], history

            with (
                mock.patch.object(gate.evaluation, "FIT_ROWS", 16),
                mock.patch.object(
                    gate.evaluation,
                    "HISTORICAL_PREDICTION_AGREEMENT",
                    1.01,
                ),
                mock.patch.object(
                    gate.evaluation, "validate_run", side_effect=validate
                ),
                mock.patch.object(
                    gate.evaluation, "HISTORICAL_RUN", historical_run
                ),
                mock.patch.object(
                    gate.evaluation, "HISTORICAL_EVAL", historical_eval
                ),
                mock.patch.object(
                    gate.evaluation.phase19,
                    "_context_masks",
                    return_value=(
                        np.zeros(3375, dtype=bool),
                        np.zeros(3375, dtype=bool),
                        ["fixture-stream"],
                    ),
                ),
            ):
                result = gate.check_gate(report_path)

        self.assertFalse(result["historical_compatible"])
        self.assertTrue(result["promotion_passes"])
        self.assertFalse(result["passes"])
        self.assertEqual(result["decision"], "stop_subject_invariance_branch")

    def test_reported_delta_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            (
                report_path,
                configs,
                history,
                historical_run,
                historical_eval,
            ) = self.build_fixture(Path(temporary))
            report = json.loads(report_path.read_text())
            report["deltas"]["selection_accuracy"] += 0.1
            report_path.write_text(json.dumps(report))

            def validate(_run, arm, _data, _protocol):
                return configs[arm], history

            with (
                mock.patch.object(gate.evaluation, "FIT_ROWS", 16),
                mock.patch.object(
                    gate.evaluation, "validate_run", side_effect=validate
                ),
                mock.patch.object(
                    gate.evaluation, "HISTORICAL_RUN", historical_run
                ),
                mock.patch.object(
                    gate.evaluation, "HISTORICAL_EVAL", historical_eval
                ),
                mock.patch.object(
                    gate.evaluation.phase19,
                    "_context_masks",
                    return_value=(
                        np.zeros(3375, dtype=bool),
                        np.zeros(3375, dtype=bool),
                        ["fixture-stream"],
                    ),
                ),
                self.assertRaisesRegex(ValueError, "reported deltas"),
            ):
                gate.check_gate(report_path)


if __name__ == "__main__":
    unittest.main()
