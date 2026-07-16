import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import phase20_eval_subject_adversarial as evaluation
import phase20_train_subject_adversarial as training
from har.graph import Graph
from har.model import STGCN
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.stream_audit import sha256_file
from har.subject_adversarial import ClassConditionedSubjectHead, grl_schedule


class SubjectAdversarialRunValidationTests(unittest.TestCase):
    def write_run(self, root: Path, arm: str):
        train_subjects = [
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        ]
        train_sequences = []
        cursor = 0
        for index, subject in enumerate(train_subjects):
            length = 2270 if subject in sorted(FIT_SUBJECTS)[:4] else (
                2269 if subject in FIT_SUBJECTS else 1
            )
            train_sequences.append(
                {
                    "recording": f"{subject}_R01",
                    "start": cursor,
                    "stop": cursor + length,
                    "stream": f"streams/{subject}_R01.npz",
                }
            )
            cursor += length
        sequence_index = {
            "splits": {
                "train": train_sequences,
                "val": [
                    {
                        "recording": f"{subject}_R01",
                        "start": index,
                        "stop": index + 1,
                        "stream": f"streams/{subject}_R01.npz",
                    }
                    for index, subject in enumerate(sorted(FINAL_SUBJECTS))
                ],
            }
        }
        (root / "sequence_index.json").write_text(json.dumps(sequence_index))
        (root / "classes.json").write_text("[]")
        parents = {
            "parents": [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 10, 11, 10, 13, 14, 15, 10, 17, 18, 19],
            "center": 0,
        }
        (root / "parents.json").write_text(json.dumps(parents))
        np_values = torch.arange(cursor).numpy()
        np.savez(root / "train.npz", y=np_values)
        fit_indices, subject_targets, subject_map = (
            training.subject_targets_from_protocol(sequence_index)
        )
        run = root / arm
        run.mkdir()
        protocol = {"protocol_id": "test"}
        batches = math.ceil(evaluation.FIT_ROWS / evaluation.BATCH_SIZE)
        total_steps = evaluation.OPTIMIZER_EPOCHS * batches
        history = []
        for epoch in range(evaluation.OPTIMIZER_EPOCHS):
            first, last = epoch * batches, (epoch + 1) * batches - 1
            coefficient = lambda step: (
                0.0
                if arm == "control"
                else grl_schedule(step / (total_steps - 1), gamma=10.0, maximum=1.0)
            )
            history.append(
                {
                    "epoch": epoch,
                    "action_loss": 1.0,
                    "action_accuracy": 0.5,
                    "subject_loss": 2.0,
                    "subject_accuracy": 0.125,
                    "grl_first": coefficient(first),
                    "grl_last": coefficient(last),
                    "lr": evaluation._expected_lr(epoch),
                    "rows": evaluation.FIT_ROWS,
                    "fit_order_sha256": f"{epoch:064x}",
                    "seconds": 1.0,
                }
            )
        (run / "history.json").write_text(json.dumps(history))
        graph = Graph(parents["parents"], center=parents["center"])
        action_model = STGCN(14, graph.A, spatial_operator="stgcn")
        subject_head = ClassConditionedSubjectHead()
        endpoint = training._cpu_state_dict(action_model)
        subject_state = training._cpu_state_dict(subject_head)
        torch.save(endpoint, run / "endpoint.pt")
        torch.save(
            {"action_model": endpoint, "subject_head": subject_state},
            run / "last.pt",
        )
        initial = {"action_model": endpoint, "subject_head": subject_state}
        torch.save(initial, run / "initial.pt")
        np.save(run / "fit_indices.npy", fit_indices)
        np.save(run / "fit_subject_targets.npy", subject_targets)
        config = {
            "artifact_version": 1,
            "experiment": evaluation.EXPERIMENT,
            "arm": arm,
            "seed": 0,
            "protocol_id": evaluation.PROTOCOL_ID,
            "optimizer_epochs": 45,
            "scheduler_horizon_epochs": 60,
            "batch_size": 32,
            "learning_rate": 0.05,
            "weight_decay": 1e-4,
            "momentum": 0.9,
            "nesterov": True,
            "spatial_operator": "stgcn",
            "checkpoint_policy": "fixed_epoch_44",
            "optimizer_rows": evaluation.FIT_ROWS,
            "selection_rows_used_by_optimizer": False,
            "calibration_rows_used_by_optimizer": False,
            "selection_metrics_used_for_checkpointing": False,
            "protected_final_arrays_opened": False,
            "official_recipe": True,
            "promotion_eligible": True,
            "completed_epochs": 45,
            "data": str(root.resolve()),
            "protocol": protocol,
            "subject_map": subject_map,
            "fit_indices_sha256": training._array_sha256(fit_indices),
            "fit_subject_targets_sha256": training._array_sha256(subject_targets),
            "initial_action_state_sha256": training._state_dict_sha256(
                initial["action_model"]
            ),
            "initial_subject_state_sha256": training._state_dict_sha256(
                initial["subject_head"]
            ),
            "final_action_state_sha256": training._state_dict_sha256(endpoint),
            "final_subject_state_sha256": training._state_dict_sha256(
                subject_state
            ),
            "source_sha256": {
                "train": sha256_file(root / "train.npz"),
                "sequence_index": sha256_file(root / "sequence_index.json"),
                "classes": sha256_file(root / "classes.json"),
                "parents": sha256_file(root / "parents.json"),
            },
            "static_artifact_hashes": {
                "initial_checkpoint": sha256_file(run / "initial.pt"),
                "fit_indices": sha256_file(run / "fit_indices.npy"),
                "fit_subject_targets": sha256_file(
                    run / "fit_subject_targets.npy"
                ),
            },
            "subject_head": {
                "conditioning": "true_endpoint_class",
                "feature_dim": 256,
                "num_classes": 14,
                "num_subjects": 8,
                "background_included": True,
                "loss": "unweighted_cross_entropy",
            },
            "grl": {
                "control": "zero",
                "treatment": "2/(1+exp(-gamma*progress))-1",
                "gamma": 10.0,
                "maximum": 0.0 if arm == "control" else 1.0,
                "progress": "global_optimizer_step/(45*num_batches-1)",
            },
        }
        contract = training._contract(
            root.resolve(),
            run.resolve(),
            arm,
            torch.device("cpu"),
            protocol,
            subject_map,
            fit_indices,
            subject_targets,
            config["initial_action_state_sha256"],
            config["initial_subject_state_sha256"],
            sum(parameter.numel() for parameter in action_model.parameters()),
            sum(parameter.numel() for parameter in subject_head.parameters()),
            config["static_artifact_hashes"],
        )
        config.update(contract)
        torch.save(
            {
                "contract": contract,
                "epoch": 44,
                "global_steps": 45 * batches,
                "action_model": endpoint,
                "subject_head": subject_state,
                "optimizer": {},
                "scheduler": {},
                "history": history,
                "order_generator_state": torch.Generator().get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": np.random.get_state(),
            },
            run / "train_state.pt",
        )
        config.update(
            {
                "history_sha256": sha256_file(run / "history.json"),
                "train_state_sha256": sha256_file(run / "train_state.pt"),
                "initial_checkpoint_sha256": sha256_file(run / "initial.pt"),
                "last_checkpoint_sha256": sha256_file(run / "last.pt"),
                "endpoint_checkpoint_sha256": sha256_file(run / "endpoint.pt"),
            }
        )
        (run / "config.json").write_text(json.dumps(config))
        return run, protocol

    def test_complete_fixed_endpoint_run_validates(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, protocol = self.write_run(Path(temporary), "adversarial")
            config, history = evaluation.validate_run(
                run, "adversarial", Path(temporary).resolve(), protocol
            )
            self.assertTrue(config["promotion_eligible"])
            self.assertEqual(len(history), 45)

    def test_learning_rate_or_schedule_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, protocol = self.write_run(Path(temporary), "control")
            history = json.loads((run / "history.json").read_text())
            history[10]["lr"] += 0.001
            (run / "history.json").write_text(json.dumps(history))
            config = json.loads((run / "config.json").read_text())
            config["history_sha256"] = sha256_file(run / "history.json")
            (run / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "learning rate drifted"):
                evaluation.validate_run(
                    run, "control", Path(temporary).resolve(), protocol
                )


if __name__ == "__main__":
    unittest.main()
