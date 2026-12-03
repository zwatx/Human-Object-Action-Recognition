import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import phase16_eval_tcn
import phase16_train_tcn
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
)


class B40TemporalTests(unittest.TestCase):
    def test_development_resume_binding_does_not_hash_final_array(self):
        args = SimpleNamespace(seed=0, epochs=2, min_epochs=1, early_stopping_patience=1,
                               consistency_weight=0.0, target_weight=1.0)
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            (data / "val.npz").touch()
            with patch.object(phase16_train_tcn, "sha256_file", return_value="digest") as hash_file:
                contract = phase16_train_tcn.training_resume_contract(
                    args, data, data / "out", (2, 3, 8, 9), 15,
                    {"protocol_id": "inhard_subject_dev_v2"}, torch.device("cpu"),
                )
            self.assertNotIn("val.npz", contract["input_artifacts"])
            self.assertNotIn(data / "val.npz", [call.args[0] for call in hash_file.call_args_list])

    def test_target_weight_only_changes_registered_action_positions(self):
        labels = torch.tensor([[2, 3, 4, 8, 9, 13]])
        weights = phase16_train_tcn.target_position_weights(
            labels, (2, 3, 8, 9), 1.5
        )
        torch.testing.assert_close(
            weights, torch.tensor([[1.5, 1.5, 1.0, 1.5, 1.5, 1.0]])
        )
        self.assertEqual(
            phase16_train_tcn.parse_target_class_ids("2,3,8,9", 14),
            (2, 3, 8, 9),
        )
        self.assertEqual(
            phase16_train_tcn.parse_target_class_ids(["2", "3", "8", "9"], 14),
            (2, 3, 8, 9),
        )
        with self.assertRaisesRegex(ValueError, "action classes"):
            phase16_train_tcn.parse_target_class_ids("2,13", 14)

    def test_explicit_device_never_silently_falls_back(self):
        self.assertEqual(
            phase16_train_tcn.resolve_device("cpu"), torch.device("cpu")
        )
        self.assertEqual(
            phase16_eval_tcn.resolve_device("cpu"), torch.device("cpu")
        )
        with patch(
            "phase16_train_tcn.torch.cuda.is_available", return_value=False
        ):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                phase16_train_tcn.resolve_device("cuda")

    def test_early_stopping_waits_for_minimum_and_patience(self):
        state = {"epochs_without_improvement": 10}
        self.assertFalse(
            phase16_train_tcn.should_stop_early(13, 15, 10, state)
        )
        self.assertTrue(
            phase16_train_tcn.should_stop_early(14, 15, 10, state)
        )
        self.assertFalse(
            phase16_train_tcn.should_stop_early(
                20, 15, 10, {"epochs_without_improvement": 9}
            )
        )

    def test_temporal_state_restores_optimizer_sampler_rng_and_early_stop(self):
        torch.manual_seed(7)
        np.random.seed(8)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        sampler = torch.Generator().manual_seed(9)
        loss = model(torch.randn(4, 3)).sum()
        loss.backward()
        optimizer.step()
        torch.rand(2, generator=sampler)
        early = {
            "best_loss": 0.4,
            "best_epoch": 2,
            "epochs_without_improvement": 3,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train_state.pt"
            contract = {
                "artifact_version": 1,
                "seed": 7,
                "out": str(root),
            }
            torch.save(model.state_dict(), root / "best.pt")
            phase16_train_tcn.save_training_state(
                path,
                model,
                optimizer,
                [{"epoch": 3}],
                3,
                sampler,
                torch.device("cpu"),
                contract,
                early,
            )
            expected_torch = torch.randn(3)
            expected_numpy = np.random.randn(3)
            expected_sampler = torch.rand(3, generator=sampler)

            restored_model = torch.nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(
                restored_model.parameters(), lr=0.01
            )
            restored_sampler = torch.Generator()
            start, history, restored_early = phase16_train_tcn.load_training_state(
                path,
                restored_model,
                restored_optimizer,
                restored_sampler,
                torch.device("cpu"),
                contract,
            )

            self.assertEqual(start, 4)
            self.assertEqual(history, [{"epoch": 3}])
            self.assertEqual(restored_early, early)
            actual_optimizer = restored_optimizer.state_dict()
            expected_optimizer = optimizer.state_dict()
            self.assertEqual(
                actual_optimizer["param_groups"], expected_optimizer["param_groups"]
            )
            for parameter_id, expected_state in expected_optimizer["state"].items():
                actual_state = actual_optimizer["state"][parameter_id]
                for key, expected_value in expected_state.items():
                    actual_value = actual_state[key]
                    if torch.is_tensor(expected_value):
                        self.assertTrue(torch.equal(actual_value, expected_value))
                    else:
                        self.assertEqual(actual_value, expected_value)
            for actual, expected in zip(
                restored_model.state_dict().values(), model.state_dict().values()
            ):
                self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(torch.randn(3), expected_torch))
            np.testing.assert_array_equal(np.random.randn(3), expected_numpy)
            self.assertTrue(
                torch.equal(
                    torch.rand(3, generator=restored_sampler), expected_sampler
                )
            )
            (root / "best.pt").write_bytes(b"tampered")
            tampered_model = torch.nn.Linear(3, 2)
            with self.assertRaisesRegex(ValueError, "best checkpoint"):
                phase16_train_tcn.load_training_state(
                    path,
                    tampered_model,
                    torch.optim.AdamW(tampered_model.parameters(), lr=0.01),
                    torch.Generator(),
                    torch.device("cpu"),
                    contract,
                )

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        features = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 10
        labels = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
        dataset = TensorDataset(features, labels)

        def create_training():
            model = torch.nn.Sequential(
                torch.nn.Linear(3, 5),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.25),
                torch.nn.Linear(5, 2),
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            sampler_generator = torch.Generator().manual_seed(42)
            return model, optimizer, sampler_generator

        def run_epoch(model, optimizer, sampler_generator, epoch, history, early, root):
            sampler = WeightedRandomSampler(
                torch.ones(len(dataset)),
                num_samples=len(dataset),
                replacement=True,
                generator=sampler_generator,
            )
            loader = DataLoader(
                dataset,
                batch_size=2,
                sampler=sampler,
                generator=sampler_generator,
            )
            model.train()
            total = 0.0
            for batch_features, batch_labels in loader:
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(
                    model(batch_features), batch_labels
                )
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch_labels)
            model.eval()
            with torch.no_grad():
                val_loss = torch.nn.functional.cross_entropy(
                    model(features), labels
                ).item()
            history.append(
                {"epoch": epoch, "train_loss": total / len(dataset), "val_loss": val_loss}
            )
            if val_loss < early["best_loss"]:
                early = {
                    "best_loss": val_loss,
                    "best_epoch": epoch,
                    "epochs_without_improvement": 0,
                }
                torch.save(model.state_dict(), root / "best.pt")
            else:
                early["epochs_without_improvement"] += 1
            return early

        def optimizer_state_equal(left, right):
            self.assertEqual(left["param_groups"], right["param_groups"])
            for parameter_id, expected_state in right["state"].items():
                actual_state = left["state"][parameter_id]
                for key, expected in expected_state.items():
                    actual = actual_state[key]
                    if torch.is_tensor(expected):
                        self.assertTrue(torch.equal(actual, expected))
                    else:
                        self.assertEqual(actual, expected)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uninterrupted_root = root / "uninterrupted"
            resumed_root = root / "resumed"
            uninterrupted_root.mkdir()
            resumed_root.mkdir()
            initial_early = {
                "best_loss": float("inf"),
                "best_epoch": None,
                "epochs_without_improvement": 0,
            }

            torch.manual_seed(41)
            np.random.seed(43)
            full_model, full_optimizer, full_sampler = create_training()
            full_history = []
            full_early = dict(initial_early)
            for epoch in range(2):
                full_early = run_epoch(
                    full_model,
                    full_optimizer,
                    full_sampler,
                    epoch,
                    full_history,
                    full_early,
                    uninterrupted_root,
                )

            torch.manual_seed(41)
            np.random.seed(43)
            first_model, first_optimizer, first_sampler = create_training()
            resumed_history = []
            resumed_early = run_epoch(
                first_model,
                first_optimizer,
                first_sampler,
                0,
                resumed_history,
                dict(initial_early),
                resumed_root,
            )
            contract = {"artifact_version": 1, "out": str(resumed_root)}
            state_path = resumed_root / "train_state.pt"
            phase16_train_tcn.save_training_state(
                state_path,
                first_model,
                first_optimizer,
                resumed_history,
                0,
                first_sampler,
                torch.device("cpu"),
                contract,
                resumed_early,
            )

            resumed_model, resumed_optimizer, resumed_sampler = create_training()
            start, resumed_history, resumed_early = phase16_train_tcn.load_training_state(
                state_path,
                resumed_model,
                resumed_optimizer,
                resumed_sampler,
                torch.device("cpu"),
                contract,
            )
            self.assertEqual(start, 1)
            resumed_early = run_epoch(
                resumed_model,
                resumed_optimizer,
                resumed_sampler,
                start,
                resumed_history,
                resumed_early,
                resumed_root,
            )

            self.assertEqual(resumed_history, full_history)
            self.assertEqual(resumed_early, full_early)
            for actual, expected in zip(
                resumed_model.state_dict().values(), full_model.state_dict().values()
            ):
                self.assertTrue(torch.equal(actual, expected))
            optimizer_state_equal(
                resumed_optimizer.state_dict(), full_optimizer.state_dict()
            )
            full_best = torch.load(
                uninterrupted_root / "best.pt", map_location="cpu", weights_only=True
            )
            resumed_best = torch.load(
                resumed_root / "best.pt", map_location="cpu", weights_only=True
            )
            for key in full_best:
                self.assertTrue(torch.equal(resumed_best[key], full_best[key]))
            self.assertTrue(
                torch.equal(
                    torch.rand(4, generator=resumed_sampler),
                    torch.rand(4, generator=full_sampler),
                )
            )

    def test_calibration_protocol_requires_clean_p13_p14_contract(self):
        train_subjects = (
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        )
        index = {
            "splits": {
                "train": [
                    {
                        "recording": f"{subject}_R01",
                        "start": offset,
                        "stop": offset + 1,
                    }
                    for offset, subject in enumerate(train_subjects)
                ],
                "val": [
                    {
                        "recording": f"{subject}_R01",
                        "start": offset,
                        "stop": offset + 1,
                    }
                    for offset, subject in enumerate(sorted(FINAL_SUBJECTS))
                ],
            }
        }
        contract = clean_protocol_contract(index)
        self.assertEqual(
            phase16_eval_tcn.evaluation_subjects("calibration"),
            CALIBRATION_SUBJECTS,
        )
        self.assertTrue(
            phase16_eval_tcn.evaluation_subjects("calibration").isdisjoint(
                SELECTION_SUBJECTS | FINAL_SUBJECTS
            )
        )
        self.assertEqual(
            phase16_eval_tcn.evaluation_subjects("winner_only"),
            SELECTION_SUBJECTS,
        )
        self.assertEqual(
            phase16_eval_tcn.validate_calibration_protocol(
                {"protocol": contract}, {"protocol": contract}, index
            ),
            contract,
        )
        with self.assertRaisesRegex(ValueError, "clean calibration run"):
            phase16_eval_tcn.validate_calibration_protocol(
                {"protocol": {}}, {"protocol": contract}, index
            )

    def test_campaign_summary_has_runner_metric_schema_and_subject_rows(self):
        target = phase16_eval_tcn.target_class_metrics(
            np.array([2, 2, 3, 8, 9]),
            np.array([2, 3, 3, 8, 4]),
            (2, 3, 8, 9),
        )
        metrics = {
            "frame_accuracy": 0.5,
            "frame_macro_f1": 0.4,
            "f1_50": 0.3,
            "edit_score": 60.0,
            "bg_fp_rate": 0.2,
            "recall_by_duration_bucket": {
                "lt_1s": {"detected": 1, "segments": 2},
                "1_to_2s": {"detected": 2, "segments": 2},
            },
        }
        summary = phase16_eval_tcn.campaign_metric_summary(
            metrics,
            target,
            {"P13": {"target_macro_f1": 0.4}, "P14": {"target_macro_f1": 0.5}},
        )
        self.assertEqual(summary["short_action_recall"], 0.75)
        self.assertEqual(set(summary["per_class_f1"]), {"2", "3", "8", "9"})
        self.assertEqual(set(summary["by_subject"]), {"P13", "P14"})

    def test_winner_freeze_must_authorize_the_exact_temporal_recipe(self):
        config = {
            "update_stride": 10,
            "target_weight": 1.5,
            "consistency_weight": 0.1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "winner_freeze.json"
            path.write_text(
                json.dumps(
                    {
                        "artifact_version": 1,
                        "kind": "har_b40_campaign_freeze",
                        "decision": "evaluate_winner_once",
                        "protected_final_authorized": True,
                        "allowed_evaluations_per_seed": 1,
                        "recipe_key": "stride10_target1.5_consistency0.1",
                        "recipe": {
                            "stride": 10,
                            "target_weight": 1.5,
                            "consistency_weight": 0.1,
                        },
                    }
                )
            )
            phase16_eval_tcn.validate_winner_freeze(path, config)
            changed = dict(config, target_weight=2.0)
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                phase16_eval_tcn.validate_winner_freeze(path, changed)


if __name__ == "__main__":
    unittest.main()
