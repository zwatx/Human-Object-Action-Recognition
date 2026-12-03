import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.train import (
    get_device,
    invocation_stop_epoch,
    load_training_arrays,
    load_training_state,
    save_training_state,
    training_resume_contract,
)


class TrainingResumeTests(unittest.TestCase):
    @patch("har.train.torch.backends.mps.is_available", return_value=True)
    @patch("har.train.torch.cuda.is_available", return_value=True)
    def test_device_prefers_cuda_over_mps(self, _cuda, _mps):
        self.assertEqual(get_device(), torch.device("cuda"))

    @patch("har.train.torch.backends.mps.is_available", return_value=True)
    @patch("har.train.torch.cuda.is_available", return_value=False)
    def test_device_uses_mps_when_cuda_is_unavailable(self, _cuda, _mps):
        self.assertEqual(get_device(), torch.device("mps"))

    def test_development_arrays_load_train_once_and_never_load_val(self):
        train_subjects = [
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        ]
        train = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(train_subjects)
        ]
        val = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sequence_index.json").write_text(
                json.dumps({"splits": {"train": train, "val": val}})
            )
            arrays = (
                torch.arange(len(train_subjects)).unsqueeze(1),
                torch.arange(len(train_subjects)),
            )
            with patch("har.train.load_split", return_value=arrays) as load:
                fit, selection, contract = load_training_arrays(
                    root, development_protocol=True
                )
            load.assert_called_once_with(root, "train", False)
            self.assertEqual(len(fit[0]), len(FIT_SUBJECTS))
            self.assertEqual(len(selection[0]), len(SELECTION_SUBJECTS))
            self.assertEqual(contract["checkpoint_role"], "selection")

            with patch("har.train.load_split", return_value=arrays):
                fit, calibration, contract = load_training_arrays(
                    root, clean_development_protocol=True
                )
            self.assertEqual(len(fit[0]), len(FIT_SUBJECTS))
            self.assertEqual(len(calibration[0]), len(CALIBRATION_SUBJECTS))
            self.assertEqual(contract["checkpoint_role"], "calibration")

    def test_invocation_stop_epoch_limits_chunk_without_exceeding_total(self):
        self.assertEqual(invocation_stop_epoch(5, 60, 1), 6)
        self.assertEqual(invocation_stop_epoch(59, 60, 3), 60)
        self.assertEqual(invocation_stop_epoch(5, 60), 60)
        with self.assertRaises(ValueError):
            invocation_stop_epoch(5, 60, 0)

    def test_training_state_round_trip_restores_rng_optimizer_and_scheduler(self):
        torch.manual_seed(4)
        np.random.seed(4)
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 4),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(4, 2),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
        sampler = torch.Generator().manual_seed(5)
        augment = torch.Generator().manual_seed(6)
        loss = model(torch.randn(2, 3)).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        torch.rand(2, generator=sampler)
        torch.rand(2, generator=augment)
        contract = {"data": "/data", "out": "/out", "seed": 4, "epochs": 3}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_training_state(
                path,
                model,
                optimizer,
                scheduler,
                [{"epoch": 0}],
                0.5,
                0,
                sampler,
                augment,
                torch.device("cpu"),
                contract,
            )
            expected_torch = torch.randn(3)
            expected_numpy = np.random.randn(3)
            expected_sampler = torch.rand(3, generator=sampler)
            expected_augment = torch.rand(3, generator=augment)

            restored_model = torch.nn.Sequential(
                torch.nn.Linear(3, 4),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(4, 2),
            )
            restored_optimizer = torch.optim.SGD(
                restored_model.parameters(), lr=0.1, momentum=0.9
            )
            restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                restored_optimizer, T_max=3
            )
            restored_sampler = torch.Generator()
            restored_augment = torch.Generator()
            start, history, best = load_training_state(
                path,
                restored_model,
                restored_optimizer,
                restored_scheduler,
                restored_sampler,
                restored_augment,
                torch.device("cpu"),
                contract,
            )

            self.assertEqual(start, 1)
            self.assertEqual(history, [{"epoch": 0}])
            self.assertEqual(best, 0.5)
            for actual, expected in zip(
                restored_model.state_dict().values(), model.state_dict().values()
            ):
                self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(
                restored_scheduler.state_dict(), scheduler.state_dict()
            )
            self.assertTrue(torch.equal(torch.randn(3), expected_torch))
            np.testing.assert_array_equal(np.random.randn(3), expected_numpy)
            self.assertTrue(
                torch.equal(torch.rand(3, generator=restored_sampler), expected_sampler)
            )
            self.assertTrue(
                torch.equal(torch.rand(3, generator=restored_augment), expected_augment)
            )

    def test_cuda_training_state_saves_and_restores_every_device_rng(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        cuda_states = [torch.tensor([1, 2], dtype=torch.uint8)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            with patch(
                "har.train.torch.cuda.get_rng_state_all", return_value=cuda_states
            ) as get_cuda_rng:
                save_training_state(
                    path, model, optimizer, scheduler, [], 0.0, 0, sampler,
                    augment, torch.device("cuda"), {"seed": 0},
                )
            get_cuda_rng.assert_called_once_with()

            with patch("har.train.torch.cuda.set_rng_state_all") as set_cuda_rng:
                load_training_state(
                    path, model, optimizer, scheduler, sampler, augment,
                    torch.device("cuda"), {"seed": 0},
                )
            restored = set_cuda_rng.call_args.args[0]
            self.assertEqual(len(restored), 1)
            self.assertTrue(torch.equal(restored[0], cuda_states[0]))

    def test_cuda_resume_rejects_state_without_cuda_rng(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_training_state(
                path, model, optimizer, scheduler, [], 0.0, 0, sampler,
                augment, torch.device("cpu"), {"seed": 0},
            )
            with self.assertRaisesRegex(ValueError, "missing CUDA RNG state"):
                load_training_state(
                    path, model, optimizer, scheduler, sampler, augment,
                    torch.device("cuda"), {"seed": 0},
                )

    def test_training_state_rejects_contract_drift(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_training_state(
                path,
                model,
                optimizer,
                scheduler,
                [],
                0.0,
                0,
                sampler,
                augment,
                torch.device("cpu"),
                {"seed": 0},
            )
            with self.assertRaises(ValueError):
                load_training_state(
                    path,
                    model,
                    optimizer,
                    scheduler,
                    sampler,
                    augment,
                    torch.device("cpu"),
                    {"seed": 1},
                )

    def test_resume_contract_rejects_learning_recipe_drift(self):
        args = SimpleNamespace(
            data="/data", parents_json="/data/parents.json", seed=0, epochs=60,
            batch_size=32, lr=0.05, weight_decay=1e-4, warmup_epochs=0,
            ema=0.0, augment=None, augment_format=None, balanced_sampler=False,
            logit_adjust=0.0, class_balanced_loss=0.0, progress_head=False,
            progress_weight=0.5, rgb_features=None, factorized_head=False,
            duration_feature=False, skeleton_streams=None, stream_format=None,
            adaptive_graph=False, spatial_operator="block_spd",
            development_protocol=True,
        )
        original = training_resume_contract(
            args, "/out", {"protocol_id": "inhard_subject_dev_v1"}
        )
        args.lr = 0.01
        drifted = training_resume_contract(
            args, "/out", {"protocol_id": "inhard_subject_dev_v1"}
        )
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_training_state(
                path, model, optimizer, scheduler, [], 0.0, 0, sampler, augment,
                torch.device("cpu"), original,
            )
            with self.assertRaisesRegex(ValueError, "resume state contract"):
                load_training_state(
                    path, model, optimizer, scheduler, sampler, augment,
                    torch.device("cpu"), drifted,
                )

    def test_legacy_training_state_defaults_to_stgcn_operator(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            legacy_contract = {"data": "/data", "seed": 0}
            save_training_state(
                path, model, optimizer, scheduler, [], 0.0, 0,
                sampler, augment, torch.device("cpu"), legacy_contract,
            )
            start, _, _ = load_training_state(
                path, model, optimizer, scheduler, sampler, augment,
                torch.device("cpu"), {**legacy_contract, "spatial_operator": "stgcn"},
            )
            self.assertEqual(start, 1)

            with self.assertRaises(ValueError):
                load_training_state(
                    path, model, optimizer, scheduler, sampler, augment,
                    torch.device("cpu"),
                    {**legacy_contract, "spatial_operator": "ctr_dynamic"},
                )

    def test_phase16_legacy_contract_requires_the_original_default_recipe(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=60
        )
        sampler = torch.Generator().manual_seed(1)
        augment = torch.Generator().manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            out = Path(tmp) / "out"
            legacy_contract = {
                "data": str(data.resolve()),
                "out": str(out.resolve()),
                "seed": 2,
                "epochs": 60,
            }
            args = SimpleNamespace(
                data=str(data), parents_json=str(data / "parents.json"),
                seed=2, epochs=60, batch_size=32, lr=0.05,
                weight_decay=1e-4, warmup_epochs=0, ema=0.0, augment=None,
                augment_format=None, balanced_sampler=False, logit_adjust=0.0,
                class_balanced_loss=0.0, progress_head=False,
                progress_weight=0.5, rgb_features=None, factorized_head=False,
                duration_feature=False, skeleton_streams=None,
                stream_format=None, adaptive_graph=False,
                spatial_operator="stgcn", development_protocol=False,
            )
            current_contract = training_resume_contract(args, out)
            path = Path(tmp) / "state.pt"
            save_training_state(
                path, model, optimizer, scheduler, [], 0.0, 0, sampler,
                augment, torch.device("cpu"), legacy_contract,
            )
            start, _, _ = load_training_state(
                path, model, optimizer, scheduler, sampler, augment,
                torch.device("cpu"), current_contract,
            )
            self.assertEqual(start, 1)

            for field, value in (
                ("lr", 0.01),
                ("development_protocol", True),
                ("spatial_operator", "ctr_dynamic"),
            ):
                drifted = dict(current_contract)
                drifted[field] = value
                with self.assertRaisesRegex(ValueError, "resume state contract"):
                    load_training_state(
                        path, model, optimizer, scheduler, sampler, augment,
                        torch.device("cpu"), drifted,
                    )


if __name__ == "__main__":
    unittest.main()
