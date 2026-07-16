import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from har.mamp import mamp_model_contract

from phase20_pretrain_mamp import (
    ACCUMULATION_STEPS,
    BATCH_SIZE,
    MASK_TEMPERATURE,
    MIN_LR,
    OFFICIAL_EPOCHS,
    PEAK_LR,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
    epoch_learning_rate,
    invocation_stop_epoch,
    load_state,
    load_train_windows,
    official_recipe,
    save_state,
    source_row_sha256,
    validate_optimizer_rows,
)


def args(**updates):
    values = dict(
        epochs=OFFICIAL_EPOCHS,
        batch_size=BATCH_SIZE,
        accumulation_steps=ACCUMULATION_STEPS,
        lr=PEAK_LR,
        min_lr=MIN_LR,
        warmup_epochs=WARMUP_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        mask_ratio=0.9,
        mask_temperature=MASK_TEMPERATURE,
        seed=0,
    )
    values.update(updates)
    return argparse.Namespace(**values)


class Phase20MAMPTests(unittest.TestCase):
    def test_only_exact_frozen_recipe_is_official(self):
        self.assertTrue(official_recipe(args()))
        for update in (
            {"epochs": 119}, {"batch_size": 8}, {"accumulation_steps": 2},
            {"lr": 9e-4}, {"min_lr": 4e-4}, {"warmup_epochs": 5},
            {"weight_decay": 0.04}, {"mask_ratio": 0.8},
            {"mask_temperature": 1.0},
        ):
            self.assertFalse(official_recipe(args(**update)))

    def test_epoch_schedule_has_registered_endpoints(self):
        values = [
            epoch_learning_rate(i, OFFICIAL_EPOCHS, WARMUP_EPOCHS, PEAK_LR, MIN_LR)
            for i in range(OFFICIAL_EPOCHS)
        ]
        self.assertAlmostEqual(values[0], PEAK_LR / WARMUP_EPOCHS)
        self.assertAlmostEqual(values[WARMUP_EPOCHS - 1], PEAK_LR)
        self.assertAlmostEqual(values[WARMUP_EPOCHS], PEAK_LR)
        self.assertAlmostEqual(values[-1], MIN_LR)
        self.assertTrue(all(value > 0 for value in values))

    def test_invocation_limit_is_exact(self):
        self.assertEqual(invocation_stop_epoch(0, 120, 1), 1)
        self.assertEqual(invocation_stop_epoch(119, 120, 4), 120)
        self.assertEqual(invocation_stop_epoch(2, 120, None), 120)
        with self.assertRaises(ValueError):
            invocation_stop_epoch(0, 120, 0)

    def test_optimizer_row_audit_requires_every_fit_row_once(self):
        expected = np.asarray([1, 3, 4, 8], dtype=np.int64)
        consumed = np.asarray([4, 1, 8, 3], dtype=np.int64)
        self.assertEqual(validate_optimizer_rows(consumed, expected), source_row_sha256(expected))
        for invalid in (
            np.asarray([1, 3, 4, 9]),
            np.asarray([1, 3, 4]),
            np.asarray([1, 3, 3, 8]),
        ):
            with self.assertRaisesRegex(ValueError, "optimizer rows"):
                validate_optimizer_rows(invalid, expected)

    def test_resume_restores_dedicated_generators_and_rejects_drift(self):
        torch.manual_seed(3)
        np.random.seed(3)
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        order = torch.Generator().manual_seed(4)
        mask = torch.Generator().manual_seed(5)
        torch.rand(2, generator=order)
        torch.rand(2, generator=mask)
        contract = {"seed": 0, "epochs": 120}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_state(
                path, model, optimizer, 0, [{"epoch": 0}], order, mask,
                torch.device("cpu"), contract,
            )
            expected_order = torch.rand(3, generator=order)
            expected_mask = torch.rand(3, generator=mask)
            restored_model = torch.nn.Linear(2, 2)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
            restored_order, restored_mask = torch.Generator(), torch.Generator()
            start, history = load_state(
                path, restored_model, restored_optimizer, restored_order,
                restored_mask, torch.device("cpu"), contract,
            )
            self.assertEqual((start, history), (1, [{"epoch": 0}]))
            self.assertTrue(torch.equal(torch.rand(3, generator=restored_order), expected_order))
            self.assertTrue(torch.equal(torch.rand(3, generator=restored_mask), expected_mask))
            with self.assertRaisesRegex(ValueError, "contract drifted"):
                load_state(
                    path, restored_model, restored_optimizer, restored_order,
                    restored_mask, torch.device("cpu"), {"seed": 1, "epochs": 120},
                )

    def test_resume_rejects_device_or_model_contract_drift(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        order = torch.Generator().manual_seed(4)
        mask = torch.Generator().manual_seed(5)
        contract = {
            "device_type": "cpu",
            "model_contract": mamp_model_contract(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_state(
                path, model, optimizer, 0, [], order, mask,
                torch.device("cpu"), contract,
            )
            for drifted in (
                {**contract, "device_type": "mps"},
                {
                    **contract,
                    "model_contract": {
                        **mamp_model_contract(),
                        "endpoint_feature_dim": 128,
                    },
                },
            ):
                with self.assertRaisesRegex(ValueError, "contract drifted"):
                    load_state(
                        path, torch.nn.Linear(2, 2),
                        torch.optim.AdamW(torch.nn.Linear(2, 2).parameters()),
                        torch.Generator(), torch.Generator(),
                        torch.device("cpu"), drifted,
                    )

    def test_train_loader_opens_only_x_from_supplied_archive(self):
        accesses = []

        class Archive:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __getitem__(self, key):
                accesses.append(key)
                if key != "X":
                    raise AssertionError(f"unexpected key {key}")
                return np.zeros((2, 3, 45, 21), dtype=np.float32)

        train = Path("/data/train.npz")
        with mock.patch("phase20_pretrain_mamp.np.load", return_value=Archive()) as load:
            result = load_train_windows(train)
        load.assert_called_once_with(train, allow_pickle=False)
        self.assertEqual(accesses, ["X"])
        self.assertEqual(result.shape, (2, 3, 45, 21))

    def test_two_epoch_continuous_and_resumed_training_are_bit_exact(self):
        def make():
            torch.manual_seed(12)
            model = torch.nn.Linear(3, 2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
            return (
                model, optimizer, torch.Generator().manual_seed(13),
                torch.Generator().manual_seed(14), [],
            )

        def epoch(state, number):
            model, optimizer, order, mask, history = state
            indices = torch.randperm(5, generator=order)
            noise = torch.rand((5, 3), generator=mask)
            inputs = torch.arange(15, dtype=torch.float32).reshape(5, 3)[indices]
            targets = torch.arange(5, dtype=torch.long)[indices] % 2
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(inputs + noise), targets)
            loss.backward()
            optimizer.step()
            history.append({"epoch": number, "loss": float(loss.detach())})

        contract = {
            "device_type": "cpu", "model_contract": mamp_model_contract()
        }
        continuous = make()
        epoch(continuous, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_state(
                path, continuous[0], continuous[1], 0, continuous[4],
                continuous[2], continuous[3], torch.device("cpu"), contract,
            )
            epoch(continuous, 1)

            resumed = make()
            start, history = load_state(
                path, resumed[0], resumed[1], resumed[2], resumed[3],
                torch.device("cpu"), contract,
            )
            resumed = (*resumed[:4], history)
            epoch(resumed, start)

            self.assertEqual(continuous[4], resumed[4])
            for name, value in continuous[0].state_dict().items():
                self.assertTrue(torch.equal(value, resumed[0].state_dict()[name]))
            self.assertEqual(
                continuous[1].state_dict()["param_groups"],
                resumed[1].state_dict()["param_groups"],
            )
            for left, right in zip(
                continuous[1].state.values(), resumed[1].state.values()
            ):
                for name in left:
                    if torch.is_tensor(left[name]):
                        self.assertTrue(torch.equal(left[name], right[name]))
                    else:
                        self.assertEqual(left[name], right[name])
            self.assertTrue(torch.equal(
                torch.rand(4, generator=continuous[2]),
                torch.rand(4, generator=resumed[2]),
            ))
            self.assertTrue(torch.equal(
                torch.rand(4, generator=continuous[3]),
                torch.rand(4, generator=resumed[3]),
            ))


if __name__ == "__main__":
    unittest.main()
