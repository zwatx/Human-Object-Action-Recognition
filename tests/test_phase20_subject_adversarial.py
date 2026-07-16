import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import phase20_train_subject_adversarial as training
from har.model import STGCN
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)


def sequence_index_fixture():
    train_subjects = [
        *sorted(FIT_SUBJECTS),
        *sorted(CALIBRATION_SUBJECTS),
        *sorted(SELECTION_SUBJECTS),
    ]
    train = [
        {
            "recording": f"{subject}_R01",
            "start": index * 2,
            "stop": index * 2 + 2,
            "stream": f"streams/{subject}_R01.npz",
        }
        for index, subject in enumerate(train_subjects)
    ]
    final = [
        {
            "recording": f"{subject}_R01",
            "start": index,
            "stop": index + 1,
            "stream": f"streams/{subject}_R01.npz",
        }
        for index, subject in enumerate(sorted(FINAL_SUBJECTS))
    ]
    return {"splits": {"train": train, "val": final}}


class SubjectTargetTests(unittest.TestCase):
    def test_subject_targets_cover_only_registered_fit_rows(self):
        index = sequence_index_fixture()
        fit, targets, mapping = training.subject_targets_from_protocol(index)

        self.assertEqual(mapping, {subject: i for i, subject in enumerate(sorted(FIT_SUBJECTS))})
        self.assertEqual(len(fit), 16)
        self.assertEqual(targets.tolist(), [value for value in range(8) for _ in range(2)])
        self.assertTrue(np.all(fit < 16))

    def test_overlapping_fit_slice_fails_closed(self):
        index = sequence_index_fixture()
        index["splits"]["train"][1]["start"] = 1
        with self.assertRaises(ValueError):
            training.subject_targets_from_protocol(index)


class ScheduleAndOrderTests(unittest.TestCase):
    def test_registered_grl_progress_and_control(self):
        total = 45 * 568
        self.assertEqual(training.grl_coefficient("control", total - 1, total), 0.0)
        self.assertEqual(training.grl_coefficient("adversarial", 0, total), 0.0)
        self.assertGreater(training.grl_coefficient("adversarial", total - 1, total), 0.999)
        with self.assertRaises(ValueError):
            training.grl_coefficient("other", 0, total)

    def test_sampler_order_is_reproducible_and_audited(self):
        left = training.AuditedRandomSampler(11, torch.Generator().manual_seed(0))
        right = training.AuditedRandomSampler(11, torch.Generator().manual_seed(0))
        self.assertEqual(list(left), list(right))
        np.testing.assert_array_equal(left.last_order, right.last_order)
        self.assertEqual(len(np.unique(left.last_order)), 11)


class ModelAndResumeTests(unittest.TestCase):
    def setUp(self):
        self.adjacency = np.eye(5, dtype=np.float32)[None]

    def test_shared_endpoint_forward_matches_plain_forward(self):
        torch.manual_seed(4)
        model = STGCN(14, self.adjacency, dropout=0.0).eval()
        values = torch.randn(2, 3, 9, 5)
        with torch.no_grad():
            expected = model(values)
            actual, features = model.forward_endpoint_with_features(values)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(tuple(features.shape), (2, 256))

    def test_subject_head_construction_does_not_shift_action_initialization(self):
        torch.manual_seed(training.SEED)
        expected = STGCN(14, self.adjacency, spatial_operator="stgcn").state_dict()
        actual, head = training._build_models(self.adjacency, torch.device("cpu"))
        for name, value in expected.items():
            torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 28784)

    def test_resume_restores_models_optimizer_scheduler_and_order_generator(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train_state.pt"
            action = torch.nn.Linear(3, 2)
            subject = torch.nn.Linear(3, 2)
            optimizer = torch.optim.SGD(
                [*action.parameters(), *subject.parameters()], lr=0.05, momentum=0.9
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
            generator = torch.Generator().manual_seed(7)
            contract = {"optimizer_rows": 32}
            history = [{"epoch": 0}]
            expected_action = {k: v.clone() for k, v in action.state_dict().items()}
            expected_subject = {k: v.clone() for k, v in subject.state_dict().items()}
            expected_generator = generator.get_state().clone()
            training._save_training_state(
                path,
                contract,
                0,
                action,
                subject,
                optimizer,
                scheduler,
                history,
                generator,
                torch.device("cpu"),
            )
            with torch.no_grad():
                for parameter in [*action.parameters(), *subject.parameters()]:
                    parameter.add_(1.0)
            generator.manual_seed(99)

            start, restored_history = training._load_training_state(
                path,
                contract,
                action,
                subject,
                optimizer,
                scheduler,
                generator,
                torch.device("cpu"),
            )

            self.assertEqual(start, 1)
            self.assertEqual(restored_history, history)
            for name, value in expected_action.items():
                torch.testing.assert_close(action.state_dict()[name], value, rtol=0, atol=0)
            for name, value in expected_subject.items():
                torch.testing.assert_close(subject.state_dict()[name], value, rtol=0, atol=0)
            torch.testing.assert_close(generator.get_state(), expected_generator, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
