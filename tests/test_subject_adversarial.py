import math
import unittest

import torch
import torch.nn.functional as F

from har.subject_adversarial import (
    ClassConditionedSubjectHead,
    gradient_reverse,
    grl_schedule,
)


class GradientReversalTests(unittest.TestCase):
    def test_schedule_endpoints_and_monotonicity(self):
        progress = (0.0, 0.25, 0.5, 0.75, 1.0)
        values = [grl_schedule(value) for value in progress]

        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 2.0 / (1.0 + math.exp(-10.0)) - 1.0)
        self.assertTrue(all(left < right for left, right in zip(values, values[1:])))
        self.assertEqual(grl_schedule(0.75, maximum=0.0), 0.0)

    def test_gradient_reversal_is_identity_with_registered_gradients(self):
        source = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        output = gradient_reverse(source, 0.25)

        torch.testing.assert_close(output, source, rtol=0, atol=0)
        output.sum().backward()
        torch.testing.assert_close(
            source.grad, torch.full_like(source, -0.25), rtol=0, atol=0
        )

        control = torch.tensor([1.0, 2.0], requires_grad=True)
        gradient_reverse(control, 0.0).sum().backward()
        torch.testing.assert_close(
            control.grad, torch.zeros_like(control), rtol=0, atol=0
        )

    def test_invalid_schedule_and_reversal_inputs_fail_closed(self):
        for progress in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(progress=progress):
                with self.assertRaises((TypeError, ValueError)):
                    grl_schedule(progress)
        for gamma in (0.0, -1.0, float("inf"), True):
            with self.subTest(gamma=gamma):
                with self.assertRaises((TypeError, ValueError)):
                    grl_schedule(0.5, gamma=gamma)
        for maximum in (-0.1, 1.1, float("nan"), True):
            with self.subTest(maximum=maximum):
                with self.assertRaises((TypeError, ValueError)):
                    grl_schedule(0.5, maximum=maximum)
        with self.assertRaises(TypeError):
            gradient_reverse([1.0], 1.0)
        with self.assertRaises(ValueError):
            gradient_reverse(torch.ones(1, dtype=torch.long), 1.0)
        with self.assertRaises(ValueError):
            gradient_reverse(torch.ones(1), -0.1)


class ClassConditionedSubjectHeadTests(unittest.TestCase):
    def test_output_shape_includes_background_action(self):
        torch.manual_seed(1)
        head = ClassConditionedSubjectHead()
        features = torch.randn(3, 256)
        targets = torch.tensor([0, 7, 13])

        logits = head(features, targets, coefficient=0.5)

        self.assertEqual(tuple(logits.shape), (3, 8))

    def test_lambda_zero_trains_head_without_feature_gradient(self):
        torch.manual_seed(2)
        head = ClassConditionedSubjectHead()
        features = torch.randn(4, 256, requires_grad=True)
        actions = torch.tensor([0, 1, 2, 13])
        subjects = torch.tensor([0, 1, 2, 7])

        loss = F.cross_entropy(head(features, actions, 0.0), subjects)
        loss.backward()

        torch.testing.assert_close(
            features.grad, torch.zeros_like(features), rtol=0, atol=0
        )
        self.assertIsNotNone(head.classifier.weight.grad)
        self.assertGreater(head.classifier.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(head.classifier.bias.grad.abs().sum().item(), 0.0)

    def test_only_selected_action_slices_receive_head_gradient(self):
        torch.manual_seed(3)
        head = ClassConditionedSubjectHead()
        features = torch.randn(3, 256, requires_grad=True)
        actions = torch.tensor([0, 5, 13])
        subjects = torch.tensor([1, 2, 3])

        F.cross_entropy(head(features, actions, 1.0), subjects).backward()

        weight_gradient = head.classifier.weight.grad.view(14, 8, 256)
        bias_gradient = head.classifier.bias.grad.view(14, 8)
        selected = {0, 5, 13}
        for action in range(14):
            with self.subTest(action=action):
                total = (
                    weight_gradient[action].abs().sum()
                    + bias_gradient[action].abs().sum()
                ).item()
                if action in selected:
                    self.assertGreater(total, 0.0)
                else:
                    self.assertEqual(total, 0.0)

    def test_invalid_constructor_and_forward_inputs_fail_closed(self):
        for arguments in (
            {"feature_dim": 255},
            {"num_classes": 13},
            {"num_subjects": 7},
            {"feature_dim": 256.0},
            {"num_subjects": True},
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises((TypeError, ValueError)):
                    ClassConditionedSubjectHead(**arguments)

        head = ClassConditionedSubjectHead()
        valid_features = torch.zeros(2, 256)
        valid_targets = torch.tensor([0, 13])
        cases = (
            (torch.zeros(2, 255), valid_targets, 0.5),
            (torch.zeros(2, 256, dtype=torch.long), valid_targets, 0.5),
            (torch.full((2, 256), float("nan")), valid_targets, 0.5),
            (valid_features, torch.tensor([[0], [1]]), 0.5),
            (valid_features, torch.tensor([0], dtype=torch.long), 0.5),
            (valid_features, torch.tensor([0.0, 1.0]), 0.5),
            (valid_features, torch.tensor([-1, 0]), 0.5),
            (valid_features, torch.tensor([0, 14]), 0.5),
            (valid_features, valid_targets, 1.1),
        )
        for features, targets, coefficient in cases:
            with self.subTest(
                feature_shape=tuple(features.shape),
                target_shape=tuple(targets.shape),
                coefficient=coefficient,
            ):
                with self.assertRaises((TypeError, ValueError)):
                    head(features, targets, coefficient)


if __name__ == "__main__":
    unittest.main()
