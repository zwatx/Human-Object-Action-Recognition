import unittest

import torch

from har.mamp import (
    MASKED_TOKEN_COUNT,
    MASK_RATIO,
    NUM_FRAMES,
    NUM_JOINTS,
    PATCH_DIM,
    TOKEN_COUNT,
    VISIBLE_TOKEN_COUNT,
    MAMPClassifier,
    MAMPEncoder,
    MAMPPretrainer,
    MaskingPlan,
    build_dual_view,
    fit_dual_view_normalization,
    masked_reconstruction_loss,
    normalize_dual_view,
    normalized_motion_targets,
    sample_motion_aware_mask,
)


def windows(batch=2, device="cpu"):
    return torch.randn(batch, 3, NUM_FRAMES, NUM_JOINTS, device=device)


def identity_statistics(device="cpu"):
    return torch.zeros(6, device=device), torch.ones(6, device=device)


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


class DualViewTests(unittest.TestCase):
    def test_raw_view_is_identity_and_body_hip_is_zero(self):
        source = windows()
        views = build_dual_view(source)

        torch.testing.assert_close(views[:, :3], source, rtol=0, atol=0)
        torch.testing.assert_close(
            views[:, 3:, :, 0], torch.zeros_like(source[:, :, :, 0]), rtol=0, atol=0
        )
        expected_body = source - source[..., :1]
        torch.testing.assert_close(views[:, 3:], expected_body, rtol=0, atol=0)

    def test_fit_statistics_ignore_selection_sentinel(self):
        torch.manual_seed(1)
        source = windows(4)
        fit_indices = torch.tensor([0, 2])
        expected = fit_dual_view_normalization(source, fit_indices)
        source[1].fill_(1e6)
        source[3].fill_(-1e6)
        actual = fit_dual_view_normalization(source, fit_indices)

        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    def test_normalization_keeps_raw_axis_sign(self):
        source = torch.zeros(1, 3, NUM_FRAMES, NUM_JOINTS)
        source[:, 0, :, 1] = 2.0
        mean, std = identity_statistics()
        normalized = normalize_dual_view(source, mean, std)

        self.assertTrue(torch.all(normalized[:, 0, :, 1] > 0))
        self.assertTrue(torch.equal(normalized[:, :3], source))

    def test_invalid_fit_indices_fail_closed(self):
        source = windows(3)
        for indices in ([], [0, 0], [-1], [3], [0.5]):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    fit_dual_view_normalization(source, indices)


class MotionMaskTests(unittest.TestCase):
    def test_exact_patch_and_mask_counts(self):
        source = torch.randn(3, 6, NUM_FRAMES, NUM_JOINTS)
        target = normalized_motion_targets(source)
        plan = sample_motion_aware_mask(
            source, torch.Generator().manual_seed(2)
        )

        self.assertEqual(tuple(target.shape), (3, TOKEN_COUNT, PATCH_DIM))
        self.assertEqual(TOKEN_COUNT, 315)
        self.assertEqual(VISIBLE_TOKEN_COUNT, 31)
        self.assertEqual(MASKED_TOKEN_COUNT, 284)
        self.assertEqual(tuple(plan.ids_keep.shape), (3, 31))
        self.assertTrue(torch.all(plan.mask.sum(1) == 284))

    def test_static_motion_target_is_zero_and_finite(self):
        source = torch.ones(2, 6, NUM_FRAMES, NUM_JOINTS)
        target = normalized_motion_targets(source)

        self.assertTrue(torch.isfinite(target).all())
        torch.testing.assert_close(target, torch.zeros_like(target), rtol=0, atol=0)

    def test_mask_sampler_is_deterministic_and_batch_prefix_independent(self):
        torch.manual_seed(3)
        prefix = torch.randn(2, 6, NUM_FRAMES, NUM_JOINTS)
        later = torch.randn(3, 6, NUM_FRAMES, NUM_JOINTS)
        first = sample_motion_aware_mask(
            prefix, torch.Generator().manual_seed(4)
        )
        repeated = sample_motion_aware_mask(
            prefix, torch.Generator().manual_seed(4)
        )
        combined = sample_motion_aware_mask(
            torch.cat((prefix, later)), torch.Generator().manual_seed(4)
        )

        self.assertTrue(torch.equal(first.mask, repeated.mask))
        self.assertTrue(torch.equal(first.ids_keep, repeated.ids_keep))
        self.assertTrue(torch.equal(first.ids_restore, repeated.ids_restore))
        self.assertTrue(torch.equal(first.mask, combined.mask[:2]))
        self.assertTrue(torch.equal(first.ids_keep, combined.ids_keep[:2]))

    def test_reconstruction_loss_uses_only_masked_patches(self):
        prediction = torch.zeros(1, TOKEN_COUNT, PATCH_DIM)
        target = torch.zeros_like(prediction)
        mask = torch.zeros(1, TOKEN_COUNT, dtype=torch.bool)
        mask[:, 0] = True
        target[:, 0] = 2.0
        expected = masked_reconstruction_loss(prediction, target, mask)
        target[:, 1] = 1e6
        actual = masked_reconstruction_loss(prediction, target, mask)

        self.assertEqual(expected.item(), 4.0)
        self.assertEqual(actual.item(), expected.item())

    def test_non_registered_mask_ratio_and_accelerator_sampler_fail_closed(self):
        source = torch.randn(1, 6, NUM_FRAMES, NUM_JOINTS)
        with self.assertRaises(ValueError):
            sample_motion_aware_mask(
                source, torch.Generator().manual_seed(1), mask_ratio=MASK_RATIO - 0.1
            )

    def test_inconsistent_masking_plan_fails_closed(self):
        source = torch.randn(1, 6, NUM_FRAMES, NUM_JOINTS)
        plan = sample_motion_aware_mask(
            source, torch.Generator().manual_seed(11)
        )
        bad_keep = plan.ids_keep.clone()
        bad_keep[:, 0] = bad_keep[:, 1]
        with self.assertRaises(ValueError):
            MaskingPlan(plan.mask, bad_keep, plan.ids_restore)


class MAMPModelTests(unittest.TestCase):
    def make_models(self):
        mean, std = identity_statistics()
        pretrainer = MAMPPretrainer(MAMPEncoder(mean, std))
        classifier = MAMPClassifier(MAMPEncoder(mean, std))
        return pretrainer, classifier

    def test_cpu_pretraining_forward_backward_is_finite(self):
        torch.manual_seed(5)
        source = windows(2)
        mean, std = identity_statistics()
        normalized = normalize_dual_view(source, mean, std)
        plan = sample_motion_aware_mask(
            normalized, torch.Generator().manual_seed(6)
        )
        model = MAMPPretrainer(MAMPEncoder(mean, std))

        loss, prediction, target = model(source, plan)
        loss.backward()

        self.assertEqual(tuple(prediction.shape), (2, TOKEN_COUNT, PATCH_DIM))
        self.assertEqual(tuple(target.shape), tuple(prediction.shape))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.encoder.patch_embedding.weight.grad).all())
        self.assertTrue(torch.isfinite(model.motion_head.weight.grad).all())

    def test_classifier_shapes_and_parameter_bounds(self):
        pretrainer, classifier = self.make_models()
        source = windows(2)

        tokens = classifier.encoder.encode_full(source)
        features = classifier.extract_features(source)
        logits = classifier(source)

        self.assertEqual(tuple(tokens.shape), (2, TOKEN_COUNT, 192))
        self.assertEqual(tuple(features.shape), (2, 256))
        self.assertEqual(tuple(logits.shape), (2, 14))
        self.assertLess(parameter_count(pretrainer), 2_400_000)
        self.assertLess(parameter_count(classifier), 2_000_000)
        self.assertGreater(parameter_count(pretrainer), parameter_count(classifier))

    def test_classifier_batch_independence(self):
        torch.manual_seed(7)
        _, classifier = self.make_models()
        classifier.eval()
        prefix, later = windows(2), windows(3)

        expected = classifier(prefix)
        actual = classifier(torch.cat((prefix, later)))[: len(prefix)]

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_encoder_transfer_is_strict_and_reproduces_tokens(self):
        torch.manual_seed(8)
        mean, std = identity_statistics()
        source = MAMPEncoder(mean, std)
        restored = MAMPEncoder(mean, std)
        restored.load_state_dict(source.state_dict(), strict=True)
        batch = windows(1)

        torch.testing.assert_close(
            restored.encode_full(batch), source.encode_full(batch), rtol=0, atol=0
        )

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_pretraining_and_endpoint_smoke(self):
        device = torch.device("mps")
        source_cpu = windows(1)
        mean, std = identity_statistics()
        normalized = normalize_dual_view(source_cpu, mean, std)
        plan = sample_motion_aware_mask(
            normalized, torch.Generator().manual_seed(9)
        ).to(device)
        source = source_cpu.to(device)
        pretrainer = MAMPPretrainer(MAMPEncoder(mean, std)).to(device)
        classifier = MAMPClassifier(MAMPEncoder(mean, std)).to(device)

        loss, _, _ = pretrainer(source, plan)
        loss.backward()
        logits = classifier(source)

        self.assertTrue(torch.isfinite(loss).cpu())
        self.assertTrue(torch.isfinite(logits).all().cpu())
        self.assertEqual(logits.device.type, "mps")


if __name__ == "__main__":
    unittest.main()
