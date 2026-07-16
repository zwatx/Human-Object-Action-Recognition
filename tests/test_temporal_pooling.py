import unittest

import numpy as np
import torch

from har.model import STGCN
from har.temporal_pooling import (
    MAX_HEAD_PARAMETERS,
    OfflineDenseTokenUpperBound,
    POOLING_VARIANTS,
    TemporalPoolingHead,
    build_temporal_pooling_head,
)


class TemporalFeatureTests(unittest.TestCase):
    def test_registered_window_produces_oldest_to_newest_twelve_tokens(self):
        adjacency = np.stack([np.eye(3, dtype=np.float32)] * 3)
        model = STGCN(4, adjacency, in_channels=3, dropout=0).eval()
        inputs = torch.randn(2, 3, 45, 3)

        with torch.no_grad():
            tokens = model.extract_temporal_features(inputs)
            historical = model.extract_features(inputs)

        self.assertEqual(tokens.shape, (2, 12, 256))
        torch.testing.assert_close(tokens.mean(dim=1), historical)


class TemporalPoolingHeadTests(unittest.TestCase):
    def test_all_variants_have_bounded_parameters_and_class_logits(self):
        tokens = torch.randn(3, 12, 256)
        for variant in POOLING_VARIANTS:
            with self.subTest(variant=variant):
                head = TemporalPoolingHead(variant, 14)
                self.assertEqual(head(tokens).shape, (3, 14))
                self.assertLess(
                    sum(parameter.numel() for parameter in head.parameters()),
                    MAX_HEAD_PARAMETERS,
                )

    def test_global_compatible_initialization_preserves_source_logits(self):
        torch.manual_seed(7)
        tokens = torch.randn(4, 12, 256)
        weight = torch.randn(5, 256, 1, 1)
        bias = torch.randn(5)
        expected = tokens.mean(dim=1) @ weight[:, :, 0, 0].T + bias

        for variant in ("global", "endpoint_global", "recency_attention"):
            with self.subTest(variant=variant):
                head = build_temporal_pooling_head(
                    variant,
                    5,
                    classifier_weight=weight,
                    classifier_bias=bias,
                )
                torch.testing.assert_close(head(tokens), expected)

    def test_endpoint_initialization_copies_source_classifier(self):
        tokens = torch.randn(2, 12, 256)
        weight = torch.randn(3, 256)
        bias = torch.randn(3)
        head = TemporalPoolingHead("endpoint", 3).initialize_from_classifier(weight, bias)
        torch.testing.assert_close(head(tokens), tokens[:, -1] @ weight.T + bias)

    def test_recency_bias_makes_token_order_observable(self):
        head = TemporalPoolingHead(
            "recency_attention", 1, token_dim=1, token_count=3, attention_dim=1
        )
        with torch.no_grad():
            for parameter in head.content_score.parameters():
                parameter.zero_()
            head.recency_bias.copy_(torch.tensor([-4.0, 0.0, 4.0]))
            head.classifier.weight.fill_(1.0)
            head.classifier.bias.zero_()
        tokens = torch.tensor([[[1.0], [2.0], [8.0]]])

        forward = head(tokens)
        reversed_order = head(tokens.flip(1))

        self.assertGreater(forward.item(), reversed_order.item())

    def test_attention_source_initialization_keeps_content_gradient_alive(self):
        torch.manual_seed(13)
        tokens = torch.randn(4, 12, 6)
        weight = torch.randn(3, 6)
        bias = torch.randn(3)
        head = TemporalPoolingHead(
            "recency_attention", 3, token_dim=6, token_count=12, attention_dim=4
        ).initialize_from_classifier(weight, bias)
        expected = tokens.mean(dim=1) @ weight.T + bias
        torch.testing.assert_close(head(tokens), expected)
        torch.nn.functional.cross_entropy(head(tokens), torch.tensor([0, 1, 2, 0])).backward()
        self.assertGreater(head.content_score[-1].weight.grad.abs().sum().item(), 0.0)

    def test_shape_validation_is_explicit(self):
        head = TemporalPoolingHead("global", 3, token_dim=4, token_count=2)
        with self.assertRaisesRegex(ValueError, "shape"):
            head(torch.randn(2, 4))
        with self.assertRaisesRegex(ValueError, "token dimension"):
            head(torch.randn(2, 2, 5))
        with self.assertRaisesRegex(ValueError, "token_count"):
            head(torch.randn(2, 3, 4))

    def test_offline_upper_bound_is_explicitly_bidirectional(self):
        torch.manual_seed(3)
        model = OfflineDenseTokenUpperBound(
            3, token_dim=2, token_count=2, projected_dim=2, hidden_dim=4
        ).eval()
        tokens = torch.randn(5, 2, 2)
        before = model(tokens)
        changed = tokens.clone()
        changed[3:] += 10.0
        after = model(changed)
        self.assertFalse(torch.allclose(before[2], after[2]))


if __name__ == "__main__":
    unittest.main()
