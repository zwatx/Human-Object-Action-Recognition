import unittest

import torch

from har.causal_seg import CausalTCN
from har.causal_step import cached_tcn_update


class CachedCausalStepTests(unittest.TestCase):
    def test_cached_updates_match_full_conv_at_recording_start_and_after_warmup(self):
        generator = torch.Generator().manual_seed(177)
        features = torch.randn((2, 41, 5), generator=generator)
        for kernel, dilations in ((1, (1, 1, 1)), (3, (1, 1, 1)), (3, (1, 2, 3))):
            with self.subTest(kernel=kernel, dilations=dilations):
                model = CausalTCN(
                    4, input_dim=5, hidden_dim=3, kernel_size=kernel, dilations=dilations,
                    expected_memory_updates=(kernel - 1) * sum(dilations),
                ).eval()
                expected_classes, expected_boundary = model(features)
                states = None
                classes, boundaries = [], []
                for update in features.unbind(1):
                    logits, boundary, states = cached_tcn_update(model, update, states)
                    classes.append(logits)
                    boundaries.append(boundary)
                torch.testing.assert_close(torch.stack(classes, 1), expected_classes)
                torch.testing.assert_close(torch.stack(boundaries, 1), expected_boundary)

    def test_cached_update_rejects_training_mode_and_wrong_batch(self):
        model = CausalTCN(4, input_dim=5, hidden_dim=3)
        with self.assertRaisesRegex(ValueError, "evaluation mode"):
            cached_tcn_update(model, torch.zeros(1, 5))
        model.eval()
        _, _, state = cached_tcn_update(model, torch.zeros(1, 5))
        with self.assertRaisesRegex(ValueError, "input batch"):
            cached_tcn_update(model, torch.zeros(2, 5), state)


if __name__ == "__main__":
    unittest.main()
