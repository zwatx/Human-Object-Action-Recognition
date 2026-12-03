import unittest
from unittest.mock import patch

import torch

from har.train import early_stopping_due, resolve_device


class B40EndpointTests(unittest.TestCase):
    def test_early_stopping_respects_minimum_and_patience(self):
        self.assertFalse(early_stopping_due(9, 0, 15, 10))
        self.assertFalse(early_stopping_due(14, 5, 15, 10))
        self.assertTrue(early_stopping_due(15, 5, 15, 10))
        self.assertFalse(early_stopping_due(59, 0, 15, 0))

    def test_explicit_cuda_fails_closed_when_unavailable(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA was requested"):
                resolve_device("cuda")
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
