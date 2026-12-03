"""Check digital-twin label clipping and known-transition masking."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cache_inhard_dt_updates import annotate
from train_inhard_dt_wrist import criterion, training_targets


class DigitalTwinLabelTests(unittest.TestCase):
    def test_only_observations_inside_half_open_intervals_are_labeled(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "labels.csv"
            path.write_text(
                "Action,Action_start,Action_end\n"
                "Take screwdriver,0.5,1.5\n"
                "Take component,1.0,3.0\n"
            )
            labels, clipped = annotate(path, np.arange(0, 2.5, .5), 2.25)
        np.testing.assert_array_equal(labels, [0, 1, 5, 3, 3])
        self.assertEqual(clipped, 1)

    def test_unknown_boundary_keeps_current_class_supervision(self):
        labels = np.array([1, 5, 2, 3, 4, 0], dtype=np.int64)
        records = [{"start": 0, "stop": 4}, {"start": 4, "stop": 6}]
        packed, known = training_targets(labels, records)
        np.testing.assert_array_equal(known, [0, 0, 0, 1, 0, 1])

        logits = torch.zeros(1, len(labels), 5, requires_grad=True)
        boundary = torch.zeros(1, len(labels), requires_grad=True)

        def model(_):
            return logits, boundary

        values = torch.zeros(1, len(labels), 2)
        change = torch.ones(1, len(labels))
        mask = torch.ones(1, len(labels), dtype=torch.bool)
        loss, count = criterion(
            model, (values, torch.from_numpy(packed[None]), change, mask), torch.ones(5), torch.ones(1),
        )
        loss.backward()
        self.assertEqual(count, 5)
        np.testing.assert_array_equal(boundary.grad.numpy() != 0, known[None])
        np.testing.assert_array_equal(np.any(logits.grad.numpy() != 0, axis=-1), labels[None] < 5)


if __name__ == "__main__":
    unittest.main()
