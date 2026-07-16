import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from har.block_graph import BlockSpatialGraphConv
from har.evaluate import load_model
from har.model import STGCN


def adjacency(joints):
    values = np.zeros((3, joints, joints), dtype=np.float32)
    values[0] = np.eye(joints, dtype=np.float32)
    for joint in range(joints - 1):
        values[1, joint, joint + 1] = 1.0
        values[2, joint + 1, joint] = 1.0
    return values


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


class BlockModelIntegrationTests(unittest.TestCase):
    def test_controls_are_capacity_matched_and_keep_topology_internal(self):
        plain = STGCN(14, adjacency(5), dropout=0.0, spatial_operator="block_plain")
        spd = STGCN(14, adjacency(5), dropout=0.0, spatial_operator="block_spd")

        self.assertEqual(parameter_count(plain), parameter_count(spd))
        self.assertEqual(tuple(plain.state_dict()), tuple(spd.state_dict()))
        self.assertFalse(any(name.startswith("edge_imp.") for name, _ in plain.named_parameters()))
        self.assertTrue(
            all(isinstance(block.gcn, BlockSpatialGraphConv) for block in plain.blocks)
        )
        spd.load_state_dict(plain.state_dict())
        x = torch.randn(2, 3, 45, 5)
        torch.testing.assert_close(plain.eval()(x), spd.eval()(x), rtol=0, atol=0)

    def test_block_preserves_logits_embeddings_and_temporal_tokens(self):
        model = STGCN(
            14, adjacency(5), dropout=0.0, spatial_operator="block_spd"
        ).eval()
        x = torch.randn(2, 3, 45, 5)

        logits = model(x)
        embeddings = model.extract_features(x)
        tokens = model.extract_temporal_features(x)

        self.assertEqual(tuple(logits.shape), (2, 14))
        self.assertEqual(tuple(embeddings.shape), (2, 256))
        self.assertEqual(tuple(tokens.shape), (2, 12, 256))
        torch.testing.assert_close(tokens.mean(1), embeddings, rtol=1e-5, atol=1e-6)

    def test_block_whole_model_budget_is_at_most_ten_percent(self):
        baseline = STGCN(14, adjacency(21), spatial_operator="stgcn")
        plain = STGCN(14, adjacency(21), spatial_operator="block_plain")
        spd = STGCN(14, adjacency(21), spatial_operator="block_spd")

        self.assertEqual(parameter_count(plain), parameter_count(spd))
        self.assertLessEqual(parameter_count(spd) / parameter_count(baseline), 1.10)

    def test_load_model_reconstructs_block_checkpoint_before_forward(self):
        parents = [-1, 0, 1, 2, 3]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            run = root / "run"
            data.mkdir()
            run.mkdir()
            (data / "parents.json").write_text(
                json.dumps({"parents": parents, "center": 0})
            )
            (data / "classes.json").write_text(
                json.dumps([{"label": str(index)} for index in range(14)])
            )
            source = STGCN(14, adjacency(5), spatial_operator="block_spd")
            (run / "config.json").write_text(json.dumps({
                "data": str(data),
                "parents_json": str(data / "parents.json"),
                "spatial_operator": "block_spd",
            }))
            torch.save(source.state_dict(), run / "best.pt")

            loaded, _, normalized = load_model(run, data, torch.device("cpu"))

            self.assertEqual(loaded.spatial_operator, "block_spd")
            self.assertEqual(normalized["spatial_operator"], "block_spd")
            self.assertEqual(normalized["parameter_count"], parameter_count(source))
            self.assertEqual(tuple(loaded.state_dict()), tuple(source.state_dict()))


if __name__ == "__main__":
    unittest.main()
