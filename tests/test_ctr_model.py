import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from har.ctr_graph import CTRSpatialGraphConv
from har.evaluate import load_model
from har.model import SPATIAL_OPERATORS, STGCN


def adjacency(joints):
    values = np.zeros((3, joints, joints), dtype=np.float32)
    values[0] = np.eye(joints, dtype=np.float32)
    for joint in range(joints - 1):
        values[1, joint, joint + 1] = 1.0
        values[2, joint + 1, joint] = 1.0
    return values


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


class CTRModelIntegrationTests(unittest.TestCase):
    def test_default_stgcn_is_bit_exact_with_explicit_operator(self):
        torch.manual_seed(4)
        default = STGCN(14, adjacency(5), dropout=0.0).eval()
        explicit = STGCN(
            14, adjacency(5), dropout=0.0, spatial_operator="stgcn"
        ).eval()
        explicit.load_state_dict(default.state_dict())
        x = torch.randn(2, 3, 45, 5)

        self.assertEqual(tuple(SPATIAL_OPERATORS), (
            "stgcn", "ctr_static", "ctr_dynamic", "block_plain", "block_spd"
        ))
        self.assertEqual(tuple(default.state_dict()), tuple(explicit.state_dict()))
        torch.testing.assert_close(default(x), explicit(x), rtol=0, atol=0)

    def test_ctr_controls_match_at_zero_scale_and_use_no_edge_importance(self):
        torch.manual_seed(5)
        static = STGCN(
            14, adjacency(5), dropout=0.0, spatial_operator="ctr_static"
        ).eval()
        dynamic = STGCN(
            14, adjacency(5), dropout=0.0, spatial_operator="ctr_dynamic"
        ).eval()
        dynamic.load_state_dict(static.state_dict())
        x = torch.randn(2, 3, 45, 5)

        self.assertEqual(parameter_count(static), parameter_count(dynamic))
        self.assertFalse(any(name.startswith("edge_imp.") for name, _ in static.named_parameters()))
        self.assertTrue(
            all(isinstance(block.gcn, CTRSpatialGraphConv) for block in static.blocks)
        )
        torch.testing.assert_close(static(x), dynamic(x), rtol=0, atol=0)

    def test_ctr_preserves_classifier_embedding_and_temporal_token_contracts(self):
        model = STGCN(
            14, adjacency(5), dropout=0.0, spatial_operator="ctr_dynamic"
        ).eval()
        x = torch.randn(2, 3, 45, 5)
        logits = model(x)
        embeddings = model.extract_features(x)
        tokens = model.extract_temporal_features(x)

        self.assertEqual(tuple(logits.shape), (2, 14))
        self.assertEqual(tuple(embeddings.shape), (2, 256))
        self.assertEqual(tuple(tokens.shape), (2, 12, 256))
        torch.testing.assert_close(tokens.mean(1), embeddings, rtol=1e-5, atol=1e-6)

    def test_ctr_whole_model_budget_is_at_most_ten_percent(self):
        baseline = STGCN(14, adjacency(21), spatial_operator="stgcn")
        static = STGCN(14, adjacency(21), spatial_operator="ctr_static")
        dynamic = STGCN(14, adjacency(21), spatial_operator="ctr_dynamic")

        self.assertEqual(parameter_count(static), parameter_count(dynamic))
        self.assertLessEqual(parameter_count(dynamic) / parameter_count(baseline), 1.10)

    def test_invalid_or_double_topology_configuration_fails(self):
        with self.assertRaisesRegex(ValueError, "unknown spatial operator"):
            STGCN(14, adjacency(5), spatial_operator="unknown")
        with self.assertRaisesRegex(ValueError, "cannot use adaptive_graph"):
            STGCN(
                14,
                adjacency(5),
                adaptive_graph=True,
                spatial_operator="ctr_dynamic",
            )

    def test_load_model_normalizes_legacy_and_reconstructs_ctr(self):
        parents = [-1, 0, 1, 2, 3]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "parents.json").write_text(
                json.dumps({"parents": parents, "center": 0})
            )
            (data / "classes.json").write_text(
                json.dumps([{"label": str(index)} for index in range(14)])
            )
            graph_adjacency = adjacency(5)
            for operator, config_value in (("stgcn", None), ("ctr_dynamic", "ctr_dynamic")):
                run = root / operator
                run.mkdir()
                config = {"data": str(data), "parents_json": str(data / "parents.json")}
                if config_value is not None:
                    config["spatial_operator"] = config_value
                (run / "config.json").write_text(json.dumps(config))
                source = STGCN(14, graph_adjacency, spatial_operator=operator)
                torch.save(source.state_dict(), run / "best.pt")

                loaded, _, normalized = load_model(run, data, torch.device("cpu"))
                self.assertEqual(loaded.spatial_operator, operator)
                self.assertEqual(normalized["spatial_operator"], operator)
                self.assertEqual(normalized["parameter_count"], parameter_count(source))


if __name__ == "__main__":
    unittest.main()
