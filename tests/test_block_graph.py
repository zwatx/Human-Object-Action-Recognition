import io
import unittest

import torch

from har.block_graph import BlockSpatialGraphConv


def chain_adjacency(joints=5, device="cpu"):
    graph = torch.zeros(3, joints, joints, device=device)
    graph[0] = torch.eye(joints, device=device)
    for joint in range(joints - 1):
        graph[1, joint, joint + 1] = 1.0
        graph[2, joint + 1, joint] = 1.0
    return graph


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


class BlockSpatialGraphConvTests(unittest.TestCase):
    def test_shortest_paths_use_undirected_subset_union(self):
        graph = torch.zeros(2, 4, 4)
        graph[0, 0, 1] = 1.0
        graph[1, 2, 1] = 1.0
        graph[1, 2, 3] = 1.0

        distances = BlockSpatialGraphConv.shortest_path_distances(graph)

        expected = torch.tensor(
            [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]]
        )
        torch.testing.assert_close(distances, expected, rtol=0, atol=0)

    def test_invalid_or_disconnected_adjacency_fails_closed(self):
        invalid = (
            torch.zeros(2, 4, 3),
            torch.zeros(2, 4, 4),
            torch.ones(2, 4, 4, dtype=torch.int64),
            torch.full((2, 4, 4), float("nan")),
        )
        for graph in invalid:
            with self.subTest(shape=tuple(graph.shape), dtype=graph.dtype):
                with self.assertRaises(ValueError):
                    BlockSpatialGraphConv(3, 8, graph)

    def test_shape_and_finite_forward_backward(self):
        torch.manual_seed(1)
        module = BlockSpatialGraphConv(16, 24, chain_adjacency())
        x = torch.randn(2, 16, 7, 5, requires_grad=True)

        result = module(x)
        result.square().mean().backward()

        self.assertEqual(tuple(result.shape), (2, 24, 7, 5))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(module.block_topology.grad).all())
        self.assertTrue(torch.isfinite(module.distance_lookup.grad).all())

    def test_plain_and_spd_are_exact_capacity_controls(self):
        graph = chain_adjacency()
        plain = BlockSpatialGraphConv(16, 24, graph, use_spd=False)
        spd = BlockSpatialGraphConv(16, 24, graph, use_spd=True)

        self.assertEqual(parameter_count(plain), parameter_count(spd))
        self.assertEqual(tuple(plain.state_dict()), tuple(spd.state_dict()))
        for key in plain.state_dict():
            self.assertEqual(
                tuple(plain.state_dict()[key].shape),
                tuple(spd.state_dict()[key].shape),
            )

    def test_plain_output_is_independent_of_distance_lookup(self):
        torch.manual_seed(2)
        module = BlockSpatialGraphConv(16, 24, chain_adjacency(), use_spd=False)
        x = torch.randn(2, 16, 6, 5)
        expected = module(x)

        with torch.no_grad():
            module.distance_lookup.normal_()

        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)

    def test_spd_output_uses_distance_lookup(self):
        torch.manual_seed(3)
        module = BlockSpatialGraphConv(16, 24, chain_adjacency(), use_spd=True)
        x = torch.randn(2, 16, 6, 5)
        expected = module(x)

        with torch.no_grad():
            module.distance_lookup.normal_()

        self.assertFalse(torch.equal(module(x), expected))

    def test_later_batch_items_do_not_change_prefix(self):
        torch.manual_seed(4)
        module = BlockSpatialGraphConv(16, 24, chain_adjacency()).eval()
        prefix = torch.randn(2, 16, 6, 5)
        later = torch.randn(3, 16, 6, 5)

        expected = module(prefix)
        actual = module(torch.cat((prefix, later), dim=0))[: len(prefix)]

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_loads_before_first_forward(self):
        torch.manual_seed(5)
        graph = chain_adjacency()
        source = BlockSpatialGraphConv(16, 24, graph)
        with torch.no_grad():
            source.block_topology.add_(0.1)
            source.distance_lookup.normal_()
        buffer = io.BytesIO()
        torch.save(source.state_dict(), buffer)
        buffer.seek(0)

        restored = BlockSpatialGraphConv(16, 24, graph)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        x = torch.randn(2, 16, 4, 5)

        self.assertEqual(tuple(restored.shortest_path.shape), (5, 5))
        torch.testing.assert_close(restored(x), source(x), rtol=0, atol=0)

    def test_heads_are_deterministic_and_divisibility_fails_closed(self):
        graph = chain_adjacency()
        self.assertEqual(BlockSpatialGraphConv(8, 7, graph).num_heads, 1)
        self.assertEqual(BlockSpatialGraphConv(16, 24, graph).num_heads, 8)
        for in_ch, out_ch in ((10, 16), (16, 20)):
            with self.subTest(in_ch=in_ch, out_ch=out_ch):
                with self.assertRaises(ValueError):
                    BlockSpatialGraphConv(in_ch, out_ch, graph)

    def test_invalid_inputs_fail_closed(self):
        module = BlockSpatialGraphConv(16, 24, chain_adjacency())
        invalid = (
            torch.randn(2, 16, 5),
            torch.randn(2, 8, 5, 5),
            torch.randn(2, 16, 0, 5),
            torch.randn(2, 16, 5, 4),
            torch.ones(2, 16, 5, 5, dtype=torch.int64),
        )
        for x in invalid:
            with self.subTest(shape=tuple(x.shape), dtype=x.dtype):
                with self.assertRaises(ValueError):
                    module(x)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_smoke(self):
        device = torch.device("mps")
        module = BlockSpatialGraphConv(16, 24, chain_adjacency()).to(device)
        result = module(torch.randn(2, 16, 6, 5, device=device))

        self.assertEqual(result.device.type, "mps")
        self.assertTrue(torch.isfinite(result).all().cpu())


if __name__ == "__main__":
    unittest.main()
