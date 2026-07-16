import io
import unittest

import torch

from har.ctr_graph import CTRSpatialGraphConv


def adjacency(k=3, joints=5, device="cpu"):
    graph = torch.zeros(k, joints, joints, device=device)
    graph[0] = torch.eye(joints, device=device)
    for joint in range(joints - 1):
        graph[1, joint, joint + 1] = 1.0
        graph[2, joint + 1, joint] = 1.0
    return graph


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


class CTRSpatialGraphConvTests(unittest.TestCase):
    def test_shape_and_later_batch_items_do_not_change_prefix(self):
        torch.manual_seed(1)
        module = CTRSpatialGraphConv(3, 8, 3, 5).eval()
        graph = adjacency()
        prefix = torch.randn(2, 3, 7, 5)
        later = torch.randn(3, 3, 7, 5)

        expected = module(prefix, graph)
        actual = module(torch.cat((prefix, later)), graph)[: len(prefix)]

        self.assertEqual(tuple(expected.shape), (2, 8, 7, 5))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_static_and_dynamic_have_equal_parameters_and_zero_scale_outputs(self):
        torch.manual_seed(2)
        graph = adjacency()
        dynamic = CTRSpatialGraphConv(4, 6, 3, 5, relation_channels=3, dynamic=True)
        static = CTRSpatialGraphConv(4, 6, 3, 5, relation_channels=3, dynamic=False)
        x = torch.randn(2, 4, 6, 5)
        dynamic(x, graph)
        static(x, graph)
        static.load_state_dict(dynamic.state_dict())

        self.assertEqual(parameter_count(dynamic), parameter_count(static))
        self.assertTrue(torch.equal(dynamic.alpha, torch.zeros_like(dynamic.alpha)))
        self.assertTrue(
            torch.equal(dynamic.base_offset, torch.zeros_like(dynamic.base_offset))
        )
        torch.testing.assert_close(dynamic(x, graph), static(x, graph), rtol=0, atol=0)

    def test_dynamic_relation_matches_input_to_output_adjacency_convention(self):
        module = CTRSpatialGraphConv(
            1, 1, 1, 3, relation_channels=1, dynamic=True
        )
        graph = torch.zeros(1, 3, 3)
        x = torch.tensor([[[[1.0, 2.0, 4.0]]]])
        with torch.no_grad():
            for layer in (
                module.value[0], module.query[0], module.key[0], module.relation[0]
            ):
                layer.weight.fill_(1.0)
                layer.bias.zero_()
            module.alpha.fill_(1.0)
        relation = torch.tanh(x[0, 0, 0].unsqueeze(0) - x[0, 0, 0].unsqueeze(1))
        expected = torch.einsum("i,ij->j", x[0, 0, 0], relation)

        actual = module(x, graph)[0, 0, 0]

        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    def test_checkpoint_loads_before_first_forward(self):
        torch.manual_seed(8)
        graph = adjacency()
        x = torch.randn(2, 3, 4, 5)
        source = CTRSpatialGraphConv(3, 7, 3, 5)
        with torch.no_grad():
            source.base_offset.add_(0.1)
            source.alpha.add_(0.2)

        restored = CTRSpatialGraphConv(3, 7, 3, 5)
        restored.load_state_dict(source.state_dict())

        self.assertEqual(tuple(restored.base_offset.shape), (3, 5, 5))
        torch.testing.assert_close(restored(x, graph), source(x, graph), rtol=0, atol=0)

    def test_checkpoint_and_parameter_count_work_before_first_forward(self):
        module = CTRSpatialGraphConv(3, 5, 3, 5)
        expected_count = parameter_count(module)
        state = module.state_dict()
        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)
        restored = CTRSpatialGraphConv(3, 5, 3, 5)
        restored.load_state_dict(torch.load(buffer, weights_only=True))

        self.assertEqual(parameter_count(restored), expected_count)
        self.assertEqual(tuple(state["base_offset"].shape), (3, 5, 5))

    def test_optimizer_built_before_forward_tracks_topology_offset(self):
        module = CTRSpatialGraphConv(3, 5, 3, 5)
        optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
        parameter_id = id(module.base_offset)
        module(torch.randn(2, 3, 4, 5), adjacency()).square().mean().backward()
        before = module.base_offset.detach().clone()
        optimizer.step()

        self.assertEqual(id(module.base_offset), parameter_id)
        self.assertTrue(
            any(
                parameter is module.base_offset
                for group in optimizer.param_groups
                for parameter in group["params"]
            )
        )
        self.assertFalse(torch.equal(module.base_offset, before))

    def test_alpha_gets_first_step_gradient_before_relation_parameters(self):
        torch.manual_seed(3)
        module = CTRSpatialGraphConv(3, 5, 3, 5)
        output = module(torch.randn(2, 3, 4, 5), adjacency())
        output.square().mean().backward()

        self.assertGreater(module.alpha.grad.abs().sum().item(), 0.0)
        self.assertEqual(module.relation[0].weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(module.query[0].weight.grad.abs().sum().item(), 0.0)

    def test_relation_parameters_get_gradients_after_alpha_moves(self):
        torch.manual_seed(4)
        module = CTRSpatialGraphConv(3, 5, 3, 5)
        graph = adjacency()
        module(torch.randn(1, 3, 2, 5), graph)
        with torch.no_grad():
            module.alpha.fill_(0.25)
        module.zero_grad(set_to_none=True)
        module(torch.randn(2, 3, 4, 5), graph).square().mean().backward()

        self.assertGreater(module.relation[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(module.query[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(module.key[0].weight.grad.abs().sum().item(), 0.0)

    def test_zero_refinement_uses_physical_adjacency_exactly(self):
        module = CTRSpatialGraphConv(2, 2, 3, 4, dynamic=False)
        graph = adjacency(joints=4)
        x = torch.arange(1, 1 + 2 * 3 * 4, dtype=torch.float32).view(1, 2, 3, 4)
        module(x, graph)
        with torch.no_grad():
            for projection in module.value:
                projection.weight.zero_()
                projection.bias.zero_()
            module.value[1].weight[:, :, 0, 0].copy_(torch.eye(2))

        expected = torch.einsum("nctv,vw->nctw", x, graph[1])
        torch.testing.assert_close(module(x, graph), expected, rtol=0, atol=0)

    def test_invalid_shapes_fail_closed(self):
        module = CTRSpatialGraphConv(3, 4, 3, 5)
        graph = adjacency()
        invalid = (
            (torch.randn(2, 3, 5), graph),
            (torch.randn(2, 2, 5, 5), graph),
            (torch.randn(2, 3, 5, 5), torch.randn(2, 5, 5)),
            (torch.randn(2, 3, 5, 5), torch.randn(3, 5, 4)),
            (torch.randn(2, 3, 5, 4), graph),
            (torch.ones(2, 3, 5, 5, dtype=torch.int64), graph),
        )
        for x, current_graph in invalid:
            with self.subTest(x=tuple(x.shape), A=tuple(current_graph.shape)):
                with self.assertRaises(ValueError):
                    module(x, current_graph)

    def test_cpu_smoke(self):
        module = CTRSpatialGraphConv(3, 8, 3, 5)
        result = module(torch.randn(2, 3, 6, 5), adjacency())
        self.assertTrue(torch.isfinite(result).all())

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_smoke(self):
        device = torch.device("mps")
        module = CTRSpatialGraphConv(3, 8, 3, 5).to(device)
        result = module(torch.randn(2, 3, 6, 5, device=device), adjacency(device=device))
        self.assertEqual(result.device.type, "mps")
        self.assertTrue(torch.isfinite(result).all().cpu())


if __name__ == "__main__":
    unittest.main()
