import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import compare_stream_reports
import ssnet_embed_scales
from har.adaptive_context import (
    AdaptiveContextHead,
    DiscreteScaleContextHead,
    adaptive_fusion_weight,
    action_age_targets,
    cumulative_scale_embeddings,
    crop_context,
    discrete_scale_context_loss,
    fuse_class_probabilities,
    scale_indices_for_age,
    teacher_scale_targets,
    window_history_targets,
)


class AdaptiveContextTests(unittest.TestCase):
    def test_embedding_source_must_be_a_complete_training_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(json.dumps({"epochs": 2}))
            (run / "history.json").write_text(json.dumps([{"epoch": 0}]))
            (run / "best.pt").touch()
            (run / "last.pt").touch()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                ssnet_embed_scales.validate_completed_run(run)
            (run / "history.json").write_text(
                json.dumps([{"epoch": 0}, {"epoch": 1}])
            )
            config = ssnet_embed_scales.validate_completed_run(run)
            self.assertEqual(config["epochs"], 2)

    def test_action_age_resets_on_action_and_background_changes(self):
        gt = np.array([-1, -1, 0, 0, 0, 1, 1, -1, -1])
        ages = action_age_targets(gt, np.array([1, 3, 5, 6, 8]))
        self.assertEqual(ages.tolist(), [2, 2, 1, 2, 2])

    def test_scale_selection_uses_shortest_covering_context(self):
        result = scale_indices_for_age(np.array([1, 15, 16, 30, 31, 100]))
        self.assertEqual(result.tolist(), [0, 0, 1, 1, 2, 2])

    def test_teacher_scale_uses_prior_age_and_boundary_reset(self):
        ages = np.array([10, 25, 40, 5, 20], dtype=np.float32)
        boundaries = np.array([0, 0, 0, 1, 0])
        sequences = [{"start": 0, "stop": 5}]
        targets = teacher_scale_targets(ages, boundaries, sequences)
        self.assertEqual(targets.tolist(), [0, 0, 1, 0, 0])

    def test_crop_context_is_trailing_and_rerooted(self):
        windows = np.zeros((1, 3, 5, 2), dtype=np.float32)
        windows[0, 0, :, 0] = np.arange(5)
        windows[0, 0, :, 1] = np.arange(5) + 10
        cropped = crop_context(windows, 3)
        self.assertEqual(cropped.shape, (1, 3, 3, 2))
        self.assertEqual(cropped[0, 0, :, 0].tolist(), [0, 1, 2])
        self.assertEqual(cropped[0, 0, :, 1].tolist(), [10, 11, 12])

    def test_window_history_uses_state_before_latest_transition(self):
        gt = np.array([-1, -1, 0, 0, 1, 1, 2], dtype=np.int64)
        previous, transitioned, mixed, recent = window_history_targets(
            gt, np.array([1, 4, 6]), background_id=3, num_classes=4, window=5
        )
        self.assertEqual(previous.tolist(), [-100, 0, 1])
        self.assertEqual(transitioned.tolist(), [False, True, True])
        self.assertEqual(mixed.tolist(), [False, True, True])
        np.testing.assert_array_equal(recent[2], [1.0, 1.0, 1.0, 0.0])

    def test_window_history_treats_background_as_a_valid_previous_state(self):
        previous, transitioned, mixed, recent = window_history_targets(
            np.array([-1, -1, 0]),
            np.array([1, 2]),
            background_id=2,
            num_classes=3,
            window=3,
        )
        self.assertEqual(previous.tolist(), [-100, 2])
        self.assertEqual(transitioned.tolist(), [False, True])
        self.assertEqual(mixed.tolist(), [False, False])
        np.testing.assert_array_equal(recent[1], [1.0, 0.0, 0.0])

    def test_cumulative_scale_embeddings_average_all_shorter_scales(self):
        embeddings = torch.tensor([[[1.0], [3.0], [8.0]]])
        result = cumulative_scale_embeddings(embeddings)
        self.assertTrue(torch.allclose(result, torch.tensor([[[1.0], [2.0], [4.0]]])))
        sequence = embeddings.unsqueeze(1).repeat(1, 2, 1, 1)
        self.assertEqual(cumulative_scale_embeddings(sequence).shape, (1, 2, 3, 1))

    def test_discrete_gate_soft_and_hard_selection_are_well_formed(self):
        torch.manual_seed(4)
        model = DiscreteScaleContextHead(2, input_dim=2, hidden_dim=3, dropout=0.0)
        embeddings = torch.randn(1, 2, 3, 2)
        soft = model(embeddings, selection_mode="soft")
        hard = model(embeddings, selection_mode="hard")
        self.assertTrue(torch.allclose(soft[-1].sum(-1), torch.ones(1, 2)))
        self.assertTrue(torch.all((hard[-1] == 0) | (hard[-1] == 1)))
        per_scale = model.all_outputs(embeddings)[0]
        selected = hard[-1].argmax(-1)
        expected = torch.gather(
            per_scale, 2, selected[..., None, None].expand(1, 2, 1, 2)
        ).squeeze(2)
        self.assertTrue(torch.allclose(hard[0], expected))

    def test_discrete_gate_supports_boundary_prior_and_explicit_scales(self):
        model = DiscreteScaleContextHead(2, input_dim=2, hidden_dim=3, dropout=0.0)
        with torch.no_grad():
            model.scale_head.weight.zero_()
            model.scale_head.bias.zero_()
        embeddings = torch.randn(1, 2, 3, 2)
        prior = torch.tensor([[1.0, 0.0]])
        hard = model(
            embeddings,
            selection_mode="hard",
            boundary_prior=prior,
            boundary_prior_strength=5.0,
        )
        self.assertEqual(hard[-1].argmax(-1).tolist(), [[0, 0]])
        scales = torch.tensor([[2, 1]])
        teacher = model(embeddings, selection_mode="teacher", scale_indices=scales)
        fixed = model(embeddings, selection_mode="fixed", scale_indices=scales)
        self.assertTrue(torch.equal(teacher[-1], fixed[-1]))
        self.assertEqual(teacher[-1].argmax(-1).tolist(), scales.tolist())

    def test_previous_loss_is_finite_when_batch_has_no_transition(self):
        values = discrete_scale_context_loss(
            torch.zeros(2, 3),
            torch.zeros(2),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.tensor([0, 1]),
            torch.tensor([0.0, 1.0]),
            torch.tensor([0, 1]),
            torch.tensor([-100, -100]),
            boundary_pos_weight=1.0,
        )
        self.assertTrue(torch.isfinite(values[0]))
        self.assertEqual(values[-1].item(), 0.0)

    def test_probability_fusion_is_convex_and_shape_checked(self):
        adaptive = torch.tensor([[0.8, 0.2]])
        temporal = torch.tensor([[0.4, 0.6]])
        fused = fuse_class_probabilities(adaptive, temporal)
        self.assertTrue(torch.allclose(fused, torch.tensor([[0.6, 0.4]])))
        with self.assertRaises(ValueError):
            fuse_class_probabilities(adaptive, temporal[:, :1])
        with self.assertRaises(ValueError):
            fuse_class_probabilities(adaptive, temporal, temporal_weight=1.1)
        sequence_adaptive = adaptive.repeat(2, 1).unsqueeze(0)
        sequence_temporal = temporal.repeat(2, 1).unsqueeze(0)
        dynamic = fuse_class_probabilities(
            sequence_adaptive,
            sequence_temporal,
            temporal_weight=torch.tensor([[0.0, 1.0]]),
        )
        self.assertTrue(torch.equal(dynamic[:, 0], sequence_adaptive[:, 0]))
        self.assertTrue(torch.equal(dynamic[:, 1], sequence_temporal[:, 1]))
        with self.assertRaises(ValueError):
            fuse_class_probabilities(
                sequence_adaptive,
                sequence_temporal,
                temporal_weight=torch.tensor([0.5]),
            )

    def test_adaptive_fusion_weight_requires_young_age_and_boundary(self):
        ages = torch.tensor([[1.0, 23.0, 45.0]])
        boundary = torch.tensor([[1.0, 0.5, 1.0]])
        age_only = adaptive_fusion_weight(ages, max_age=45)
        self.assertTrue(torch.allclose(age_only, torch.tensor([[1.0, 0.5, 0.0]])))
        gated = adaptive_fusion_weight(ages, max_age=45, boundary_probabilities=boundary)
        self.assertTrue(torch.allclose(gated, torch.tensor([[1.0, 0.25, 0.0]])))
        with self.assertRaises(ValueError):
            adaptive_fusion_weight(ages, max_age=45, boundary_probabilities=boundary[:, :2])

    def test_boundary_resets_predicted_stream_to_shortest_scale(self):
        model = AdaptiveContextHead(3, input_dim=4, hidden_dim=2, dropout=0.0)
        with torch.no_grad():
            model.age_head.weight.zero_()
            model.age_head.bias.fill_(100.0)
            model.boundary_head.weight.zero_()
            model.boundary_head.bias.fill_(-100.0)
        embeddings = torch.randn(1, 3, 3, 4)
        _, _, _, scales = model.predict_sequence(embeddings)
        self.assertEqual(scales.tolist(), [[0, 2, 2]])
        with torch.no_grad():
            model.boundary_head.bias.fill_(100.0)
        _, _, _, reset_scales = model.predict_sequence(embeddings)
        self.assertEqual(reset_scales.tolist(), [[0, 0, 0]])

    def test_external_reset_probabilities_override_internal_boundary(self):
        model = AdaptiveContextHead(2, input_dim=2, hidden_dim=2, dropout=0.0)
        with torch.no_grad():
            model.age_head.weight.zero_()
            model.age_head.bias.fill_(100.0)
            model.boundary_head.weight.zero_()
            model.boundary_head.bias.fill_(-100.0)
        embeddings = torch.randn(1, 3, 3, 2)
        reset = torch.tensor([[0.0, 1.0, 0.0]])
        _, _, _, scales = model.predict_sequence(
            embeddings, reset_probabilities=reset
        )
        self.assertEqual(scales.tolist(), [[0, 0, 2]])

    def test_comparison_ranks_f1_50_and_checks_protocol(self):
        def report(path, f1):
            path.write_text(
                json.dumps(
                    {
                        "dataset": "inhard",
                        "split": "xsubject",
                        "stride": 15,
                        "recordings": 9,
                        "metrics": [
                            {
                                "threshold": 0.0,
                                "f1_50": f1,
                                "frame_macro_f1": 0.3,
                                "edit_score": 50.0,
                                "frame_accuracy": 0.5,
                                "bg_fp_rate": 0.2,
                                "latency_sec_median": 1.0,
                            }
                        ],
                    }
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.json", Path(tmp) / "b.json"
            report(first, 0.2)
            report(second, 0.4)
            rows = [
                compare_stream_reports.load_report("a", first),
                compare_stream_reports.load_report("b", second),
            ]
            result = compare_stream_reports.compare(rows, "a")
            self.assertEqual(result["ranking"], ["b", "a"])
            self.assertAlmostEqual(result["rows"][1]["deltas_vs_baseline"]["f1_50"], 0.2)

    def test_comparison_group_averages_seed_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for seed, f1 in enumerate((0.2, 0.4)):
                path = Path(tmp) / f"seed{seed}.json"
                path.write_text(
                    json.dumps(
                        {
                            "dataset": "inhard",
                            "split": "xsubject",
                            "stride": 15,
                            "recordings": 9,
                            "metrics": [
                                {
                                    "threshold": 0.0,
                                    "f1_50": f1,
                                    "frame_macro_f1": 0.3,
                                    "edit_score": 50.0,
                                    "frame_accuracy": 0.5,
                                }
                            ],
                        }
                    )
                )
                paths.append(path)
            row = compare_stream_reports.load_group("mean", paths)
            self.assertEqual(row["seed_count"], 2)
            self.assertAlmostEqual(row["metrics"]["f1_50"], 0.3)


if __name__ == "__main__":
    unittest.main()
