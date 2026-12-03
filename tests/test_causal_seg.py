import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from phase16_cadence_oracle import probability_change_boundaries
from phase16_eval_candidate_tcn import validate_candidate_source
from phase16_train_candidate_tcn import (
    checkpoint_is_eligible,
    derive_candidate_targets,
)
from har.causal_seg import (
    CausalTCN,
    RecordingChunkCandidateDataset,
    RecordingChunkDataset,
    boundary_aware_decode,
    boundary_event_counts,
    duration_bucket_recall,
    endpoint_targets,
    masked_temporal_loss,
    mixed_action_window_mask,
    transition_events,
    typed_transition_targets,
    typed_transition_loss,
    segment_cdf_loss,
    stable_segment_consistency_loss,
    window_context_buckets,
)
from har.stream_reporting import (
    aggregate_stream_predictions,
    binary_calibration_metrics,
    calibration_metrics,
    endpoint_subset_metrics,
    summarize_transition_recovery,
    transition_recovery_events,
)


class CausalSegmentationTests(unittest.TestCase):
    def test_unpadded_recording_head_matches_streaming_with_bias(self):
        torch.manual_seed(17)
        model = CausalTCN(4, input_dim=8, hidden_dim=6, dropout=0.0).eval()
        features = torch.randn(35, 8)
        dataset = RecordingChunkDataset(
            features, torch.zeros(35), torch.zeros(35),
            [{"start": 0, "stop": 35}], pad_recording_start=False,
        )
        with torch.inference_mode():
            stream_logits, _, _ = model.forward_stream(features.unsqueeze(0))
            chunk_logits = []
            for inputs, _, _, mask in dataset:
                logits, _ = model(inputs.unsqueeze(0))
                chunk_logits.append(logits[0, mask])
        torch.testing.assert_close(torch.cat(chunk_logits), stream_logits[0])

    def test_pointwise_stream_carries_no_history(self):
        model = CausalTCN(4, input_dim=8, kernel_size=1, expected_memory_updates=0).eval()
        features = torch.randn(1, 4, 8)
        logits, _, state = model.forward_stream(features[:, :2])
        later, _, next_state = model.forward_stream(features[:, 2:], state)
        self.assertEqual(state.shape, (1, 0, 8))
        self.assertEqual(next_state.shape, state.shape)
        expected, _ = model(features)
        torch.testing.assert_close(torch.cat([logits, later], dim=1), expected)

    def test_dense_tcn_preserves_six_seconds_of_causal_state(self):
        model = CausalTCN(
            num_classes=4,
            input_dim=8,
            hidden_dim=6,
            dropout=0.0,
            dilations=(1, 5, 12),
            expected_memory_updates=36,
        )
        _, _, state = model.forward_stream(torch.randn(1, 40, 8))
        self.assertEqual(model.memory_updates, 36)
        self.assertEqual(state.shape, (1, 36, 8))

    def test_consistency_penalizes_jitter_only_inside_stable_segments(self):
        logits = torch.tensor([[[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]])
        labels = torch.tensor([[0, 0, 0]])
        mask = torch.ones((1, 3), dtype=torch.bool)
        stable = stable_segment_consistency_loss(
            logits, labels, torch.zeros((1, 3)), mask
        )
        boundary = stable_segment_consistency_loss(
            logits, labels, torch.tensor([[0.0, 1.0, 1.0]]), mask
        )
        self.assertGreater(stable.item(), 0.0)
        self.assertEqual(boundary.item(), 0.0)

    def test_probability_change_boundary_is_causal_and_bounded(self):
        probabilities = np.array(
            [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]], dtype=np.float32
        )
        boundaries = probability_change_boundaries(probabilities)
        self.assertEqual(boundaries[0], 0.0)
        self.assertGreater(boundaries[2], boundaries[1])
        self.assertTrue(np.all((boundaries >= 0.0) & (boundaries <= 1.0)))
        uniform = np.full((2, 14), 1.0 / 14, dtype=np.float32)
        self.assertEqual(probability_change_boundaries(uniform)[1], 0.0)
        changed_future = probabilities.copy()
        changed_future[2] = [0.5, 0.5]
        np.testing.assert_array_equal(
            probability_change_boundaries(probabilities)[:2],
            probability_change_boundaries(changed_future)[:2],
        )

    def test_endpoint_targets_straddle_boundary_without_mixed_window_label(self):
        gt = np.array([0] * 20 + [1] * 21, dtype=np.int64)
        labels, boundaries = endpoint_targets(gt, np.array([15, 30]), background_id=2)
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(boundaries.tolist(), [0.0, 1.0])

    def test_endpoint_targets_include_background_transitions_and_validate_grid(self):
        gt = np.array([-1] * 10 + [0] * 10 + [-1] * 11, dtype=np.int64)
        labels, boundaries = endpoint_targets(gt, np.array([5, 15, 30]), background_id=1)
        self.assertEqual(labels.tolist(), [1, 0, 1])
        self.assertEqual(boundaries.tolist(), [0.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            endpoint_targets(gt, np.array([15, 15]), background_id=1)

    def test_typed_transitions_are_independent_within_an_update_interval(self):
        gt = np.array([-1, -1, 0, 0, 1, -1, 2], dtype=np.int64)
        targets = typed_transition_targets(gt, np.array([1, 4, 6]))
        np.testing.assert_array_equal(
            targets,
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ],
        )

    def test_mixed_action_windows_ignore_background_as_a_second_action(self):
        gt = np.array([-1] * 3 + [0] * 3 + [-1] * 2 + [1] * 3)
        result = mixed_action_window_mask(gt, np.array([4, 6, 9]), window=6)
        self.assertEqual(result.tolist(), [False, False, True])

    def test_context_buckets_separate_background_and_multiple_actions(self):
        gt = np.array([-1, -1, 0, 0, -1, 1, 1])
        buckets = window_context_buckets(gt, np.array([1, 3, 4, 6]), window=4)
        self.assertEqual(
            buckets.tolist(),
            ["background_only", "background_plus_action", "background_plus_action", "multiple_action"],
        )

    def test_transition_events_preserve_multiple_changes_in_one_interval(self):
        gt = np.array([-1, 0, 1, -1], dtype=np.int64)
        events = transition_events(gt, np.array([3]))
        self.assertEqual(
            [row["kind"] for row in events],
            ["background_to_action", "action_to_action", "action_to_background"],
        )
        self.assertEqual([row["frame"] for row in events], [1, 2, 3])

    def test_future_embeddings_cannot_change_earlier_outputs(self):
        torch.manual_seed(0)
        model = CausalTCN(num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0)
        model.eval()
        embeddings = torch.randn(1, 40, 8)
        class_before, boundary_before = model(embeddings)
        changed = embeddings.clone()
        changed[:, 21:] = torch.randn_like(changed[:, 21:]) * 100
        class_after, boundary_after = model(changed)
        self.assertTrue(torch.equal(class_before[:, :21], class_after[:, :21]))
        self.assertTrue(torch.equal(boundary_before[:, :21], boundary_after[:, :21]))

    def test_typed_transition_head_is_causal_and_opt_in(self):
        torch.manual_seed(8)
        model = CausalTCN(
            num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0,
            typed_transitions=True,
        )
        embeddings = torch.randn(1, 25, 8)
        outputs = model.forward_with_typed(embeddings)
        self.assertEqual(outputs[2].shape, (1, 25, 3))
        changed = embeddings.clone()
        changed[:, 12:] *= 100
        changed_outputs = model.forward_with_typed(changed)
        self.assertTrue(torch.equal(outputs[2][:, :12], changed_outputs[2][:, :12]))
        with self.assertRaises(ValueError):
            CausalTCN(num_classes=4, input_dim=8, hidden_dim=6).forward_with_typed(embeddings)

    def test_typed_streaming_matches_full_recording(self):
        torch.manual_seed(9)
        model = CausalTCN(
            num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0,
            typed_transitions=True,
        )
        model.eval()
        embeddings = torch.randn(1, 37, 8)
        full = model.forward_with_typed(embeddings)
        parts = [[], [], []]
        state = None
        for start, stop in ((0, 5), (5, 19), (19, 37)):
            current = model.forward_stream_with_typed(embeddings[:, start:stop], state)
            for index in range(3):
                parts[index].append(current[index])
            state = current[3]
        for expected, current_parts in zip(full, parts):
            self.assertTrue(torch.allclose(expected, torch.cat(current_parts, dim=1)))

    def test_carried_state_matches_full_recording(self):
        torch.manual_seed(1)
        model = CausalTCN(num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0)
        model.eval()
        embeddings = torch.randn(1, 53, 8)
        full_class, full_boundary = model(embeddings)
        state = None
        class_parts, boundary_parts = [], []
        for start, stop in ((0, 7), (7, 23), (23, 31), (31, 53)):
            class_part, boundary_part, state = model.forward_stream(
                embeddings[:, start:stop], state
            )
            class_parts.append(class_part)
            boundary_parts.append(boundary_part)
        self.assertTrue(torch.allclose(full_class, torch.cat(class_parts, dim=1)))
        self.assertTrue(
            torch.allclose(full_boundary, torch.cat(boundary_parts, dim=1))
        )
        self.assertEqual(state.shape, (1, 12, 8))

    def test_streamed_hidden_features_match_full_recording_without_logit_drift(self):
        torch.manual_seed(11)
        model = CausalTCN(num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0)
        model.eval()
        embeddings = torch.randn(1, 41, 8)
        full_class, full_boundary, full_features = model.forward_with_features(embeddings)
        state = None
        class_parts, boundary_parts, feature_parts = [], [], []
        for start, stop in ((0, 9), (9, 22), (22, 41)):
            class_part, boundary_part, feature_part, state = (
                model.forward_stream_with_features(embeddings[:, start:stop], state)
            )
            class_parts.append(class_part)
            boundary_parts.append(boundary_part)
            feature_parts.append(feature_part)
        self.assertTrue(torch.allclose(full_class, torch.cat(class_parts, dim=1)))
        self.assertTrue(torch.allclose(full_boundary, torch.cat(boundary_parts, dim=1)))
        self.assertTrue(torch.allclose(full_features, torch.cat(feature_parts, dim=1)))

    def test_real_warmup_chunk_matches_full_recording_body(self):
        torch.manual_seed(2)
        embeddings = torch.randn(60, 8)
        labels = torch.arange(60) % 4
        boundaries = torch.zeros(60)
        dataset = RecordingChunkDataset(
            embeddings,
            labels,
            boundaries,
            [{"recording": "rec", "start": 0, "stop": 60}],
        )
        features, _, _, mask = dataset[1]
        self.assertTrue(torch.equal(features[:12], embeddings[12:24]))
        self.assertEqual(mask.nonzero().flatten().tolist(), list(range(12, 36)))
        model = CausalTCN(num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0)
        model.eval()
        full_class, full_boundary = model(embeddings.unsqueeze(0))
        chunk_class, chunk_boundary = model(features.unsqueeze(0))
        self.assertTrue(torch.allclose(chunk_class[:, 12:], full_class[:, 24:48]))
        self.assertTrue(
            torch.allclose(chunk_boundary[:, 12:], full_boundary[:, 24:48])
        )

    def test_chunk_weights_oversample_transitions_without_dropping_other_chunks(self):
        embeddings = torch.zeros(50, 3)
        labels = torch.zeros(50, dtype=torch.long)
        boundaries = torch.zeros(50)
        boundaries[30] = 1
        dataset = RecordingChunkDataset(
            embeddings,
            labels,
            boundaries,
            [{"recording": "rec", "start": 0, "stop": 50}],
        )
        self.assertEqual(dataset.sample_weights.tolist(), [1.0, 2.0, 1.0])

    def test_masked_temporal_loss_ignores_warmup(self):
        class_logits = torch.zeros(1, 3, 2)
        boundary_logits = torch.zeros(1, 3)
        labels = torch.tensor([[0, 1, 1]])
        boundaries = torch.tensor([[0.0, 1.0, 0.0]])
        mask = torch.tensor([[False, True, True]])
        total, class_loss, boundary_loss = masked_temporal_loss(
            class_logits,
            boundary_logits,
            labels,
            boundaries,
            mask,
            boundary_pos_weight=2.0,
        )
        self.assertAlmostEqual(total.item(), class_loss.item() + boundary_loss.item())
        changed = class_logits.clone()
        changed[0, 0, 0] = 1000
        changed_total, _, _ = masked_temporal_loss(
            changed,
            boundary_logits,
            labels,
            boundaries,
            mask,
            boundary_pos_weight=2.0,
        )
        self.assertEqual(total.item(), changed_total.item())

    def test_candidate_losses_respect_masks_and_segment_interiors(self):
        typed_logits = torch.zeros(1, 4, 3, requires_grad=True)
        typed_targets = torch.zeros(1, 4, 3)
        typed_targets[0, 2, 1] = 1
        mask = torch.tensor([[False, True, True, True]])
        typed_value = typed_transition_loss(
            typed_logits, typed_targets, mask, pos_weights=[1.0, 2.0, 1.0]
        )
        self.assertTrue(torch.isfinite(typed_value))

        labels = torch.tensor([[0, 0, 0, 0, 0]])
        full_mask = torch.ones_like(labels, dtype=torch.bool)
        constant = torch.zeros(1, 5, 2, requires_grad=True)
        self.assertAlmostEqual(segment_cdf_loss(constant, labels, full_mask).item(), 0.0)
        collapsed = constant.detach().clone()
        collapsed[0, 2, 0] = -8.0
        collapsed.requires_grad_()
        value = segment_cdf_loss(collapsed, labels, full_mask)
        self.assertGreater(value.item(), 0.0)
        value.backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())

    def test_candidate_chunk_targets_share_registered_alignment(self):
        embeddings = torch.zeros(30, 3)
        labels = torch.arange(30) % 2
        boundaries = torch.zeros(30)
        typed = torch.zeros(30, 3)
        typed[15, 2] = 1
        weights = torch.ones(30)
        weights[15] = 1.5
        dataset = RecordingChunkCandidateDataset(
            embeddings,
            labels,
            boundaries,
            typed,
            weights,
            [{"recording": "rec", "start": 0, "stop": 30}],
        )
        _, _, _, chunk_typed, chunk_weights, mask = dataset[0]
        self.assertEqual(chunk_typed[27, 2].item(), 1.0)
        self.assertEqual(chunk_weights[27].item(), 1.5)
        self.assertTrue(mask[27])

    def test_short_duration_weighting_does_not_require_a_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stream.npz"
            np.savez_compressed(path, gt=np.zeros(10, dtype=np.int64), ends=np.array([2, 5, 8]))
            sequence = {
                "recording": "rec", "start": 0, "stop": 3,
                "stream": "stream.npz",
                "segments": [{"start": 0, "end": 8, "duration_frames": 9}],
            }
            typed, weights = derive_candidate_targets(tmp, [sequence], 3)
            self.assertFalse(typed.any())
            self.assertEqual(weights.tolist(), [1.5, 1.5, 1.5])

    def test_segment_warmup_checkpoints_are_ineligible(self):
        self.assertFalse(checkpoint_is_eligible(9, 0.02, 10))
        self.assertTrue(checkpoint_is_eligible(10, 0.02, 10))
        self.assertTrue(checkpoint_is_eligible(0, 0.0, 10))

    def test_candidate_evaluator_rejects_embedding_provenance_drift(self):
        config = {"data": "/tmp/data", "embedding_config": {"seed": 0}}
        validate_candidate_source(config, "/tmp/data", {"seed": 0})
        with self.assertRaisesRegex(ValueError, "different embeddings"):
            validate_candidate_source(config, "/tmp/other", {"seed": 0})
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_candidate_source(config, "/tmp/data", {"seed": 1})

    def test_boundary_decoder_uses_persistence_or_immediate_release(self):
        probabilities = np.array(
            [
                [0.9, 0.1],
                [0.2, 0.8],
                [0.2, 0.8],
                [0.9, 0.1],
                [0.9, 0.1],
            ]
        )
        no_release = boundary_aware_decode(probabilities, np.zeros(5))
        self.assertEqual(no_release.tolist(), [0, 0, 1, 1, 0])
        release = boundary_aware_decode(
            probabilities, np.array([0.0, 0.9, 0.0, 0.9, 0.0])
        )
        self.assertEqual(release.tolist(), [0, 1, 1, 0, 0])

    def test_boundary_decoder_refractory_blocks_back_to_back_release(self):
        probabilities = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.05, 0.9, 0.05],
                [0.05, 0.05, 0.9],
            ]
        )
        decoded = boundary_aware_decode(
            probabilities,
            np.array([0.0, 0.9, 0.9]),
            sustain=2,
            refractory_updates=1,
        )
        self.assertEqual(decoded.tolist(), [0, 1, 1])

    def test_boundary_events_match_one_to_one_with_one_update_tolerance(self):
        targets = np.array([0, 0, 1, 0, 0, 1, 0], dtype=np.float32)
        probabilities = np.array([0, 0.8, 0.7, 0, 0, 0, 0.9], dtype=np.float32)
        self.assertEqual(boundary_event_counts(targets, probabilities), (2, 1, 0))

    def test_duration_bucket_recall_uses_sustain_confirmed_detection(self):
        segments = [
            {"class_id": 0, "start": 0, "end": 20, "duration_frames": 21},
            {"class_id": 1, "start": 30, "end": 89, "duration_frames": 60},
            {"class_id": 2, "start": 100, "end": 219, "duration_frames": 120},
        ]
        ends = np.array([5, 10, 15, 35, 50, 65, 105, 120, 135])
        predictions = np.array([0, 0, 1, 1, 1, 0, 2, 0, 2])
        result = duration_bucket_recall(segments, ends, predictions)
        self.assertEqual(result["lt_1s"]["recall"], 1.0)
        self.assertEqual(result["2_to_4s"]["recall"], 1.0)
        self.assertEqual(result["ge_4s"]["recall"], 0.0)

    def test_calibration_and_subset_metrics_are_exact(self):
        probabilities = np.array([[0.8, 0.2], [0.4, 0.6]])
        result = calibration_metrics(probabilities, np.array([0, 1]), bins=2)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["brier"], 0.2)
        binary = binary_calibration_metrics(np.array([0.2, 0.6]), np.array([0, 1]), bins=2)
        self.assertEqual(binary["accuracy"], 1.0)
        subset = endpoint_subset_metrics(
            np.array([0, 1, 1]), np.array([0, 0, 1]), np.array([0, 1, 1]), 2
        )
        self.assertEqual(subset["updates"], 2)
        self.assertEqual(subset["accuracy"], 0.5)

    def test_transition_recovery_stops_at_the_next_true_transition(self):
        gt = np.array([0, 0, 1, 1, 2, 2])
        ends = np.array([0, 2, 4, 5])
        predictions = np.array([0, 0, 1, 2])
        events = transition_recovery_events(
            gt, ends, predictions, background_id=3, fps=1.0, sustain=1
        )
        result = summarize_transition_recovery(events)["action_to_action"]
        self.assertEqual(result["eligible_events"], 2)
        self.assertEqual(result["stable_detections"], 1)
        self.assertEqual(result["latency_sec_median"], 1.0)

    def test_transition_recovery_latency_ends_at_sustain_completion(self):
        events = transition_recovery_events(
            np.array([0, 0, 1, 1, 1]),
            np.array([0, 2, 4]),
            np.array([0, 1, 1]),
            background_id=2,
            fps=1.0,
            sustain=2,
        )
        row = events["action_to_action"][0]
        self.assertTrue(row["detected"])
        self.assertEqual(row["latency_sec"], 2.0)

    def test_transition_recovery_counts_between_update_deployment(self):
        events = transition_recovery_events(
            np.array([0] * 16 + [1] * 30),
            np.array([15, 30, 45]),
            np.array([0, 1, 1]),
            background_id=2,
            fps=30.0,
            sustain=1,
        )
        row = events["action_to_action"][0]
        self.assertAlmostEqual(row["old_state_persistence_sec"], 14 / 30)

    def test_aggregate_excludes_first_interval_from_decoded_transition_f1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = np.array([0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
            ends = np.array([3, 6], dtype=np.int64)
            np.savez(root / "rec.npz", gt=gt, ends=ends)
            sequence = {
                "recording": "rec",
                "start": 0,
                "stop": 2,
                "stream": "rec.npz",
                "segments": [
                    {"class_id": 0, "start": 0, "end": 0, "duration_frames": 1},
                    {"class_id": 1, "start": 1, "end": 6, "duration_frames": 6},
                ],
            }
            _, boundaries = endpoint_targets(gt, ends, background_id=2)
            metrics, rows = aggregate_stream_predictions(
                root,
                [sequence],
                [np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])],
                [np.zeros(2)],
                boundaries,
                num_action_classes=2,
                family_of={},
                background_id=2,
                sustain=1,
            )
            self.assertEqual(metrics["decoded_transition_events"]["action_to_action"]["fn"], 0)
            self.assertIn("f1_counts", rows[0])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_registered_tcn_has_mps_parity_smoke(self):
        torch.manual_seed(3)
        cpu_model = CausalTCN(num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0)
        mps_model = CausalTCN(
            num_classes=4, input_dim=8, hidden_dim=6, dropout=0.0
        ).to("mps")
        mps_model.load_state_dict(cpu_model.state_dict())
        embeddings = torch.randn(2, 20, 8)
        cpu_outputs = cpu_model(embeddings)
        mps_outputs = mps_model(embeddings.to("mps"))
        for cpu, mps in zip(cpu_outputs, mps_outputs):
            self.assertTrue(torch.allclose(cpu, mps.cpu(), atol=1e-4, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
