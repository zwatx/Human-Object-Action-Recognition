import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import check_phase18_rgb_gate
import phase18_eval_temporal_rgb
import phase18_train_temporal_rgb
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.stream_audit import sha256_file


class Phase18ContextTests(unittest.TestCase):
    def setUp(self):
        self.sequences = (
            {"recording": "P01_R01", "start": 0, "stop": 16},
            {"recording": "P03_R01", "start": 16, "stop": 24},
        )

    def test_ordered_context_is_causal_right_aligned_and_resets(self):
        indices = phase18_train_temporal_rgb.endpoint_context_indices(
            self.sequences, 24
        )
        self.assertEqual(indices[0, -1], 0)
        self.assertTrue(np.all(indices[0, :-1] == -1))
        np.testing.assert_array_equal(indices[15], np.arange(3, 16))
        self.assertEqual(indices[16, -1], 16)
        self.assertTrue(np.all(indices[16, :-1] == -1))
        for current in range(24):
            used = indices[current][indices[current] >= 0]
            self.assertEqual(used[-1], current)
            self.assertTrue(np.all(used[:-1] < current))

    def test_endpoint_preserving_shuffle_is_deterministic_and_only_permutes_history(self):
        ordered = phase18_train_temporal_rgb.endpoint_context_indices(
            self.sequences, 24
        )
        first = phase18_train_temporal_rgb.endpoint_context_indices(
            self.sequences, 24, shuffle_history=True, seed=4
        )
        second = phase18_train_temporal_rgb.endpoint_context_indices(
            self.sequences, 24, shuffle_history=True, seed=4
        )
        np.testing.assert_array_equal(first, second)
        for current in range(24):
            ordered_used = ordered[current][ordered[current] >= 0]
            shuffled_used = first[current][first[current] >= 0]
            self.assertEqual(shuffled_used[-1], current)
            np.testing.assert_array_equal(
                np.sort(shuffled_used[:-1]), np.sort(ordered_used[:-1])
            )

    def test_normalization_uses_only_fit_rows_and_keeps_flags_binary(self):
        features = np.array(
            [[1.0, 1.0, 0.0], [3.0, 1.0, 1.0], [100.0, 1.0, 1.0]],
            dtype=np.float32,
        )
        normalized, mean, std = phase18_train_temporal_rgb.normalize_from_fit(
            features, np.array([0, 1]), binary_tail=1
        )
        np.testing.assert_array_equal(mean, [2.0, 1.0, 0.0])
        np.testing.assert_array_equal(std, [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(normalized[:, -1], features[:, -1])
        self.assertEqual(normalized[2, 0], 98.0)

    def test_context_model_consumes_matching_thirteen_update_windows(self):
        model = phase18_train_temporal_rgb.ContextRGB(5, 14, hidden_dim=8)
        classes, boundaries = model(torch.zeros(2, 13, 5))
        self.assertEqual(classes.shape, (2, 14))
        self.assertEqual(boundaries.shape, (2,))


class Phase18FusionTests(unittest.TestCase):
    def test_weight_selection_and_missing_fallback_are_deterministic(self):
        skeleton = np.array([[0.8, 0.2], [0.8, 0.2]], dtype=np.float32)
        rgb = np.array([[0.1, 0.9], [0.1, 0.9]], dtype=np.float32)
        labels = np.array([1, 1])
        weight, _ = phase18_train_temporal_rgb.select_fusion_weight(
            skeleton, rgb, labels, np.array([True, True]), grid_size=11
        )
        self.assertEqual(weight, 1.0)
        fused = phase18_train_temporal_rgb.calibrated_fusion(
            skeleton, rgb, np.array([False, True]), weight
        )
        self.assertTrue(np.array_equal(fused[0], skeleton[0]))
        np.testing.assert_allclose(fused[1], rgb[1], rtol=1e-6, atol=1e-7)

    def test_class_fusion_preserves_every_skeleton_boundary_bit_exact(self):
        skeleton = np.array([[0.6, 0.4], [0.4, 0.6]], dtype=np.float32)
        rgb = skeleton[:, ::-1].copy()
        boundary = np.array([0.1234567, 0.7654321], dtype=np.float32)
        classes, fused_boundary = phase18_eval_temporal_rgb.class_only_fusion(
            skeleton, rgb, boundary, np.array([True, False]), 0.5
        )
        self.assertTrue(np.array_equal(fused_boundary, boundary))
        self.assertTrue(np.array_equal(classes[1], skeleton[1]))

    def test_recording_mismatch_rotates_donors_and_preserves_shape(self):
        sequences = phase18_eval_temporal_rgb.localize_sequences(
            [
                {"recording": "P15_R01", "start": 10, "stop": 12},
                {"recording": "P16_R01", "start": 20, "stop": 23},
            ]
        )
        values = np.arange(10, dtype=np.float32).reshape(5, 2)
        result, availability, mapping = phase18_eval_temporal_rgb.recording_mismatch(
            values, np.ones(5, dtype=bool), sequences
        )
        self.assertEqual(result.shape, values.shape)
        self.assertTrue(availability.all())
        self.assertEqual(
            mapping,
            [
                {"target": "P15_R01", "donor": "P16_R01"},
                {"target": "P16_R01", "donor": "P15_R01"},
            ],
        )
        self.assertFalse(np.array_equal(result, values))


class Phase18ProtocolTests(unittest.TestCase):
    def _cache(self, root):
        train_subjects = [
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        ]
        train = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(train_subjects)
        ]
        val = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        index = {"splits": {"train": train, "val": val}}
        index_path = root / "sequence_index.json"
        index_path.write_text(json.dumps(index))
        rows = len(train)
        np.savez(
            root / "train.npz",
            artifact_version=np.int64(1),
            skeleton_logits=np.zeros((rows, 14), dtype=np.float32),
            boundary_logits=np.zeros(rows, dtype=np.float32),
            rgb_features=np.zeros((rows, 3), dtype=np.float32),
            availability=np.ones(rows, dtype=bool),
            fresh_detection=np.ones(rows, dtype=bool),
            y=np.zeros(rows, dtype=np.int64),
            boundary=np.zeros(rows, dtype=np.float32),
        )
        config = {
            "protocol": protocol_contract(index),
            "final_split_cached": False,
            "protected_final_arrays_opened": False,
            "sequence_index_sha256": sha256_file(index_path),
            "train_cache_sha256": sha256_file(root / "train.npz"),
            "rgb_dim": 3,
        }
        (root / "fusion_config.json").write_text(json.dumps(config))
        return config

    def test_cache_loader_rejects_any_final_array_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = self._cache(root)
            phase18_train_temporal_rgb.load_cache(root)
            config["protected_final_arrays_opened"] = True
            (root / "fusion_config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "clean development"):
                phase18_train_temporal_rgb.load_cache(root)


class Phase18GateTests(unittest.TestCase):
    def _row(self, f1, mixed=0.5, macro=0.5, edit=80.0, bg=0.2):
        return {
            "f1_50": f1,
            "mixed_accuracy": mixed,
            "frame_macro_f1": macro,
            "edit_score": edit,
            "bg_fp_rate": bg,
            "per_recording_f1_50": {
                "P15_R01": f1,
                "P15_R02": f1,
                "P16_R01": f1,
                "P16_R02": f1,
            },
        }

    def _training_fixture(self, root):
        subjects = [
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        ]
        sequences = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(subjects)
        ]
        index = {
            "splits": {
                "train": sequences,
                "val": [
                    {
                        "recording": f"{subject}_R01",
                        "start": i,
                        "stop": i + 1,
                    }
                    for i, subject in enumerate(sorted(FINAL_SUBJECTS))
                ],
            }
        }
        rows = len(sequences)
        arrays = {
            "skeleton_logits": np.zeros((rows, 14), dtype=np.float32),
            "rgb_features": np.arange(rows * 3, dtype=np.float32).reshape(rows, 3),
            "availability": np.ones(rows, dtype=bool),
            "fresh_detection": np.ones(rows, dtype=bool),
            "y": np.zeros(rows, dtype=np.int64),
            "boundary": np.zeros(rows, dtype=np.float32),
        }
        partitions = phase18_train_temporal_rgb.protocol_partitions(index)
        features, contexts, mean, std = phase18_train_temporal_rgb.build_variant_features(
            "stateless",
            arrays["rgb_features"],
            sequences,
            arrays["availability"],
            arrays["fresh_detection"],
            partitions["fit"]["indices"],
            0,
        )
        self.assertIsNone(contexts)
        normalization_path = root / "normalization.npz"
        np.savez_compressed(normalization_path, mean=mean, std=std)
        torch.manual_seed(0)
        model = phase18_train_temporal_rgb.StatelessRGB(features.shape[1], 14)
        model.eval()
        checkpoint_path = root / "best.pt"
        torch.save(model.state_dict(), checkpoint_path)
        with torch.no_grad():
            logits, boundaries = model(torch.from_numpy(features))
        selection = partitions["selection"]["indices"]
        calibration = partitions["calibration"]["indices"]
        labels = torch.from_numpy(arrays["y"][selection]).long()
        selection_loss = float(torch.nn.functional.cross_entropy(logits[selection], labels))
        selection_accuracy = float((logits[selection].argmax(1) == labels).float().mean())
        history = []
        for epoch in range(60):
            class_loss = selection_loss if epoch == 0 else selection_loss + 1.0 + epoch
            history.append(
                {
                    "epoch": epoch,
                    "fit_loss": 2.0,
                    "fit_class_loss": 1.0,
                    "fit_boundary_loss": 1.0,
                    "fit_accuracy": 0.5,
                    "selection_loss": class_loss + 1.0,
                    "selection_class_loss": class_loss,
                    "selection_boundary_loss": 1.0,
                    "selection_accuracy": selection_accuracy,
                    "seconds": 0.1,
                }
            )
        (root / "history.json").write_text(json.dumps(history))
        prediction_path = root / "train_predictions.npz"
        temperature = phase18_train_temporal_rgb.fit_temperature(
            logits[calibration],
            torch.from_numpy(arrays["y"][calibration]).long(),
        )
        rgb_probabilities = torch.softmax(logits / temperature, dim=1).numpy()
        skeleton_probabilities = torch.softmax(
            torch.from_numpy(arrays["skeleton_logits"]), dim=1
        ).numpy()
        fusion_weight, fusion_nll = phase18_train_temporal_rgb.select_fusion_weight(
            skeleton_probabilities[calibration],
            rgb_probabilities[calibration],
            arrays["y"][calibration],
            arrays["availability"][calibration],
        )
        np.savez_compressed(
            prediction_path,
            rgb_class_probabilities=rgb_probabilities,
            rgb_boundary_probabilities=torch.sigmoid(boundaries).numpy(),
        )
        config = {
            "variant": "stateless",
            "seed": 0,
            "epochs": 60,
            "batch_size": 4,
            "feature_dim": features.shape[1],
            "context_updates": None,
            "checkpoint_metric": "P15/P16 RGB class cross-entropy",
            "normalization_fit_subjects": sorted(partitions["fit"]["subjects"]),
            "checkpoint_subjects": sorted(partitions["selection"]["subjects"]),
            "calibration_subjects": sorted(partitions["calibration"]["subjects"]),
            "rgb_temperature": temperature,
            "fusion_weight": fusion_weight,
            "fusion_calibration_nll": fusion_nll,
            "best_checkpoint_sha256": sha256_file(checkpoint_path),
            "normalization_sha256": sha256_file(normalization_path),
            "prediction_artifact": {
                "path": prediction_path.name,
                "sha256": sha256_file(prediction_path),
                "updates": rows,
            },
        }
        return config, index, arrays, prediction_path

    def _verify_training_fixture(self, root, config, index, arrays, predictions):
        with mock.patch.object(
            check_phase18_rgb_gate, "get_device", return_value=torch.device("cpu")
        ):
            return check_phase18_rgb_gate._verify_training_run(
                root, config, index, arrays, predictions
            )

    def test_training_provenance_rejects_corrupt_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            self._verify_training_fixture(root, config, index, arrays, predictions)
            (root / "best.pt").write_bytes(b"corrupt")
            config["best_checkpoint_sha256"] = sha256_file(root / "best.pt")
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "best.pt is invalid"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_training_provenance_rejects_loadable_nonbest_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            torch.manual_seed(9)
            alternate = phase18_train_temporal_rgb.StatelessRGB(3, 14)
            torch.save(alternate.state_dict(), root / "best.pt")
            config["best_checkpoint_sha256"] = sha256_file(root / "best.pt")
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError,
                "best.pt does not match the best selection epoch",
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_training_provenance_rejects_renormalized_fit_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            normalization = root / "normalization.npz"
            with np.load(normalization, allow_pickle=False) as values:
                mean, std = np.asarray(values["mean"]), np.asarray(values["std"])
            np.savez_compressed(normalization, mean=mean + 1.0, std=std)
            config["normalization_sha256"] = sha256_file(normalization)
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "normalized input contract"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_training_provenance_rejects_history_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            history = json.loads((root / "history.json").read_text())
            history[1]["epoch"] = 0
            (root / "history.json").write_text(json.dumps(history))
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "history epochs"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_training_provenance_rejects_predictions_unrelated_to_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            rows = config["prediction_artifact"]["updates"]
            np.savez_compressed(
                predictions,
                rgb_class_probabilities=np.full((rows, 14), 1 / 14, dtype=np.float32),
                rgb_boundary_probabilities=np.zeros(rows, dtype=np.float32),
            )
            config["prediction_artifact"]["sha256"] = sha256_file(predictions)
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "do not reproduce"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_training_provenance_rejects_calibration_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config, index, arrays, predictions = self._training_fixture(root)
            config["rgb_temperature"] *= 1.5
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "calibration does not reproduce"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)
            config, index, arrays, predictions = self._training_fixture(root)
            config["fusion_weight"] = 1.0 - config["fusion_weight"]
            config["fusion_calibration_nll"] += 0.1
            with self.assertRaisesRegex(
                check_phase18_rgb_gate.GateError, "calibration does not reproduce"
            ):
                self._verify_training_fixture(root, config, index, arrays, predictions)

    def test_run_provenance_rejects_final_use_and_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache, run, source = root / "cache", root / "run", root / "source"
            for path in (cache, run, source):
                path.mkdir()
            (cache / "train.npz").write_bytes(b"cache")
            (cache / "sequence_index.json").write_text("{}")
            rgb_path = run / "train_predictions.npz"
            rgb_path.write_bytes(b"predictions")
            protocol = {"protocol_id": "inhard_subject_dev_v1"}
            cache_config = {
                "source_data": str(source),
                "source_temporal_checkpoint": str(source / "best.pt"),
            }
            (source / "best.pt").write_bytes(b"skeleton")
            cache_config["source_temporal_checkpoint_sha256"] = sha256_file(
                source / "best.pt"
            )
            prediction_hash = sha256_file(rgb_path)
            run_config = {
                "data": str(cache),
                "protocol": protocol,
                "final_used_for_training_calibration_or_selection": False,
                "cache_artifact_sha256": sha256_file(cache / "train.npz"),
                "sequence_index_sha256": sha256_file(
                    cache / "sequence_index.json"
                ),
                "prediction_artifact": {"sha256": prediction_hash},
            }
            report = {
                "run": str(run),
                "fusion_data": str(cache),
                "data": str(source),
                "protocol": protocol,
                "provenance": {
                    "sequence_index": {
                        "path": str(cache / "sequence_index.json"),
                        "sha256": sha256_file(cache / "sequence_index.json"),
                    },
                    "cache_artifact_sha256": sha256_file(cache / "train.npz"),
                    "run_prediction_sha256": prediction_hash,
                    "source_temporal_checkpoint_sha256": cache_config[
                        "source_temporal_checkpoint_sha256"
                    ],
                },
            }
            check_phase18_rgb_gate._validate_run_provenance(
                report,
                run_config,
                cache_config,
                cache,
                run,
                rgb_path,
                protocol,
            )
            run_config["final_used_for_training_calibration_or_selection"] = True
            with self.assertRaises(check_phase18_rgb_gate.GateError):
                check_phase18_rgb_gate._validate_run_provenance(
                    report,
                    run_config,
                    cache_config,
                    cache,
                    run,
                    rgb_path,
                    protocol,
                )
            run_config["final_used_for_training_calibration_or_selection"] = False
            run_config["cache_artifact_sha256"] = "stale"
            with self.assertRaises(check_phase18_rgb_gate.GateError):
                check_phase18_rgb_gate._validate_run_provenance(
                    report,
                    run_config,
                    cache_config,
                    cache,
                    run,
                    rgb_path,
                    protocol,
                )
            run_config["cache_artifact_sha256"] = sha256_file(cache / "train.npz")
            (source / "best.pt").write_bytes(b"changed")
            with self.assertRaises(check_phase18_rgb_gate.GateError):
                check_phase18_rgb_gate._validate_run_provenance(
                    report,
                    run_config,
                    cache_config,
                    cache,
                    run,
                    rgb_path,
                    protocol,
                )

    def test_registered_seed_zero_gate_passes_only_all_accuracy_and_guardrails(self):
        evidence = {}
        for variant, mode in check_phase18_rgb_gate.REQUIRED:
            evidence[(0, variant, mode)] = self._row(0.50)
        evidence[(0, "stateless", "rgb")] = self._row(0.50)
        evidence[(0, "stateless", "fused")] = self._row(0.505)
        evidence[(0, "ordered_raw", "skeleton")] = self._row(0.50)
        evidence[(0, "ordered_raw", "rgb")] = self._row(0.515, mixed=0.53)
        evidence[(0, "ordered_raw", "fused")] = self._row(0.515)
        evidence[(0, "endpoint_preserving_history_shuffle", "rgb")] = self._row(
            0.509, mixed=0.50
        )
        result = check_phase18_rgb_gate.evaluate_gate(evidence)
        self.assertTrue(result["passes"])
        evidence[(0, "ordered_raw", "fused")] = self._row(0.515, edit=78.9)
        result = check_phase18_rgb_gate.evaluate_gate(evidence)
        self.assertFalse(result["passes"])
        self.assertFalse(result["checks"]["edit_regression_at_most_1_0"])


if __name__ == "__main__":
    unittest.main()
