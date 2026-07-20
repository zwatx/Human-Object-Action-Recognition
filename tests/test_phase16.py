import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import check_phase16_gate
import check_phase18_c0
import phase16_cache_fusion
import phase16_embed_updates
import phase16_eval_tcn
import phase16_prepare
import phase16_train_candidate_tcn
import phase16_train_tcn
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
    protocol_contract,
)
from har.causal_seg import CausalTCN


class Phase16ScriptTests(unittest.TestCase):
    def test_clean_embedding_accepts_calibration_checkpoint_only(self):
        index = {
            "splits": {
                "train": [],
                "val": [],
            }
        }
        cursor = 0
        subjects = (
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        )
        for subject in subjects:
            index["splits"]["train"].append(
                {"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 1}
            )
            cursor += 1
        cursor = 0
        for subject in sorted(FINAL_SUBJECTS):
            index["splits"]["val"].append(
                {"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 1}
            )
            cursor += 1
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(
                json.dumps({"protocol": clean_protocol_contract(index)})
            )
            phase16_train_tcn.validate_development_embedding(
                {"source_run": str(run)}, clean=True
            )

    def test_c0_gate_rejects_protected_final_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embeddings = root / "embeddings"
            temporal = root / "temporal"
            selection = root / "selection"
            rgb = root / "rgb"
            for path in (embeddings, temporal, selection, rgb):
                path.mkdir()
            train_subjects = (
                *sorted(FIT_SUBJECTS),
                *sorted(CALIBRATION_SUBJECTS),
                *sorted(SELECTION_SUBJECTS),
            )
            train_sequences = [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                    "stream": f"streams/{subject}_R01.npz",
                }
                for index, subject in enumerate(train_subjects)
            ]
            final_sequences = [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                    "stream": f"streams/{subject}_R01.npz",
                }
                for index, subject in enumerate(sorted(FINAL_SUBJECTS))
            ]
            sequence_index = {
                "splits": {"train": train_sequences, "val": final_sequences}
            }
            protocol = protocol_contract(sequence_index)
            sequence_index_path = embeddings / "sequence_index.json"
            sequence_index_path.write_text(json.dumps(sequence_index))
            (rgb / "sequence_index.json").write_bytes(sequence_index_path.read_bytes())
            sequence_hash = check_phase18_c0.sha256(sequence_index_path)
            source_data = root / "source_data"
            source_run = root / "source_run"
            source_data.mkdir()
            source_run.mkdir()
            (source_data / "sequence_index.json").write_bytes(
                sequence_index_path.read_bytes()
            )
            (source_run / "best.pt").write_bytes(b"source checkpoint")
            source_config = {
                "data": str(source_data),
                "epochs": 1,
                "parameter_count": 1,
                "spatial_operator": "stgcn",
                "protocol": protocol,
            }
            (source_run / "config.json").write_text(json.dumps(source_config))
            (source_run / "history.json").write_text(
                json.dumps([{"epoch": 0, "val_acc": 0.5}])
            )
            embedding_config = {
                "artifact_version": 1,
                "source_data": str(source_data),
                "source_run": str(source_run),
                "source_checkpoint": str(source_run / "best.pt"),
                "source_checkpoint_sha256": check_phase18_c0.sha256(
                    source_run / "best.pt"
                ),
                "source_config_sha256": check_phase18_c0.sha256(
                    source_run / "config.json"
                ),
                "source_model_parameter_count": 1,
                "spatial_operator": "stgcn",
                "protocol": protocol,
                "final_split_cached": False,
                "sequence_index_sha256": sequence_hash,
            }
            (embeddings / "embedding_config.json").write_text(
                json.dumps(embedding_config)
            )
            rows = len(train_sequences)
            labels = np.arange(rows, dtype=np.int64) % 14
            boundaries = (np.arange(rows) % 2).astype(np.float32)
            np.savez(
                embeddings / "train.npz",
                artifact_version=np.int64(1),
                embeddings=np.zeros((rows, 256), dtype=np.float32),
                y=labels,
                boundary=boundaries,
            )
            temporal_model = CausalTCN(
                num_classes=14,
                input_dim=256,
                hidden_dim=128,
                dropout=0.2,
                dilations=(1, 2, 3),
                kernel_size=3,
            )
            for parameter in temporal_model.parameters():
                parameter.data.zero_()
            torch.save(temporal_model.state_dict(), temporal / "best.pt")
            temporal_hash = check_phase18_c0.sha256(temporal / "best.pt")
            (temporal / "history.json").write_text(
                json.dumps([{"epoch": 0, "val": {"loss": 1.0}}])
            )
            (temporal / "config.json").write_text(
                json.dumps(
                    {
                        "data": str(embeddings),
                        "embedding_config": embedding_config,
                        "embedding_artifact_sha256": check_phase18_c0.sha256(
                            embeddings / "train.npz"
                        ),
                        "sequence_index_sha256": sequence_hash,
                        "protocol": protocol,
                        "epochs": 1,
                        "num_classes": 14,
                        "input_dim": 256,
                        "hidden_dim": 128,
                        "dropout": 0.2,
                        "dilations": [1, 2, 3],
                        "kernel_size": 3,
                    }
                )
            )
            selection_sequences = [
                row
                for row in train_sequences
                if row["recording"][:3] in SELECTION_SUBJECTS
            ]
            source_starts = np.asarray(
                [row["start"] for row in selection_sequences], dtype=np.int64
            )
            source_stops = np.asarray(
                [row["stop"] for row in selection_sequences], dtype=np.int64
            )
            target_labels = labels[source_starts]
            target_boundaries = boundaries[source_starts]
            probabilities = np.full(
                (len(target_labels), 14), 1.0 / 14.0, dtype=np.float32
            )
            skeleton_boundaries = np.full(
                len(target_labels), 0.5, dtype=np.float32
            )
            np.savez(
                selection / "stream_predictions.npz",
                artifact_version=np.int64(1),
                class_probabilities=probabilities,
                boundary_probabilities=skeleton_boundaries,
                decoded_class_ids=np.zeros(len(target_labels), dtype=np.int64),
                target_class_ids=target_labels,
                boundary_targets=target_boundaries,
                sequence_starts=np.arange(len(selection_sequences), dtype=np.int64),
                sequence_stops=np.arange(1, len(selection_sequences) + 1, dtype=np.int64),
                source_sequence_starts=source_starts,
                source_sequence_stops=source_stops,
                sequence_recordings=np.asarray(
                    [row["recording"] for row in selection_sequences], dtype="U"
                ),
                background_id=np.int64(13),
            )
            prediction_hash = check_phase18_c0.sha256(
                selection / "stream_predictions.npz"
            )
            (selection / "stream_report.json").write_text(
                json.dumps(
                    {
                        "split": "train_subject_selection",
                        "run": str(temporal),
                        "embedding_data": str(embeddings),
                        "protocol": protocol,
                        "temporal_checkpoint_sha256": temporal_hash,
                        "prediction_artifact": {
                            "path": "stream_predictions.npz",
                            "sha256": prediction_hash,
                            "updates": len(selection_sequences),
                        },
                    }
                )
            )
            np.savez(
                rgb / "train.npz",
                skeleton_logits=np.zeros((rows, 14), dtype=np.float32),
                boundary_logits=np.zeros(rows, dtype=np.float32),
                rgb_features=np.zeros((rows, 768), dtype=np.float32),
                availability=np.ones(rows, dtype=bool),
                fresh_detection=np.ones(rows, dtype=bool),
                y=labels,
                boundary=boundaries,
            )
            rgb_stream = root / "rgb_stream"
            rgb_stream.mkdir()
            rgb_hashes = {}
            for row in train_sequences:
                path = rgb_stream / f"{row['recording']}.npz"
                np.savez(path, value=np.array([row["start"]]))
                rgb_hashes[row["recording"]] = check_phase18_c0.sha256(path)
            fusion_config = {
                "source_temporal_run": str(temporal),
                "source_embedding_data": str(embeddings),
                "source_temporal_checkpoint_sha256": temporal_hash,
                "rgb_dim": 768,
                "protocol": protocol,
                "sequence_index_sha256": sequence_hash,
                "final_split_cached": False,
                "protected_final_arrays_opened": False,
                "rgb_stream": str(rgb_stream),
                "rgb_recordings": [row["recording"] for row in train_sequences],
                "rgb_artifact_sha256_by_recording": rgb_hashes,
                "train_cache_sha256": check_phase18_c0.sha256(rgb / "train.npz"),
            }
            (rgb / "fusion_config.json").write_text(json.dumps(fusion_config))
            result = check_phase18_c0.check_c0(
                embeddings, temporal, selection, rgb
            )
            self.assertTrue(result["passes"])

            embedding_train_path = embeddings / "train.npz"
            embedding_train_bytes = embedding_train_path.read_bytes()
            embedding_train_path.write_bytes(embedding_train_bytes + b"tamper")
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "embedding artifact hash drifted"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            embedding_train_path.write_bytes(embedding_train_bytes)

            source_checkpoint_path = source_run / "best.pt"
            source_checkpoint_bytes = source_checkpoint_path.read_bytes()
            source_checkpoint_path.write_bytes(source_checkpoint_bytes + b"tamper")
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError,
                "source encoder checkpoint hash drifted",
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            source_checkpoint_path.write_bytes(source_checkpoint_bytes)

            source_config_path = source_run / "config.json"
            source_config_bytes = source_config_path.read_bytes()
            source_config_path.write_text(json.dumps({**source_config, "seed": 9}))
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "source encoder config hash drifted"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            source_config_path.write_bytes(source_config_bytes)

            source_history_path = source_run / "history.json"
            source_history_bytes = source_history_path.read_bytes()
            source_history_path.write_text("[]")
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "source encoder run is incomplete"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            source_history_path.write_bytes(source_history_bytes)

            embedding_config_path = embeddings / "embedding_config.json"
            embedding_config_bytes = embedding_config_path.read_bytes()
            embedding_config_path.write_text(
                json.dumps({**embedding_config, "final_split_cached": True})
            )
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "protected-final access"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            embedding_config_path.write_bytes(embedding_config_bytes)

            rgb_train_path = rgb / "train.npz"
            rgb_train_bytes = rgb_train_path.read_bytes()
            with np.load(rgb_train_path, allow_pickle=False) as values:
                tampered_rgb = {name: np.asarray(values[name]) for name in values.files}
            tampered_rgb["skeleton_logits"] = tampered_rgb[
                "skeleton_logits"
            ].copy()
            tampered_rgb["skeleton_logits"][0, 0] = 1.0
            np.savez(rgb_train_path, **tampered_rgb)
            fusion_config_path = rgb / "fusion_config.json"
            fusion_config_bytes = fusion_config_path.read_bytes()
            fusion_config["train_cache_sha256"] = check_phase18_c0.sha256(
                rgb_train_path
            )
            fusion_config_path.write_text(json.dumps(fusion_config))
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError,
                "does not reproduce the temporal checkpoint",
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            rgb_train_path.write_bytes(rgb_train_bytes)
            fusion_config_path.write_bytes(fusion_config_bytes)

            prediction_path = selection / "stream_predictions.npz"
            prediction_bytes = prediction_path.read_bytes()
            report_path = selection / "stream_report.json"
            report = json.loads(report_path.read_text())
            np.savez(prediction_path, values=np.arange(2))
            report["prediction_artifact"]["sha256"] = check_phase18_c0.sha256(
                prediction_path
            )
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "schema drifted"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            prediction_path.write_bytes(prediction_bytes)
            report["prediction_artifact"]["sha256"] = check_phase18_c0.sha256(
                prediction_path
            )
            report_path.write_text(json.dumps(report))

            original_checkpoint = (temporal / "best.pt").read_bytes()
            (temporal / "best.pt").write_bytes(b"mutated checkpoint")
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "checkpoint hash drifted"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)
            (temporal / "best.pt").write_bytes(original_checkpoint)

            np.savez(rgb / "val.npz", forbidden=np.ones(1))
            with self.assertRaisesRegex(
                check_phase18_c0.C0GateError, "protected final"
            ):
                check_phase18_c0.check_c0(embeddings, temporal, selection, rgb)

    def test_selection_evaluation_requires_matching_clean_protocol(self):
        train_subjects = (
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        )
        sequence_index = {
            "splits": {
                "train": [
                    {
                        "recording": f"{subject}_R01",
                        "start": index,
                        "stop": index + 1,
                    }
                    for index, subject in enumerate(train_subjects)
                ],
                "val": [
                    {
                        "recording": f"{subject}_R01",
                        "start": index,
                        "stop": index + 1,
                    }
                    for index, subject in enumerate(sorted(FINAL_SUBJECTS))
                ],
            }
        }
        protocol = protocol_contract(sequence_index)
        phase16_eval_tcn.validate_selection_protocol(
            {"protocol": protocol}, {"protocol": protocol}, sequence_index
        )
        with self.assertRaisesRegex(ValueError, "clean development run"):
            phase16_eval_tcn.validate_selection_protocol(
                {"protocol": protocol},
                {"protocol": {**protocol, "checkpoint_role": "final"}},
                sequence_index,
            )

    def test_development_fusion_cache_rejects_dirty_temporal_provenance(self):
        clean_protocol = {
            "protocol_id": PROTOCOL_ID,
            "fit_subjects": sorted(FIT_SUBJECTS),
            "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            "selection_subjects": sorted(SELECTION_SUBJECTS),
            "final_subjects": sorted(FINAL_SUBJECTS),
            "checkpoint_role": "selection",
            "final_used_for_training_or_checkpointing": False,
        }
        phase16_cache_fusion.validate_development_temporal_run(
            {"protocol": clean_protocol}, {"protocol": clean_protocol}
        )
        with self.assertRaisesRegex(ValueError, "clean temporal run"):
            phase16_cache_fusion.validate_development_temporal_run(
                {"protocol": {**clean_protocol, "checkpoint_role": "final"}},
                {"protocol": clean_protocol},
            )
        with self.assertRaisesRegex(ValueError, "clean embedding cache"):
            phase16_cache_fusion.validate_development_temporal_run(
                {"protocol": clean_protocol}, {"protocol": None}
            )

    def test_legacy_fusion_cache_allows_missing_sequence_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "sequence_index.json"
            index.write_text("{}")
            phase16_cache_fusion.validate_sequence_index_provenance(
                {}, index, required=False
            )
            with self.assertRaisesRegex(ValueError, "lack sequence-index"):
                phase16_cache_fusion.validate_sequence_index_provenance(
                    {}, index, required=True
                )
            with self.assertRaisesRegex(ValueError, "provenance drifted"):
                phase16_cache_fusion.validate_sequence_index_provenance(
                    {"sequence_index_sha256": "wrong"}, index, required=False
                )

    def test_tcn_development_embedding_requires_clean_endpoint_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_run = Path(tmp) / "endpoint"
            source_run.mkdir()
            embedding_config = {"source_run": str(source_run)}
            (source_run / "config.json").write_text(json.dumps({}))
            with self.assertRaisesRegex(ValueError, "clean subject-protocol"):
                phase16_train_tcn.validate_development_embedding(embedding_config)

            clean_protocol = {
                "protocol_id": PROTOCOL_ID,
                "fit_subjects": sorted(FIT_SUBJECTS),
                "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
                "selection_subjects": sorted(SELECTION_SUBJECTS),
                "final_subjects": sorted(FINAL_SUBJECTS),
                "checkpoint_role": "selection",
                "final_used_for_training_or_checkpointing": False,
            }
            (source_run / "config.json").write_text(
                json.dumps({"protocol": clean_protocol})
            )
            phase16_train_tcn.validate_development_embedding(embedding_config)

            (source_run / "config.json").write_text(
                json.dumps(
                    {
                        "protocol": {
                            **clean_protocol,
                            "checkpoint_role": "final",
                        }
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "clean subject-protocol"):
                phase16_train_tcn.validate_development_embedding(embedding_config)

    def test_tcn_development_folds_load_train_only_and_fit_only_weights(self):
        train_subjects = [
            *sorted(FIT_SUBJECTS),
            *sorted(CALIBRATION_SUBJECTS),
            *sorted(SELECTION_SUBJECTS),
        ]
        train_sequences = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(train_subjects)
        ]
        val_sequences = [
            {"recording": f"{subject}_R01", "start": i, "stop": i + 1}
            for i, subject in enumerate(sorted(FINAL_SUBJECTS))
        ]
        fit_count = len(FIT_SUBJECTS)
        boundaries = np.concatenate(
            [
                np.ones(fit_count, dtype=np.float32),
                np.full(len(train_subjects) - fit_count, 9.0, dtype=np.float32),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "train.npz",
                artifact_version=np.int64(1),
                embeddings=np.zeros((len(train_subjects), 256), dtype=np.float32),
                y=np.zeros(len(train_subjects), dtype=np.int64),
                boundary=boundaries,
            )
            fit, selection, fit_boundaries, contract = (
                phase16_train_tcn.load_training_folds(
                    root,
                    {
                        "splits": {
                            "train": train_sequences,
                            "val": val_sequences,
                        }
                    },
                    development_protocol=True,
                )
            )
        self.assertEqual(len(fit), len(FIT_SUBJECTS))
        self.assertEqual(len(selection), len(SELECTION_SUBJECTS))
        np.testing.assert_array_equal(fit_boundaries, np.ones(fit_count))
        self.assertEqual(contract["checkpoint_role"], "selection")

    def test_prepare_recording_uses_endpoint_labels_and_fixed_grid(self):
        pos = np.zeros((31, 2, 3), dtype=np.float32)
        gt = np.array([0] * 20 + [1] * 11, dtype=np.int64)
        windows, ends, labels, boundaries = phase16_prepare.recording_arrays(
            pos, gt, background_id=2
        )
        self.assertEqual(windows.shape, (2, 3, 45, 2))
        self.assertEqual(ends.tolist(), [15, 30])
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(boundaries.tolist(), [0.0, 1.0])

        _, dense_ends, dense_labels, _ = phase16_prepare.recording_arrays(
            pos, gt, background_id=2, stride=5
        )
        self.assertEqual(dense_ends.tolist(), [5, 10, 15, 20, 25, 30])
        self.assertEqual(dense_labels.tolist(), [0, 0, 0, 1, 1, 1])

    def test_temporal_grid_preserves_six_second_memory(self):
        self.assertEqual(phase16_train_tcn.temporal_grid(15), (12, (1, 2, 3)))
        self.assertEqual(phase16_train_tcn.temporal_grid(10), (18, (1, 2, 6)))
        self.assertEqual(phase16_train_tcn.temporal_grid(5), (36, (1, 5, 12)))
        with self.assertRaisesRegex(ValueError, "unsupported temporal stride"):
            phase16_train_tcn.temporal_grid(7)

    def test_embedding_extraction_preserves_update_order(self):
        class FakeModel:
            def eval(self):
                return self

            def extract_features(self, batch):
                values = batch[:, 0, 0, 0].unsqueeze(1)
                return values.repeat(1, 256)

        windows = np.zeros((5, 3, 45, 2), dtype=np.float32)
        windows[:, 0, 0, 0] = np.arange(5)
        result = phase16_embed_updates.extract(
            FakeModel(), windows, torch.device("cpu"), batch_size=2
        )
        self.assertEqual(result.shape, (5, 256))
        np.testing.assert_array_equal(result[:, 0], np.arange(5))

    def test_continuation_gate_requires_every_registered_row(self):
        baseline = {
            "frame_accuracy": 0.45,
            "frame_macro_f1": 0.20,
            "f1_50": 0.14,
            "edit_score": 47.0,
            "latency_sec_median": 1.5,
        }
        passing = {
            "frame_accuracy": 0.445,
            "frame_macro_f1": 0.205,
            "f1_50": 0.155,
            "edit_score": 49.0,
            "latency_sec_median": 1.5,
        }
        result = check_phase16_gate.gate(passing, baseline, seed_count=2)
        self.assertTrue(result["passes"])
        failing = dict(passing, latency_sec_median=2.0)
        result = check_phase16_gate.gate(failing, baseline, seed_count=2)
        self.assertFalse(result["passes"])
        self.assertFalse(result["rows"]["latency_sec_median"]["passes"])

    def test_gate_report_loader_rejects_protocol_drift(self):
        metrics = {
            "threshold": 0.0,
            "frame_accuracy": 0.5,
            "frame_macro_f1": 0.3,
            "f1_50": 0.2,
            "edit_score": 50.0,
            "latency_sec_median": 1.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(
                json.dumps(
                    {
                        "dataset": "inhard",
                        "window": 45,
                        "stride": 15,
                        "recordings": 9,
                        "causal_memory_updates": 12,
                        "metrics": [metrics],
                    }
                )
            )
            loaded = check_phase16_gate.load_row(path, candidate=True)
            self.assertEqual(loaded["f1_50"], 0.2)
            report = json.loads(path.read_text())
            report["causal_memory_updates"] = 14
            path.write_text(json.dumps(report))
            with self.assertRaises(check_phase16_gate.GateError):
                check_phase16_gate.load_row(path, candidate=True)

    def test_candidate_targets_weight_short_actions_and_typed_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = np.array([-1, 0, 1, -1, -1], dtype=np.int64)
            ends = np.array([0, 4])
            np.savez(root / "rec.npz", gt=gt, ends=ends)
            sequences = [
                {
                    "recording": "P01_R01",
                    "start": 0,
                    "stop": 2,
                    "stream": "rec.npz",
                    "segments": [
                        {"start": 1, "end": 1, "duration_frames": 1},
                        {"start": 2, "end": 2, "duration_frames": 1},
                    ],
                }
            ]
            typed, weights = phase16_train_candidate_tcn.derive_candidate_targets(
                root, sequences, total_updates=2
            )
            self.assertEqual(typed[1].tolist(), [1.0, 1.0, 1.0])
            self.assertEqual(weights[1], 1.5)


if __name__ == "__main__":
    unittest.main()
