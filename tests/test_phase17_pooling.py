import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import check_phase17_pooling_gate
import phase17_cache_temporal_tokens
import phase17_train_pooling_probe
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    PROTOCOL_ID,
    protocol_contract,
)
from har.stream_audit import sha256_file
from har.temporal_pooling import TemporalPoolingHead


def clean_index():
    train = []
    cursor = 0
    for subject in (
        *sorted(FIT_SUBJECTS),
        *sorted(CALIBRATION_SUBJECTS),
        *sorted(SELECTION_SUBJECTS),
    ):
        recordings = ("R01", "R02") if subject in SELECTION_SUBJECTS else ("R01",)
        for recording_id in recordings:
            train.append(
                {
                    "recording": f"{subject}_{recording_id}",
                    "start": cursor,
                    "stop": cursor + 1,
                    "stream": f"streams/{subject}_{recording_id}.npz",
                }
            )
            cursor += 1
    val = []
    for cursor, subject in enumerate(sorted(FINAL_SUBJECTS)):
        val.append(
            {
                "recording": f"{subject}_R01",
                "start": cursor,
                "stop": cursor + 1,
                "stream": f"streams/{subject}_R01.npz",
            }
        )
    return {"splits": {"train": train, "val": val}}


class Phase17PoolingTests(unittest.TestCase):
    def test_gate_rejects_duplicate_protected_stream_alias(self):
        with self.assertRaisesRegex(
            check_phase17_pooling_gate.GateError,
            "aliases protected or duplicate streams",
        ):
            check_phase17_pooling_gate.validate_stream_isolation(
                Path("report.json"),
                [Path("train-a.npz")],
                [Path("final-a.npz"), Path("final-a.npz")],
            )

    def test_source_run_requires_complete_exact_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            run = root / "run"
            data.mkdir()
            run.mkdir()
            index = clean_index()
            config = {
                "data": str(data),
                "epochs": 2,
                "protocol": protocol_contract(index),
                "rgb_features": None,
                "skeleton_streams": None,
            }
            (run / "config.json").write_text(json.dumps(config))
            (run / "history.json").write_text(json.dumps([{"epoch": 0}]))
            (run / "best.pt").write_bytes(b"checkpoint")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                phase17_cache_temporal_tokens.validate_source_run(run, data, index)
            (run / "history.json").write_text(
                json.dumps([{"epoch": 0}, {"epoch": 1}])
            )
            result = phase17_cache_temporal_tokens.validate_source_run(
                run, data, index
            )
            self.assertEqual(result["protocol"], protocol_contract(index))

    def test_token_artifact_loads_without_a_final_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            index = clean_index()
            (data / "sequence_index.json").write_text(json.dumps(index))
            (data / "embedding_config.json").write_text(
                json.dumps(
                    {
                        "artifact_kind": "har_temporal_tokens",
                        "protocol": protocol_contract(index),
                        "final_split_cached": False,
                        "sequence_index_sha256": sha256_file(
                            data / "sequence_index.json"
                        ),
                    }
                )
            )
            rows = len(index["splits"]["train"])
            np.savez(
                data / "train.npz",
                artifact_version=np.int64(1),
                temporal_tokens=np.zeros((rows, 12, 256), dtype=np.float32),
                y=np.zeros(rows, dtype=np.int64),
                boundary=np.zeros(rows, dtype=np.float32),
                source_classifier_weight=np.zeros((14, 256), dtype=np.float32),
                source_classifier_bias=np.zeros(14, dtype=np.float32),
            )
            loaded = phase17_train_pooling_probe.load_artifact(data)
            self.assertEqual(loaded[3].shape, (rows, 12, 256))
            self.assertFalse((data / "val.npz").exists())

    def test_registered_gate_uses_mixed_gain_macro_guardrail_and_recording_signs(self):
        reports = {}
        recordings = ["P15_R01", "P15_R02", "P16_R01", "P16_R02"]
        for seed in (0, 1):
            for variant in check_phase17_pooling_gate.VARIANTS:
                gain = {
                    "global": 0.0,
                    "endpoint": 0.01,
                    "endpoint_global": 0.03,
                    "recency_attention": 0.02,
                }[variant]
                reports[(variant, seed)] = {
                    "variant": variant,
                    "seed": seed,
                    "parameter_count": 12_000,
                    "metrics": {
                        "mixed_window": {"accuracy": 0.50 + gain, "macro_f1": 0.40},
                        "all": {"accuracy": 0.60, "macro_f1": 0.40},
                    },
                    "per_recording": [
                        {
                            "recording": recording,
                            "metrics": {
                                "mixed_window": {
                                    "accuracy": 0.50 + gain,
                                    "correct": 10,
                                    "total": 20,
                                }
                            },
                        }
                        for recording in recordings
                    ],
                }
        result = check_phase17_pooling_gate.evaluate_gate(reports)
        self.assertTrue(result["passes"])
        self.assertEqual(result["winner"], "endpoint_global")
        reports[("endpoint_global", 0)]["metrics"]["all"]["macro_f1"] = 0.38
        reports[("endpoint_global", 1)]["metrics"]["all"]["macro_f1"] = 0.38
        self.assertFalse(check_phase17_pooling_gate.evaluate_gate(reports)["passes"])

    def test_gate_loader_rejects_label_or_mask_drift_between_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            token_root = root / "tokens"
            source_data = root / "source"
            (source_data / "streams").mkdir(parents=True)
            token_root.mkdir()
            index = clean_index()
            (token_root / "sequence_index.json").write_text(json.dumps(index))
            for split, sequences in index["splits"].items():
                for sequence in sequences:
                    np.savez(
                        source_data / sequence["stream"],
                        recording=np.asarray(sequence["recording"]),
                        split=np.asarray(split),
                        gt=np.asarray([-1, 0]),
                        ends=np.asarray([1]),
                        bvh_frame_time_seconds=np.float64(1 / 30),
                        bvh_decimation_step=np.int64(1),
                    )
            rows = len(index["splits"]["train"])
            np.savez(
                token_root / "train.npz",
                artifact_version=np.int64(1),
                temporal_tokens=np.zeros((rows, 12, 256), dtype=np.float32),
                y=np.zeros(rows, dtype=np.int64),
                boundary=np.zeros(rows, dtype=np.float32),
                source_classifier_weight=np.zeros((14, 256), dtype=np.float32),
                source_classifier_bias=np.zeros(14, dtype=np.float32),
            )
            source_run = root / "source_run"
            source_run.mkdir()
            source_checkpoint = source_run / "best.pt"
            source_checkpoint.write_bytes(b"source checkpoint")
            source_config = {
                "data": str(source_data),
                "epochs": 1,
                "protocol": protocol_contract(index),
                "rgb_features": None,
                "skeleton_streams": None,
                "parameter_count": 1,
                "spatial_operator": "stgcn",
            }
            (source_run / "config.json").write_text(json.dumps(source_config))
            (source_run / "history.json").write_text(json.dumps([{"epoch": 0}]))
            embedding_config = {
                "artifact_kind": "har_temporal_tokens",
                "protocol": protocol_contract(index),
                "final_split_cached": False,
                "sequence_index_sha256": sha256_file(token_root / "sequence_index.json"),
                "source_data": str(source_data),
                "source_run": str(source_run),
                "source_checkpoint": str(source_checkpoint),
                "source_checkpoint_sha256": sha256_file(source_checkpoint),
                "source_config_sha256": sha256_file(source_run / "config.json"),
                "source_model_parameter_count": 1,
                "spatial_operator": "stgcn",
            }
            (token_root / "embedding_config.json").write_text(
                json.dumps(embedding_config)
            )
            paths = []
            selection_sequences = [
                row for row in index["splits"]["train"]
                if row["recording"][:3] in SELECTION_SUBJECTS
            ]
            recordings = np.asarray([row["recording"] for row in selection_sequences])
            source_starts = np.asarray([row["start"] for row in selection_sequences])
            source_stops = np.asarray([row["stop"] for row in selection_sequences])
            for seed in (0, 1):
                for variant in check_phase17_pooling_gate.VARIANTS:
                    run = root / f"{variant}_s{seed}"
                    run.mkdir()
                    model = TemporalPoolingHead(variant, num_classes=14)
                    model.initialize_from_classifier(
                        torch.zeros(14, 256), torch.zeros(14)
                    )
                    parameter_count = sum(
                        parameter.numel() for parameter in model.parameters()
                    )
                    config = {
                        "variant": variant,
                        "seed": seed,
                        "epochs": 1,
                        "batch_size": 256,
                        "parameter_count": parameter_count,
                        "data": str(token_root),
                        "protocol": protocol_contract(index),
                        "embedding_config": embedding_config,
                        "token_artifact_sha256": sha256_file(token_root / "train.npz"),
                        "checkpoint_metric": "selection_endpoint_accuracy",
                        "best_epoch": -1,
                        "best_selection_accuracy": 1.0,
                    }
                    (run / "config.json").write_text(json.dumps(config))
                    (run / "history.json").write_text(
                        json.dumps(
                            [
                                {
                                    "epoch": -1,
                                    "initialization": "source_classifier",
                                    "selection_loss": 1.0,
                                    "selection_accuracy": 1.0,
                                    "seconds": 0.0,
                                },
                                {
                                    "epoch": 0,
                                    "train_loss": 1.0,
                                    "train_accuracy": 1.0,
                                    "selection_loss": 1.0,
                                    "selection_accuracy": 1.0,
                                    "seconds": 1.0,
                                },
                            ]
                        )
                    )
                    torch.save(model.state_dict(), run / "best.pt")
                    probabilities = np.full((4, 14), 1 / 14, dtype=np.float32)
                    prediction = run / "selection_predictions.npz"
                    np.savez(
                        prediction,
                        class_probabilities=probabilities,
                        predicted_class_ids=np.zeros(4, dtype=np.int64),
                        target_class_ids=np.zeros(4, dtype=np.int64),
                        context_bucket_ids=np.full(4, 2, dtype=np.uint8),
                        action_to_action_mask=np.zeros(4, dtype=bool),
                        sequence_starts=np.arange(4),
                        sequence_stops=np.arange(1, 5),
                        source_sequence_starts=source_starts,
                        source_sequence_stops=source_stops,
                        sequence_recordings=recordings,
                    )
                    report = {
                        "protocol_id": PROTOCOL_ID,
                        "protocol": protocol_contract(index),
                        "variant": variant,
                        "seed": seed,
                        "parameter_count": parameter_count,
                        "best_epoch": -1,
                        "prediction_artifact": {
                            "path": prediction.name,
                            "sha256": sha256_file(prediction),
                            "updates": 4,
                        },
                        "provenance": {
                            "token_artifact": {
                                "path": str(token_root / "train.npz"),
                                "sha256": sha256_file(token_root / "train.npz"),
                            },
                            "source_checkpoint_sha256": sha256_file(source_checkpoint),
                            "sequence_index_sha256": sha256_file(
                                token_root / "sequence_index.json"
                            ),
                        },
                        "metrics": {
                            **{
                                name: {
                                    "updates": 4,
                                    "accuracy": 1.0,
                                    "macro_f1": 1.0,
                                }
                                for name in (
                                    "all",
                                    "mixed_window",
                                    "background_plus_action",
                                )
                            },
                            **{
                                name: {
                                    "updates": 0,
                                    "accuracy": None,
                                    "macro_f1": None,
                                }
                                for name in (
                                    "stable_interior",
                                    "strict_multiple_action",
                                    "background_only",
                                    "action_to_action",
                                )
                            },
                        },
                        "per_recording": [
                            {
                                "recording": recording,
                                "metrics": {
                                    "all": {
                                        "accuracy": 1.0,
                                        "correct": 1,
                                        "total": 1,
                                    },
                                    "stable_interior": {
                                        "accuracy": None,
                                        "correct": 0,
                                        "total": 0,
                                    },
                                    "mixed_window": {
                                        "accuracy": 1.0,
                                        "correct": 1,
                                        "total": 1,
                                    },
                                    "strict_multiple_action": {
                                        "accuracy": None,
                                        "correct": 0,
                                        "total": 0,
                                    },
                                    "background_plus_action": {
                                        "accuracy": 1.0,
                                        "correct": 1,
                                        "total": 1,
                                    },
                                    "background_only": {
                                        "accuracy": None,
                                        "correct": 0,
                                        "total": 0,
                                    },
                                    "action_to_action": {
                                        "accuracy": None,
                                        "correct": 0,
                                        "total": 0,
                                    },
                                },
                            }
                            for recording in recordings
                        ],
                    }
                    path = run / "selection_report.json"
                    path.write_text(json.dumps(report))
                    paths.append(path)
            loaded = check_phase17_pooling_gate.load_reports(paths)
            self.assertEqual(len(loaded), 8)

            changed_path = paths[-1]
            prediction = changed_path.parent / "selection_predictions.npz"
            with np.load(prediction, allow_pickle=False) as values:
                arrays = {name: np.asarray(values[name]) for name in values.files}
            arrays["target_class_ids"] = np.asarray([1, 0, 0, 0])
            np.savez(prediction, **arrays)
            report = json.loads(changed_path.read_text())
            report["prediction_artifact"]["sha256"] = sha256_file(prediction)
            changed_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "source labels, masks, or grid drifted",
            ):
                check_phase17_pooling_gate.load_reports(paths)

            arrays["target_class_ids"] = np.zeros(4, dtype=np.int64)
            np.savez(prediction, **arrays)
            report["prediction_artifact"]["sha256"] = sha256_file(prediction)
            changed_path.write_text(json.dumps(report))

            history_path = changed_path.parent / "history.json"
            original_history = history_path.read_text()
            history = json.loads(original_history)
            history[0]["selection_accuracy"] = 0.5
            history_path.write_text(json.dumps(history))
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "checkpoint selection drifted",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            history_path.write_text(original_history)

            checkpoint_path = changed_path.parent / "best.pt"
            original_checkpoint = checkpoint_path.read_bytes()
            checkpoint_path.write_bytes(b"not a torch checkpoint")
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "pooling checkpoint is invalid",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            checkpoint_path.write_bytes(original_checkpoint)

            source_config_path = source_run / "config.json"
            original_source_config = source_config_path.read_text()
            source_config_path.write_text(original_source_config + "\n")
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "source endpoint files are missing or changed",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            source_config_path.write_text(original_source_config)

            report = json.loads(changed_path.read_text())
            report["per_recording"][0]["metrics"]["all"]["correct"] = 0
            changed_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "metrics do not reproduce",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            report["per_recording"][0]["metrics"]["all"]["correct"] = 1
            changed_path.write_text(json.dumps(report))

            report["metrics"]["background_plus_action"]["accuracy"] = 0.0
            changed_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "reported background_plus_action metrics do not reproduce",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            report["metrics"]["background_plus_action"]["accuracy"] = 1.0
            changed_path.write_text(json.dumps(report))

            del report["metrics"]["stable_interior"]["macro_f1"]
            changed_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(
                check_phase17_pooling_gate.GateError,
                "reported stable_interior metrics do not reproduce",
            ):
                check_phase17_pooling_gate.load_reports(paths)
            report["metrics"]["stable_interior"]["macro_f1"] = None
            changed_path.write_text(json.dumps(report))

            for field, value in (
                ("context_bucket_ids", np.zeros(4, dtype=np.uint8)),
                ("action_to_action_mask", np.ones(4, dtype=bool)),
                ("sequence_starts", np.ones(4, dtype=np.int64)),
            ):
                with np.load(prediction, allow_pickle=False) as values:
                    changed_arrays = {
                        name: np.asarray(values[name]) for name in values.files
                    }
                original = changed_arrays[field]
                changed_arrays[field] = value
                np.savez(prediction, **changed_arrays)
                report = json.loads(changed_path.read_text())
                report["prediction_artifact"]["sha256"] = sha256_file(prediction)
                changed_path.write_text(json.dumps(report))
                with self.assertRaisesRegex(
                    check_phase17_pooling_gate.GateError,
                    "source labels, masks, or grid drifted",
                ):
                    check_phase17_pooling_gate.load_reports(paths)
                changed_arrays[field] = original
                np.savez(prediction, **changed_arrays)
                report["prediction_artifact"]["sha256"] = sha256_file(prediction)
                changed_path.write_text(json.dumps(report))


if __name__ == "__main__":
    unittest.main()
