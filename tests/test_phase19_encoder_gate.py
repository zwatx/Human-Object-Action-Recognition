import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import check_phase19_encoder_gate as gate
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)
from har.stream_audit import sha256_file
from phase19_profile_encoder import _input_sha256


def metric(accuracy, macro_f1=None):
    return {
        "updates": 10,
        "accuracy": accuracy,
        "macro_f1": accuracy if macro_f1 is None else macro_f1,
        "loss": 1.0,
    }


def endpoint(operator, selection, mixed, parameter_count, gap=0.20, decay=0.04):
    recordings = []
    for index, recording in enumerate(("P15_R01", "P15_R02", "P16_R01", "P16_R02")):
        recordings.append({
            "recording": recording,
            "metrics": {"mixed_window": metric(mixed - index * 0.001)},
        })
    return {
        "metrics": {
            "fit": metric(selection + gap),
            "selection": metric(selection),
            "mixed_window": metric(mixed),
            "action_to_action": metric(selection),
        },
        "report": {
            "seed": 0,
            "generalization_gap": gap,
            "overfit": {"late_decay": decay},
            "per_recording": recordings,
        },
        "parameter_count": parameter_count,
    }


class Phase19EncoderGateTests(unittest.TestCase):
    def test_endpoint_gate_requires_dynamic_gain_and_static_control(self):
        endpoints = {
            "stgcn": endpoint("stgcn", 0.60, 0.50, 100),
            "ctr_static": endpoint("ctr_static", 0.605, 0.505, 108),
            "ctr_dynamic": endpoint("ctr_dynamic", 0.62, 0.53, 108),
        }
        ratios = {
            "ctr_static_parameters": 1.08,
            "ctr_static_median_latency": 1.1,
            "ctr_static_p95_latency": 1.1,
            "ctr_dynamic_parameters": 1.08,
            "ctr_dynamic_median_latency": 1.2,
            "ctr_dynamic_p95_latency": 1.3,
        }
        result = gate.endpoint_gate(endpoints, {}, ratios)
        self.assertTrue(result["passes"])
        self.assertEqual(result["decision"], "run_downstream")

        endpoints["ctr_dynamic"]["metrics"]["mixed_window"]["accuracy"] = 0.519
        result = gate.endpoint_gate(endpoints, {}, ratios)
        self.assertFalse(result["passes"])
        self.assertFalse(result["checks"]["mixed_accuracy_delta_at_least_0_02"])

    def test_profile_loader_recomputes_raw_samples_and_rejects_edited_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            train_subjects = sorted(
                FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS
            )
            train_sequences = [
                {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
                for index, subject in enumerate(train_subjects)
            ]
            val_sequences = [
                {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
                for index, subject in enumerate(sorted(FINAL_SUBJECTS))
            ]
            sequence_index = {"splits": {"train": train_sequences, "val": val_sequences}}
            (data / "sequence_index.json").write_text(json.dumps(sequence_index))
            source_row = train_subjects.index("P15")
            windows = np.zeros((len(train_subjects), 3, 45, 21), dtype=np.float32)
            windows[source_row] = 1.0
            window = windows[source_row : source_row + 1]
            np.savez(data / "train.npz", X=windows, y=np.zeros(len(windows), dtype=np.int64))
            sample_path = root / "encoder_profile_samples_s0.npz"
            samples = {
                "stgcn": np.linspace(1.0, 2.0, 200),
                "ctr_static": np.linspace(1.1, 2.1, 200),
                "ctr_dynamic": np.linspace(1.2, 2.2, 200),
            }
            np.savez_compressed(
                sample_path,
                source_window=window,
                **{f"{operator}_ms": values for operator, values in samples.items()},
            )
            endpoints = {}
            run_rows = {}
            for operator, count in (("stgcn", 100), ("ctr_static", 108), ("ctr_dynamic", 108)):
                run = root / operator
                run.mkdir()
                (run / "config.json").write_text(json.dumps({"spatial_operator": operator}))
                (run / "best.pt").write_bytes(operator.encode())
                endpoints[operator] = {
                    "config_sha256": sha256_file(run / "config.json"),
                    "checkpoint_sha256": sha256_file(run / "best.pt"),
                    "parameter_count": count,
                }
                run_rows[operator] = {
                    "run": str(run),
                    "config_sha256": endpoints[operator]["config_sha256"],
                    "checkpoint_sha256": endpoints[operator]["checkpoint_sha256"],
                    "parameter_count": count,
                    "median_ms": float(np.median(samples[operator])),
                    "p95_ms": float(np.percentile(samples[operator], 95)),
                }
            ratios = {}
            for operator in ("ctr_static", "ctr_dynamic"):
                ratios.update({
                    f"{operator}_parameters": run_rows[operator]["parameter_count"] / 100,
                    f"{operator}_median_latency": run_rows[operator]["median_ms"] / run_rows["stgcn"]["median_ms"],
                    f"{operator}_p95_latency": run_rows[operator]["p95_ms"] / run_rows["stgcn"]["p95_ms"],
                })
            protocol = protocol_contract(sequence_index)
            profile = {
                "artifact_version": 1,
                "seed": 0,
                "device": "mps",
                "input": {
                    "shape": list(window.shape), "recording": "P15_R01",
                    "source_row": source_row, "sha256": _input_sha256(window),
                },
                "measurement": {
                    "warmup": 50, "repetitions": 200,
                    "interleaved": True, "synchronize_each": True,
                },
                "runs": run_rows,
                "ratios_vs_stgcn": ratios,
                "protocol": protocol,
                "provenance": {
                    "source_data": str(data),
                    "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
                },
                "sample_artifact": {
                    "path": sample_path.name, "sha256": sha256_file(sample_path),
                },
            }
            profile_path = root / "encoder_profile_s0.json"
            profile_path.write_text(json.dumps(profile))
            _, actual_ratios = gate.load_profile(
                profile_path,
                endpoints,
                {
                    "seed": 0,
                    "protocol": protocol,
                    "index_sha256": sha256_file(data / "sequence_index.json"),
                    "train_sha256": sha256_file(data / "train.npz"),
                },
            )
            self.assertAlmostEqual(actual_ratios["ctr_dynamic_parameters"], 1.08)

            profile["runs"]["ctr_dynamic"]["median_ms"] += 0.1
            profile_path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(gate.GateError, "median_ms"):
                gate.load_profile(
                    profile_path,
                    endpoints,
                    {
                        "seed": 0,
                        "protocol": protocol,
                        "index_sha256": sha256_file(data / "sequence_index.json"),
                        "train_sha256": sha256_file(data / "train.npz"),
                    },
                )

    def test_downstream_gate_applies_f1_macro_and_edit_guardrails(self):
        result = {"comparisons": {}, "checks": {"endpoint": True}}
        audits = {
            "stgcn": {"f1_50": 0.30, "frame_macro_f1": 0.40, "edit_score": 50.0},
            "ctr_static": {"f1_50": 0.305, "frame_macro_f1": 0.40, "edit_score": 50.0},
            "ctr_dynamic": {"f1_50": 0.315, "frame_macro_f1": 0.398, "edit_score": 49.5},
        }
        self.assertTrue(gate.add_downstream_gate(result, audits)["passes"])
        result = {"comparisons": {}, "checks": {"endpoint": True}}
        audits["ctr_dynamic"]["edit_score"] = 48.9
        self.assertFalse(gate.add_downstream_gate(result, audits)["passes"])

    def test_downstream_loader_ignores_forged_audit_summary_and_recomputes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_data = root / "source"
            source_data.mkdir()
            index_path = source_data / "sequence_index.json"
            index_path.write_text(json.dumps({"sentinel": True}))
            protocol = {"protocol_id": "inhard_subject_dev_v1"}
            endpoints, specs, expected = {}, [], {}
            for index, operator in enumerate(gate.OPERATORS):
                directory = root / operator
                directory.mkdir()
                prediction_path = directory / "stream_predictions.npz"
                np.savez_compressed(
                    prediction_path,
                    target_class_ids=np.asarray([0, 1]),
                    boundary_targets=np.asarray([0.0, 1.0]),
                    sequence_starts=np.asarray([0]),
                    sequence_stops=np.asarray([2]),
                    source_sequence_starts=np.asarray([3]),
                    source_sequence_stops=np.asarray([5]),
                    sequence_recordings=np.asarray(["P15_R01"]),
                )
                checkpoint_hash = f"checkpoint-{operator}"
                endpoint_run = directory / "endpoint"
                endpoint_run.mkdir()
                (endpoint_run / "config.json").write_text(
                    json.dumps({"spatial_operator": operator})
                )
                endpoint_config_hash = sha256_file(endpoint_run / "config.json")
                parameter_count = 100 if operator == "stgcn" else 108
                embedding_data = directory / "embeddings"
                embedding_data.mkdir()
                (embedding_data / "sequence_index.json").write_bytes(index_path.read_bytes())
                np.savez_compressed(
                    embedding_data / "train.npz",
                    embeddings=np.zeros((5, 256), dtype=np.float32),
                    y=np.asarray([9, 9, 9, 0, 1]),
                    boundary=np.asarray([0.0, 0.0, 0.0, 0.0, 1.0]),
                )
                embedding_config = {
                    "source_data": str(source_data),
                    "source_run": str(endpoint_run),
                    "source_checkpoint_sha256": checkpoint_hash,
                    "source_config_sha256": endpoint_config_hash,
                    "source_model_parameter_count": parameter_count,
                    "spatial_operator": operator,
                    "protocol": protocol,
                    "final_split_cached": False,
                    "sequence_index_sha256": sha256_file(index_path),
                }
                (embedding_data / "embedding_config.json").write_text(
                    json.dumps(embedding_config)
                )
                temporal_run = directory / "temporal"
                temporal_run.mkdir()
                temporal_config = {
                    "data": str(embedding_data),
                    "seed": 0,
                    "epochs": 1,
                    "protocol": protocol,
                    "embedding_config": embedding_config,
                    "embedding_artifact_sha256": sha256_file(embedding_data / "train.npz"),
                    "sequence_index_sha256": sha256_file(embedding_data / "sequence_index.json"),
                }
                (temporal_run / "config.json").write_text(json.dumps(temporal_config))
                (temporal_run / "history.json").write_text(json.dumps([{"epoch": 0}]))
                (temporal_run / "best.pt").write_bytes(b"best")
                (temporal_run / "last.pt").write_bytes(b"last")
                report_path = directory / "stream_report.json"
                report_path.write_text(json.dumps({
                    "split": "train_subject_selection",
                    "protocol": protocol,
                    "source_checkpoint_sha256": checkpoint_hash,
                    "temporal_checkpoint_sha256": sha256_file(temporal_run / "best.pt"),
                    "run": str(temporal_run),
                    "embedding_data": str(embedding_data),
                    "data": str(source_data),
                }))
                audit_path = directory / "stream_audit.json"
                audit_path.write_text(json.dumps({
                    "provenance": {
                        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
                        "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
                        "sequence_index": {
                            "path": str(embedding_data / "sequence_index.json"),
                            "sha256": sha256_file(embedding_data / "sequence_index.json"),
                        },
                        "source_data": str(source_data),
                    },
                    "metrics": {"deployed_decoded": {
                        "f1_50": 99.0, "frame_macro_f1": 99.0, "edit_score": 99.0,
                    }},
                }))
                endpoints[operator] = {
                    "checkpoint_sha256": checkpoint_hash,
                    "config_sha256": endpoint_config_hash,
                    "parameter_count": parameter_count,
                    "run": endpoint_run.resolve(),
                }
                specs.append(f"{operator}={audit_path}")
                expected[operator] = {
                    "f1_50": 0.30 + index * 0.01,
                    "frame_macro_f1": 0.40,
                    "edit_score": 50.0,
                }

            def reproduce(prediction_path, *_args, **_kwargs):
                operator = Path(prediction_path).parent.name
                return {"metrics": {"deployed_decoded": expected[operator]}}

            with mock.patch.object(
                gate, "audit_stream_predictions", side_effect=reproduce
            ) as reproduce_audit:
                actual = gate.load_downstream_audits(
                    specs,
                    endpoints,
                    {
                        "protocol": protocol,
                        "seed": 0,
                        "source_data": source_data.resolve(),
                        "index_sha256": sha256_file(index_path),
                        "labels": np.asarray([9, 9, 9, 0, 1]),
                        "boundaries": np.asarray([0.0, 0.0, 0.0, 0.0, 1.0]),
                        "sequences": {
                            "selection_sequence_starts": np.asarray([3]),
                            "selection_sequence_stops": np.asarray([5]),
                            "selection_local_starts": np.asarray([0]),
                            "selection_local_stops": np.asarray([2]),
                            "selection_sequence_recordings": np.asarray(["P15_R01"]),
                        },
                    },
                )
            self.assertEqual(actual, expected)
            self.assertEqual(reproduce_audit.call_count, 3)

            drifted_config_path = root / "ctr_dynamic" / "temporal" / "config.json"
            drifted_config = json.loads(drifted_config_path.read_text())
            drifted_config["embedding_artifact_sha256"] = "forged"
            drifted_config_path.write_text(json.dumps(drifted_config))
            with (
                mock.patch.object(
                    gate, "audit_stream_predictions", side_effect=reproduce
                ),
                self.assertRaisesRegex(gate.GateError, "lineage drifted"),
            ):
                gate.load_downstream_audits(
                    specs,
                    endpoints,
                    {
                        "protocol": protocol,
                        "seed": 0,
                        "source_data": source_data.resolve(),
                        "index_sha256": sha256_file(index_path),
                        "labels": np.asarray([9, 9, 9, 0, 1]),
                        "boundaries": np.asarray([0.0, 0.0, 0.0, 0.0, 1.0]),
                        "sequences": {
                            "selection_sequence_starts": np.asarray([3]),
                            "selection_sequence_stops": np.asarray([5]),
                            "selection_local_starts": np.asarray([0]),
                            "selection_local_stops": np.asarray([2]),
                            "selection_sequence_recordings": np.asarray(["P15_R01"]),
                        },
                    },
                )


if __name__ == "__main__":
    unittest.main()
