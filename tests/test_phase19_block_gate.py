import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import check_phase19_block_gate as gate
import check_phase19_encoder_gate as encoder_gate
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


def endpoint(selection, mixed, parameter_count, gap=0.20, decay=0.04):
    recordings = [
        {
            "recording": recording,
            "metrics": {"mixed_window": metric(mixed - index * 0.001)},
        }
        for index, recording in enumerate(
            ("P15_R01", "P15_R02", "P16_R01", "P16_R02")
        )
    ]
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


def passing_evidence():
    endpoints = {
        "stgcn": endpoint(0.60, 0.50, 100),
        "block_plain": endpoint(0.605, 0.51, 108),
        "block_spd": endpoint(0.61, 0.52, 108, gap=0.22, decay=0.06),
    }
    ratios = {
        "block_plain_parameters": 1.08,
        "block_plain_median_latency": 1.2,
        "block_plain_p95_latency": 1.3,
        "block_spd_parameters": 1.10,
        "block_spd_median_latency": 1.50,
        "block_spd_p95_latency": 1.75,
    }
    return endpoints, ratios


def frozen_config(operator, parents_json=None):
    return {
        **gate.FROZEN_RECIPE,
        "spatial_operator": operator,
        "resume_state": None,
        "parents_json": str(parents_json) if parents_json is not None else None,
    }


class Phase19BlockGateTests(unittest.TestCase):
    def test_endpoint_gate_accepts_every_threshold_boundary(self):
        endpoints, ratios = passing_evidence()
        result = gate.endpoint_gate(endpoints, {}, ratios)

        self.assertTrue(result["passes"])
        self.assertEqual(result["decision"], "proceed_downstream")
        self.assertTrue(all(result["checks"].values()))

    def test_endpoint_gate_rejects_control_and_parameter_mismatch(self):
        endpoints, ratios = passing_evidence()
        endpoints["block_plain"]["parameter_count"] = 109
        endpoints["block_plain"]["metrics"]["selection"]["accuracy"] = 0.611

        result = gate.endpoint_gate(endpoints, {}, ratios)

        self.assertFalse(result["passes"])
        self.assertEqual(result["decision"], "stop_encoder_branch")
        self.assertFalse(result["checks"]["block_plain_spd_parameters_equal"])
        self.assertFalse(result["checks"]["block_spd_nonnegative_vs_block_plain"])

    def test_recording_and_subject_checks_use_the_exact_four_recordings(self):
        endpoints, ratios = passing_evidence()
        candidate_rows = endpoints["block_spd"]["report"]["per_recording"]
        baseline_rows = endpoints["stgcn"]["report"]["per_recording"]
        candidate_rows[0]["metrics"]["mixed_window"].update(
            accuracy=0.60, updates=1
        )
        baseline_rows[0]["metrics"]["mixed_window"].update(
            accuracy=0.50, updates=1
        )
        candidate_rows[1]["metrics"]["mixed_window"].update(
            accuracy=0.48, updates=100
        )
        baseline_rows[1]["metrics"]["mixed_window"].update(
            accuracy=0.50, updates=100
        )
        result = gate.endpoint_gate(endpoints, {}, ratios)
        self.assertFalse(result["checks"]["mixed_nonnegative_on_both_subjects"])

        endpoints["block_spd"]["report"]["per_recording"].pop()
        with self.assertRaisesRegex(gate.GateError, "same four recordings"):
            gate.endpoint_gate(endpoints, {}, ratios)

    def test_endpoint_loader_scopes_operator_contract_and_propagates_rejection(self):
        original = encoder_gate.OPERATORS
        with tempfile.TemporaryDirectory() as tmp:
            source_data = Path(tmp) / "data"
            source_data.mkdir()
            parents_path = source_data / "parents.json"
            parents_path.write_text("[]")
            endpoints = {}
            for operator in gate.OPERATORS:
                run = Path(tmp) / operator
                run.mkdir()
                (run / "config.json").write_text(
                    json.dumps(frozen_config(operator, parents_path))
                )
                (run / "history.json").write_text(json.dumps([{}] * 60))
                endpoints[operator] = {"run": run}

            def inspect_contract(paths):
                self.assertEqual(encoder_gate.OPERATORS, gate.OPERATORS)
                return endpoints, {"ok": True, "source_data": source_data}

            with mock.patch.object(
                encoder_gate, "load_endpoint_reports", side_effect=inspect_contract
            ):
                actual, common = gate.load_endpoint_reports(["a"])
            self.assertEqual(actual, endpoints)
            self.assertEqual(common, {"ok": True, "source_data": source_data})
            self.assertEqual(encoder_gate.OPERATORS, original)

            config_path = Path(tmp) / "block_spd" / "config.json"
            drifted = frozen_config("block_spd", parents_path)
            drifted["lr"] = 0.01
            config_path.write_text(json.dumps(drifted))
            with (
                mock.patch.object(
                    encoder_gate,
                    "load_endpoint_reports",
                    return_value=(
                        endpoints,
                        {"ok": True, "source_data": source_data},
                    ),
                ),
                self.assertRaisesRegex(gate.GateError, "frozen recipe"),
            ):
                gate.load_endpoint_reports(["a"])
            self.assertEqual(encoder_gate.OPERATORS, original)

            other_parents = Path(tmp) / "other.json"
            other_parents.write_text("[]")
            config_path.write_text(
                json.dumps(frozen_config("block_spd", other_parents))
            )
            with (
                mock.patch.object(
                    encoder_gate,
                    "load_endpoint_reports",
                    return_value=(
                        endpoints,
                        {"ok": True, "source_data": source_data},
                    ),
                ),
                self.assertRaisesRegex(gate.GateError, "frozen parent graph"),
            ):
                gate.load_endpoint_reports(["a"])

        with mock.patch.object(
            encoder_gate,
            "load_endpoint_reports",
            side_effect=gate.GateError("protected final stream referenced"),
        ):
            with self.assertRaisesRegex(gate.GateError, "protected final"):
                gate.load_endpoint_reports(["forged.json"])
        self.assertEqual(encoder_gate.OPERATORS, original)

    def test_profile_recomputes_samples_and_rejects_provenance_or_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            train_subjects = sorted(
                FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS
            )
            train_sequences = [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                }
                for index, subject in enumerate(train_subjects)
            ]
            val_sequences = [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                }
                for index, subject in enumerate(sorted(FINAL_SUBJECTS))
            ]
            sequence_index = {
                "splits": {"train": train_sequences, "val": val_sequences}
            }
            index_path = data / "sequence_index.json"
            index_path.write_text(json.dumps(sequence_index))
            source_row = train_subjects.index("P15")
            windows = np.zeros(
                (len(train_subjects), 3, 45, 21), dtype=np.float32
            )
            windows[source_row] = 1.0
            window = windows[source_row : source_row + 1]
            train_path = data / "train.npz"
            np.savez(
                train_path,
                X=windows,
                y=np.zeros(len(windows), dtype=np.int64),
            )

            samples = {
                "stgcn": np.linspace(1.0, 2.0, 200),
                "block_plain": np.linspace(1.1, 2.1, 200),
                "block_spd": np.linspace(1.2, 2.2, 200),
            }
            sample_path = root / "block_profile_samples_s0.npz"
            np.savez_compressed(
                sample_path,
                source_window=window,
                **{f"{name}_ms": values for name, values in samples.items()},
            )
            endpoints = {}
            runs = {}
            for operator, count in (
                ("stgcn", 100),
                ("block_plain", 108),
                ("block_spd", 108),
            ):
                run = root / operator
                run.mkdir()
                (run / "config.json").write_text(
                    json.dumps({"spatial_operator": operator})
                )
                (run / "best.pt").write_bytes(operator.encode())
                endpoints[operator] = {
                    "config_sha256": sha256_file(run / "config.json"),
                    "checkpoint_sha256": sha256_file(run / "best.pt"),
                    "parameter_count": count,
                }
                runs[operator] = {
                    "run": str(run),
                    **endpoints[operator],
                    "median_ms": float(np.median(samples[operator])),
                    "p95_ms": float(np.percentile(samples[operator], 95)),
                }
            ratios = {}
            for operator in ("block_plain", "block_spd"):
                ratios.update(
                    {
                        f"{operator}_parameters": runs[operator]["parameter_count"]
                        / runs["stgcn"]["parameter_count"],
                        f"{operator}_median_latency": runs[operator]["median_ms"]
                        / runs["stgcn"]["median_ms"],
                        f"{operator}_p95_latency": runs[operator]["p95_ms"]
                        / runs["stgcn"]["p95_ms"],
                    }
                )
            protocol = protocol_contract(sequence_index)
            profile = {
                "artifact_version": 1,
                "seed": 0,
                "device": "mps",
                "input": {
                    "shape": list(window.shape),
                    "recording": "P15_R01",
                    "source_row": source_row,
                    "sha256": _input_sha256(window),
                },
                "measurement": {
                    "warmup": 50,
                    "repetitions": 200,
                    "interleaved": True,
                    "synchronize_each": True,
                },
                "runs": runs,
                "ratios_vs_stgcn": ratios,
                "protocol": protocol,
                "provenance": {
                    "source_data": str(data),
                    "sequence_index_sha256": sha256_file(index_path),
                },
                "sample_artifact": {
                    "path": sample_path.name,
                    "sha256": sha256_file(sample_path),
                },
            }
            profile_path = root / "block_profile_s0.json"
            profile_path.write_text(json.dumps(profile))
            common = {
                "seed": 0,
                "protocol": protocol,
                "index_sha256": sha256_file(index_path),
                "train_sha256": sha256_file(train_path),
            }

            _, actual = gate.load_profile(profile_path, endpoints, common)
            self.assertAlmostEqual(actual["block_spd_parameters"], 1.08)

            profile["runs"]["block_spd"]["parameter_count"] = 109
            profile_path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(gate.GateError, "provenance drifted"):
                gate.load_profile(profile_path, endpoints, common)

            profile["runs"]["block_spd"]["parameter_count"] = 108
            profile["runs"]["block_spd"]["checkpoint_sha256"] = "forged"
            profile_path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(gate.GateError, "provenance drifted"):
                gate.load_profile(profile_path, endpoints, common)

    def test_downstream_is_rejected_after_failed_endpoint_and_uses_block_control(self):
        endpoints, ratios = passing_evidence()
        result = gate.endpoint_gate(endpoints, {}, ratios)
        audits = {
            "stgcn": {"f1_50": 0.30, "frame_macro_f1": 0.40, "edit_score": 50.0},
            "block_plain": {
                "f1_50": 0.305,
                "frame_macro_f1": 0.40,
                "edit_score": 50.0,
            },
            "block_spd": {
                "f1_50": 0.31,
                "frame_macro_f1": 0.395,
                "edit_score": 49.0,
            },
        }
        final = gate.add_downstream_gate(result, audits)
        self.assertTrue(final["passes"])
        self.assertEqual(final["decision"], "continue_to_seeds_1_2")

        failed = gate.endpoint_gate(endpoints, {}, {**ratios, "block_spd_parameters": 1.11})
        with self.assertRaisesRegex(gate.GateError, "cannot override"):
            gate.add_downstream_gate(failed, audits)


if __name__ == "__main__":
    unittest.main()
