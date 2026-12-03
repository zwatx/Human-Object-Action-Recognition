"""Synthetic regression checks for the fresh-endpoint comparison contracts."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import run_fresh_encoder_temporal as fresh
from har.causal_seg import endpoint_targets
from har.evidence import sha256_file
from har.stream_eval import inhard_windows
from train_causal_benchmark_heads import fit_head as historical_fit


class FreshEncoderTemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_motion_streams_stop_at_each_endpoint(self):
        rng = np.random.default_rng(1)
        positions = rng.normal(size=(76, 3, 3)).astype(np.float32)
        windows, ends = inhard_windows(positions, 45, 15)
        changed = positions.copy()
        changed[ends[1] + 1:] += 123.0
        perturbed, _ = inhard_windows(changed, 45, 15)
        self.assertFalse(np.array_equal(windows[2:], perturbed[2:]))
        inputs = fresh.endpoint_input(windows, "joint_bone_velocity", [-1, 0, 1], "cpu")
        changed_inputs = fresh.endpoint_input(perturbed, "joint_bone_velocity", [-1, 0, 1], "cpu")
        torch.testing.assert_close(inputs[:2], changed_inputs[:2], atol=0, rtol=0)
        torch.testing.assert_close(inputs[:, 6:, -1], torch.zeros_like(inputs[:, 6:, -1]))
        torch.testing.assert_close(inputs[:, 6:, :-1], inputs[:, :3, 1:] - inputs[:, :3, :-1])
        torch.testing.assert_close(inputs[:, 3:6, :, 2], inputs[:, :3, :, 2] - inputs[:, :3, :, 1])

    def test_causal_prefix_recording_reset_and_unmasked_chunk_match(self):
        torch.manual_seed(2)
        rng = np.random.default_rng(2)
        features = rng.normal(size=(87, 256)).astype(np.float32)
        rows = [{"start": 0, "stop": 33}, {"start": 33, "stop": 87}]
        model = fresh.make_model({"history": "long"}, {"hidden_dim": 8, "dropout": 0.2}, 256, 14).eval()
        full = fresh.head_outputs(model, features, rows, "cpu")
        streamed = fresh.head_outputs(model, features, rows, "cpu", streaming=True)
        fresh.assert_logits(full[0], streamed[0])
        np.testing.assert_allclose(full[1], streamed[1], atol=1e-5, rtol=1e-5)

        modified = features.copy()
        modified[:33] += 40
        modified[52:] -= 70
        changed = fresh.head_outputs(model, modified, rows, "cpu", streaming=True)
        self.assertFalse(np.array_equal(full[0][:33], changed[0][:33]))
        for actual, expected in zip(changed, full, strict=True):
            np.testing.assert_allclose(actual[33:52], expected[33:52], atol=1e-5, rtol=1e-5)

        labels = np.arange(len(features)) % 14
        boundaries = (np.arange(len(features)) % 19 == 0).astype(np.float32)
        chunks, weights = fresh.chunk_tensors(features, labels, boundaries, rows, model.memory_updates)
        self.assertEqual(weights.tolist(), [2, 1, 2, 2, 1])
        with torch.inference_mode():
            class_logits, boundary_logits = model(chunks[0])
        fresh.assert_logits(full[0], class_logits[chunks[-1]].numpy())
        np.testing.assert_allclose(full[1], boundary_logits[chunks[-1]].numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(chunks[1][chunks[-1]].numpy(), labels)

    @staticmethod
    def fit_fixture():
        rows, cursor = [], 0
        for i, name in enumerate(fresh.FIT_RECORDINGS):
            ends = np.arange(15, 76, 15, dtype=np.int64)
            truth = np.where(np.arange(76) < 23, -1, i % 13).astype(np.int64)
            labels, boundary = endpoint_targets(truth, ends, 13)
            rows.append({"recording": name, "role": "fit", "start": cursor,
                         "stop": cursor + len(ends), "labels": labels, "boundaries": boundary})
            cursor += len(ends)
        features = np.random.default_rng(3).normal(size=(cursor, 256)).astype(np.float32)
        return features, rows

    def test_ema_preserves_historical_raw_fit_and_checkpoint_rule(self):
        features, rows = self.fit_fixture()
        recipe = {"epochs": 3, "hidden_dim": 8, "dropout": 0.2, "batch_size": 4,
                  "learning_rate": 0.001, "weight_decay": 0.0001}
        seed = 177
        actual, history, receipt, mean, scale = fresh.fit_head(recipe, seed, features, rows, "cpu", 0.99)
        gradient = [row for row in rows if row["recording"] in fresh.GRADIENT_RECORDINGS]
        checkpoint = [row for row in rows if row["recording"] in fresh.CHECKPOINT_RECORDINGS]
        labels = np.concatenate([row["labels"] for row in rows])
        boundary = np.concatenate([row["boundaries"] for row in rows])
        calibration = [{"recording": "synthetic-only", "role": "evaluation", "start": len(features), "stop": len(features) + 1}]
        old_result, old_state, old_arrays = historical_fit(
            recipe, {"features": "current", "history": "long", "prior_strength": 0}, seed,
            (np.concatenate([features, features[:1]]), None, np.r_[labels, 13], np.r_[boundary, np.float32(0)]),
            [*rows, *calibration], (gradient, checkpoint, calibration),
        )
        np.testing.assert_array_equal(mean, old_arrays["feature_mean"])
        np.testing.assert_array_equal(scale, old_arrays["feature_scale"])
        self.assertEqual(receipt["best_epoch"]["raw"], old_result["best_epoch"])
        for previous, current in zip(old_result["history"], history, strict=True):
            self.assertEqual(previous["train_loss"], current["train_loss"])
            self.assertEqual(previous["checkpoint_loss"], current["raw_checkpoint_loss"])
        for key in old_state:
            torch.testing.assert_close(old_state[key], actual["raw"][key], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(actual["raw"][key], actual["ema"][key]) for key in old_state))
        self.assertEqual(
            receipt["best_epoch"]["ema"],
            min(history, key=lambda row: row["ema_checkpoint_loss"])["epoch"],
        )
        with self.assertRaisesRegex(ValueError, "scope"):
            fresh.fit_head(recipe, seed, features, [*rows, calibration[0]], "cpu", 0.99)

    def test_ema_shadow_starts_at_initial_weights_and_tracks_optimizer_updates(self):
        param = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            param.weight.fill_(2)
        ema = fresh.ModelEMA(param, 0.99)
        with torch.no_grad():
            param.weight.fill_(4)
        ema.update(param)
        torch.testing.assert_close(ema.shadow["weight"], torch.tensor([[2.02]]))
        with torch.no_grad():
            param.weight.fill_(7)
        ema.update(param)
        torch.testing.assert_close(ema.shadow["weight"], torch.tensor([[2.0698]]))
        torch.testing.assert_close(param.weight, torch.tensor([[7.0]]))

    @staticmethod
    def source_fixture():
        rows, receipts, cursor = [], {}, 0
        names = (*fresh.FIT_RECORDINGS, *fresh.CALIBRATION_RECORDINGS)
        for i, name in enumerate(names):
            calibration = name in fresh.CALIBRATION_RECORDINGS
            count = 1
            if i == 0:
                count = 12227 - (len(fresh.GRADIENT_RECORDINGS) - 1)
            elif name == fresh.CHECKPOINT_RECORDINGS[0]:
                count = 5929 - (len(fresh.CHECKPOINT_RECORDINGS) - 1)
            elif name == fresh.CALIBRATION_RECORDINGS[0]:
                count = 2090 - (len(fresh.CALIBRATION_RECORDINGS) - 1)
            rows.append({"recording": name, "subject": name[:3], "start": cursor, "stop": cursor + count,
                         "role": "evaluation" if calibration else "fit"})
            receipts[name] = {"updates": count, "stream_sha256": f"{i:064x}"}
            cursor += count
        manifest = {"recordings": rows, "rows": cursor, "class_count": 14, "background_id": 13,
                    "provenance": {"source_receipts": receipts, "protected_final_media_opened": False,
                                   "protected_final_arrays_opened": False}}
        roles = {"fit": fresh.GRADIENT_RECORDINGS, "checkpoint": fresh.CHECKPOINT_RECORDINGS,
                 "calibration": fresh.CALIBRATION_RECORDINGS}
        prepared = {"stride_frames": 15, "checkpoint_is_fit_internal": True,
                    "calibration_used_for_training_or_selection": False, "receipts": {}, "slices": {}}
        for role, role_names in roles.items():
            prepared[f"{role}_recordings"] = list(role_names)
            prepared["slices"][role] = []
            cursor = 0
            for name in role_names:
                stream = f"streams/{name}.npz"
                count = receipts[name]["updates"]
                prepared["slices"][role].append({"recording": name, "subject": name[:3],
                                                  "start": cursor, "stop": cursor + count, "stream": stream})
                prepared["receipts"][f"source_data/{stream}"] = {"sha256": receipts[name]["stream_sha256"]}
                cursor += count
        return manifest, prepared

    def test_manifest_rejects_split_timestamp_count_and_pair_receipt_drift(self):
        manifest, prepared = self.source_fixture()
        fresh.validate_manifest(manifest, prepared)
        drift = copy.deepcopy(manifest)
        drift["recordings"][-1]["recording"] = "P16_R01"
        with self.assertRaisesRegex(ValueError, "allowlist"):
            fresh.validate_manifest(drift, prepared)
        drift = copy.deepcopy(manifest)
        drift["recordings"][-1]["role"] = "fit"
        with self.assertRaisesRegex(ValueError, "role"):
            fresh.validate_manifest(drift, prepared)
        drift = copy.deepcopy(prepared)
        drift["slices"]["checkpoint"][0]["stop"] += 1
        with self.assertRaisesRegex(ValueError, "slices"):
            fresh.validate_manifest(manifest, drift)
        drift = copy.deepcopy(prepared)
        drift["receipts"]["source_data/streams/P01_R01.npz"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "disagree"):
            fresh.validate_manifest(manifest, drift)

    def test_fit_stream_loader_hash_dtype_and_allowlist(self):
        name = "P01_R01"
        row = {"recording": name, "subject": "P01", "role": "fit", "start": 0, "stop": 3}
        calibration = {"recording": "P13_R02", "subject": "P13", "role": "evaluation", "start": 3, "stop": 5}
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            stream_path = root / f"{fresh.STREAM_DIRECTORY}/{name}.npz"
            stream_path.parent.mkdir(parents=True)
            valid = dict(artifact_version=np.int64(1), recording=name, split="train",
                         window=np.int64(45), stride=np.int64(15), bvh_frame_time_seconds=np.float64(0.008),
                         bvh_decimation_step=np.int64(4), gt=np.r_[np.full(20, -1), np.full(26, 8)],
                         ends=np.array([15, 30, 45], dtype=np.int64))
            np.savez(stream_path, **valid)
            receipt = {"stream_sha256": sha256_file(stream_path), "bvh_decimation_step": 4,
                       "bvh_frame_time_seconds": 0.008}
            sources = fresh.Sources({}, {"recordings": [row, calibration],
                                         "provenance": {"source_receipts": {name: receipt}}}, {}, {}, {})
            with patch.object(fresh, "ROOT", root), patch.object(fresh, "FIT_RECORDINGS", (name,)):
                loaded = fresh.load_recordings(sources, "fit")
                self.assertEqual([x["recording"] for x in loaded], [name])
                np.testing.assert_array_equal(loaded[0]["labels"], [13, 8, 8])
                np.testing.assert_array_equal(loaded[0]["boundaries"], [0, 1, 0])
                np.savez(stream_path, **{**valid, "ends": valid["ends"].astype(np.float32)})
                with self.assertRaisesRegex(ValueError, "receipt changed"):
                    fresh.load_recordings(sources, "fit")
                receipt["stream_sha256"] = sha256_file(stream_path)
                with self.assertRaisesRegex(ValueError, "grid changed"):
                    fresh.load_recordings(sources, "fit")

    def test_write_once_and_tamper_refusal(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            directory = root / "unit"
            contract = {"partition": "fit"}
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with fresh.publish(directory) as staging:
                    (staging / "features.npy").write_bytes(b"partial")
                    raise RuntimeError("interrupted")
            self.assertFalse(directory.exists())
            with fresh.publish(directory) as staging:
                (staging / "features.npy").write_bytes(b"features")
                fresh.write_unit(staging, contract, ("features.npy",))
            fresh.read_unit(directory, contract, ("features.npy",))
            with self.assertRaisesRegex(ValueError, "provenance"):
                fresh.read_unit(directory, {"partition": "evaluation"}, ("features.npy",))
            with self.assertRaises(FileExistsError):
                with fresh.publish(directory):
                    pass
            (directory / "features.npy").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                fresh.read_unit(directory, contract, ("features.npy",))
            path = root / "lock.json"
            fresh.ensure_json(path, contract)
            fresh.ensure_json(path, contract)
            with self.assertRaisesRegex(ValueError, "frozen contract changed"):
                fresh.ensure_json(path, {"partition": "evaluation"})

    def test_cli_calibration_stages_stop_before_any_calibration_access(self):
        manifest, _ = self.source_fixture()
        endpoints = {key: {"family": key.rsplit("_s", 1)[0], "seed": int(key[-1])}
                     for key in fresh.ENCODER_KEYS}
        sources = fresh.Sources({}, manifest, {}, endpoints, {})
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            with (patch.object(fresh, "ROOT", root), patch.object(fresh, "inspect_sources", return_value=sources),
                  patch.object(torch, "set_num_interop_threads"),
                  patch.object(fresh, "verify_stream_hashes") as streams,
                  patch.object(fresh, "cache_partition") as cache,
                  patch.object(fresh, "replay") as replay,
                  patch.object(fresh, "verify") as verify):
                with patch.object(sys, "argv", ["fresh", "cache-fit", "--threads", "1"]):
                    fresh.main()
                sources_hashes = sources.hashes
                sources.hashes = {"source": "tampered"}
                with patch.object(sys, "argv", ["fresh", "train", "--threads", "1"]):
                    with self.assertRaisesRegex(ValueError, "changed plan lock"):
                        fresh.main()
                sources.hashes = sources_hashes
                for stage in ("cache-evaluation", "replay", "verify"):
                    with patch.object(sys, "argv", ["fresh", stage, "--threads", "1"]):
                        with self.assertRaisesRegex(ValueError, "complete frozen fit lock"):
                            fresh.main()
                streams.assert_called_once_with(sources, "fit")
                cache.assert_called_once()
                replay.assert_not_called()
                verify.assert_not_called()

    def test_paired_report_uses_seed_matching_and_probability_ensemble(self):
        rows = []
        for i, name in enumerate(("P13_R02", "P14_R01", "P14_R02")):
            truth = np.repeat(np.array([2, 3, 8, 9], dtype=np.int64), 30)
            ends = np.arange(15, len(truth), 15)
            labels, _ = endpoint_targets(truth, ends, 13)
            rows.append({"recording": name, "subject": name[:3], "start": i * len(ends),
                         "stop": (i + 1) * len(ends), "truth": truth, "ends": ends,
                         "labels": labels, "segments": fresh.timeline_to_segments(truth), "fps": 30.0})
        outputs = fresh.row_coordinates(rows)
        targets = [2, 3, 8, 9]
        results = {}
        for members in fresh.ensemble_keys().values():
            for key in members:
                logits = np.zeros((len(outputs["labels"]), 14), dtype=np.float32)
                labels = outputs["labels"] if key.startswith("joint_bone_velocity") else np.full(len(logits), 13)
                logits[np.arange(len(logits)), labels] = 3
                outputs[f"{key}_logits"] = logits
                outputs[f"{key}_labels"] = logits.argmax(axis=1)
                results[key] = fresh.score_labels(rows, outputs[f"{key}_labels"], targets)
        for name, members in fresh.ensemble_keys().items():
            self.assertEqual(len(members), 9)
            probabilities = fresh.mean_probability(outputs, members)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
            results[name] = fresh.score_labels(rows, probabilities.argmax(axis=1), targets)
        report = {"comparisons": fresh.comparisons(results, targets)}
        primary = report["comparisons"]["primary_motion_minus_joint_raw"]
        self.assertEqual(len(primary["paired_differences"]), 9)
        self.assertEqual(primary["mean_paired_target_macro_f1"], 1.0)
        fresh.verify_pairwise(report, outputs, rows, targets)
        primary["paired_differences"][0]["leave_one_recording_out_target_macro_f1"]["P13_R02"] = 0.1
        with self.assertRaises(AssertionError):
            fresh.verify_pairwise(report, outputs, rows, targets)

    def test_synthetic_fit_lock_replay_and_verifier_round_trip(self):
        features, fit_rows = self.fit_fixture()
        recipe = {"epochs": 1, "hidden_dim": 8, "dropout": 0.2, "batch_size": 8,
                  "learning_rate": 0.001, "weight_decay": 0.0001}
        plan = {"fit_recipe": recipe, "ema_decay": 0.99, "target_classes": [2, 3, 8, 9],
                "scope": "synthetic-only"}
        evaluation = []
        cursor = 0
        for name in fresh.CALIBRATION_RECORDINGS:
            truth = np.repeat(np.array([2, 3, 8, 9], dtype=np.int64), 30)
            ends = np.arange(15, len(truth), 15)
            labels, _ = endpoint_targets(truth, ends, 13)
            evaluation.append({"recording": name, "subject": name[:3], "start": cursor,
                               "stop": cursor + len(ends), "truth": truth, "ends": ends,
                               "labels": labels, "segments": fresh.timeline_to_segments(truth), "fps": 30.0})
            cursor += len(ends)
        manifest_rows = [
            {name: row[name] for name in ("recording", "start", "stop")} for row in fit_rows
        ] + [
            {"recording": row["recording"], "start": row["start"] + len(features), "stop": row["stop"] + len(features)}
            for row in evaluation
        ]
        receipts = {row["recording"]: {"stream_sha256": "fixture"} for row in manifest_rows}
        sources = fresh.Sources(plan, {"recordings": manifest_rows, "provenance": {"source_receipts": receipts}},
                                {}, {key: {"key": key} for key in fresh.ENCODER_KEYS}, {})
        plan_hash = "synthetic-plan"
        fake_runtime = {"device": "cpu"}

        def write_cache(out, partition, values, lock_hash):
            for key in fresh.ENCODER_KEYS:
                contract = fresh.cache_contract(sources, key, partition, plan_hash, lock_hash)
                selected = fresh.sample_indices(contract["rows"]).tolist()
                with fresh.publish(out / f"cache-{partition}" / key) as staging:
                    np.save(staging / "features.npy", values, allow_pickle=False)
                    fresh.write_unit(
                        staging, contract, fresh.CACHE_FILES, runtime=fake_runtime,
                        endpoint_reconstruction={"global_rows": selected, "count": len(selected),
                                                 "labels_equal": True, "max_abs_logit_difference": 0.0},
                    )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            args = SimpleNamespace(out=out, device="cpu")
            write_cache(out, "fit", features, None)
            with self.assertRaisesRegex(ValueError, r"missing=.*joint_s0_h177"):
                fresh.fit_matrix(out, sources, plan_hash)
            with (patch.object(fresh, "runtime", return_value=fake_runtime),
                  patch.object(fresh, "load_recordings", side_effect=lambda _, role: fit_rows if role == "fit" else evaluation),
                  patch.object(fresh, "CALIBRATION_ROWS", cursor),
                  patch.object(fresh, "check_observability"),
                  patch.object(fresh, "verify_endpoint_archive", return_value={"fixture": True}),
                  patch("builtins.print")):
                fresh.train_heads(args, sources, fresh.ENCODER_KEYS, plan_hash)
                fresh.train_heads(args, sources, fresh.ENCODER_KEYS, plan_hash)
                fresh.ensure_json(out / "fit-lock.json", fresh.fit_matrix(out, sources, plan_hash, inspect_normalization=True))
                lock_hash = fresh.get_fit_lock(out, sources, plan_hash)
                write_cache(out, "evaluation", features[:cursor], lock_hash)
                fresh.replay(args, sources, plan_hash, lock_hash)
                fresh.verify(args, sources, plan_hash, lock_hash)
            verification = fresh.read_json(out / "verification.json")
            self.assertEqual(len(verification["verified_heads"]), 36)
            self.assertEqual(len(verification["verified_ensembles"]), 4)
            self.assertTrue(verification["verified_independent_metrics"])
            (out / "heads/joint_s0_h177/raw.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                fresh.get_fit_lock(out, sources, plan_hash)


if __name__ == "__main__":
    unittest.main()
