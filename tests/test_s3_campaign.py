import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from s3_campaign import (
    CALIBRATION_RECORDINGS,
    CALIBRATION_SUBJECTS,
    CHECKPOINT_RECORDINGS,
    FIT_SUBJECTS,
    FIT_RECORDINGS,
    FUSION_CHECKS,
    FUSION_CONDITIONS,
    FUSION_RECIPE,
    SEEDS,
    TARGET_CLASSES,
    TARGET_FAMILIES,
    ContractError,
    baseline_gate,
    build_fusion_input,
    build_temporal_input,
    prepare,
    training_command,
    validate_fusion_seed_result,
)


def receipt(path):
    return {
        "path": path.name,
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class S3CampaignTests(unittest.TestCase):
    def source_fixture(self, root):
        rows = []
        for index, recording in enumerate(
            (*FIT_RECORDINGS, *CALIBRATION_RECORDINGS)
        ):
            path = root / f"{recording}.npz"
            count = 2
            np.savez(
                path,
                X=np.full((count, 3, 4, 2), index, dtype=np.float32),
                y=np.asarray([2, 3], dtype=np.int64),
                appearance=np.full((count, 3), index, dtype=np.float32),
                boundary=np.asarray([0.0, 1.0], dtype=np.float32),
                availability=np.ones(count, dtype=np.uint8),
                fresh=np.ones(count, dtype=np.uint8),
            )
            stream = root / f"{recording}.stream.npz"
            np.savez(
                stream,
                gt=np.asarray([2, 3], dtype=np.int64),
                ends=np.asarray([0, 1], dtype=np.int64),
            )
            rows.append({
                "recording": recording,
                **receipt(path),
                "stream_path": stream.name,
                "stream_size": stream.stat().st_size,
                "stream_sha256": hashlib.sha256(stream.read_bytes()).hexdigest(),
            })
        parents = root / "parents.json"
        parents.write_text(json.dumps({"parents": [-1, 0], "center": 0}))
        classes = root / "classes.json"
        classes.write_text(json.dumps([f"class_{index}" for index in range(10)]))
        verb_groups = root / "verb_groups.json"
        verb_groups.write_text("{}")
        manifest = {
            "recordings": rows,
            "parents": receipt(parents),
            "classes": receipt(classes),
            "verb_groups": receipt(verb_groups),
            "stride_frames": 15,
            "appearance_contract": "causal_localized_cls_same_update",
        }
        manifest_path = root / "source.json"
        manifest_path.write_text(json.dumps(manifest))
        return manifest_path

    def test_prepare_uses_exact_allowlist_and_fit_internal_checkpoint(self):
        self.assertEqual(SEEDS, (0, 1, 2))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_manifest = self.source_fixture(root)
            output = root / "prepared"
            contract = prepare(root, source_manifest, output)
            self.assertEqual(
                contract["checkpoint_recordings"], list(CHECKPOINT_RECORDINGS)
            )
            self.assertTrue(
                set(contract["checkpoint_recordings"]) < set(FIT_RECORDINGS)
            )
            self.assertTrue(
                set(contract["fit_recordings"]).isdisjoint(
                    contract["checkpoint_recordings"]
                )
            )
            self.assertEqual(
                contract["calibration_recordings"],
                list(CALIBRATION_RECORDINGS),
            )
            self.assertFalse(
                contract["calibration_used_for_training_or_selection"]
            )
            with np.load(output / "training/train.npz") as train:
                self.assertEqual(
                    len(train["y"]),
                    2 * (len(FIT_RECORDINGS) - len(CHECKPOINT_RECORDINGS)),
                )
            with np.load(output / "training/val.npz") as checkpoint:
                self.assertEqual(
                    len(checkpoint["y"]), 2 * len(CHECKPOINT_RECORDINGS)
                )

    def test_manifest_must_be_exact_and_receipted_before_arrays_are_opened(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_manifest = self.source_fixture(root)
            manifest = json.loads(source_manifest.read_text())
            manifest["recordings"][0]["recording"] = "P02_R01"
            source_manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ContractError, "allowlist"):
                prepare(root, source_manifest, root / "prepared")

    def test_training_command_binds_true_s3_resume_and_stopping_contract(self):
        command = training_command(
            Path("/prepared"), Path("/runs/seed_1"), 1, "cuda:2"
        )
        joined = " ".join(command)
        self.assertIn("--skeleton-streams joint,bone,vel", joined)
        self.assertIn("--stream-format 3d", joined)
        self.assertIn("--epochs 60", joined)
        self.assertIn("--min-epochs 15", joined)
        self.assertIn("--early-stopping-patience 10", joined)
        self.assertIn("--save-state", command)
        self.assertIn("--device cuda:2", joined)
        self.assertIn("--seed 1", joined)
        with self.assertRaises(ContractError):
            training_command(Path("/p"), Path("/o"), 3, "cuda:0")

    def test_temporal_input_is_seed_bound_and_keeps_calibration_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "prepared"
            contract = prepare(
                root, self.source_fixture(root), prepared
            )
            rows = sum(
                row["stop"] - row["start"]
                for row in contract["slices"]["screen"]
            )
            train_rows = sum(
                row["stop"] - row["start"]
                for row in contract["slices"]["fit"]
            )
            val_rows = sum(
                row["stop"] - row["start"]
                for row in contract["slices"]["checkpoint"]
            )
            cache = root / "cache.npz"
            np.savez(
                cache,
                seed=np.asarray(2),
                embeddings=np.zeros((rows, 256), dtype=np.float32),
                y=np.zeros(rows, dtype=np.int64),
                boundary=np.zeros(rows, dtype=np.float32),
                train_embeddings=np.zeros((train_rows, 256), dtype=np.float32),
                train_y=np.zeros(train_rows, dtype=np.int64),
                train_boundary=np.zeros(train_rows, dtype=np.float32),
                val_embeddings=np.zeros((val_rows, 256), dtype=np.float32),
                val_y=np.zeros(val_rows, dtype=np.int64),
                val_boundary=np.zeros(val_rows, dtype=np.float32),
            )
            endpoint = root / "endpoint"
            endpoint.mkdir()
            (endpoint / "best.pt").write_bytes(b"best")
            (endpoint / "config.json").write_text('{"seed":2}')
            output = root / "temporal"
            build_temporal_input(prepared, cache, endpoint, output, 2)
            index = json.loads((output / "sequence_index.json").read_text())
            self.assertEqual(
                set(index["splits"]),
                {"train", "val", "calibration", "screen"},
            )
            with np.load(output / "calibration.npz") as values:
                self.assertEqual(
                    len(values["y"]),
                    2 * len(CALIBRATION_RECORDINGS),
                )
            embedding = json.loads(
                (output / "embedding_config.json").read_text()
            )
            self.assertEqual(embedding["s3_seed"], 2)
            self.assertFalse(embedding["protected_final_opened"])

    def test_baseline_gate_binds_each_seed_and_all_required_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = root / "candidates"
            references = root / "references"
            freezes = root / "freezes"
            candidates.mkdir()
            references.mkdir()
            freezes.mkdir()
            metrics = {
                "frame_accuracy": 0.6,
                "frame_macro_f1": 0.4,
                "f1_50": 0.5,
                "edit_score": 65.0,
                "background_false_positive_rate": 0.4,
                "short_action_recall": 0.5,
                "target_macro_f1": 0.4,
                "per_class_f1": {str(item): 0.4 for item in TARGET_CLASSES},
                "by_subject": {
                    subject: {"target_macro_f1": 0.4}
                    for subject in CALIBRATION_SUBJECTS
                },
            }
            for seed in SEEDS:
                freeze = freezes / f"seed_{seed}.json"
                freeze.write_text(json.dumps({"seed": seed}))
                common = {
                    "artifact_version": 1,
                    "evaluation_role": "calibration",
                    "split": "calibration",
                    "seed": seed,
                    "protected_final_opened": False,
                    "subjects": list(CALIBRATION_SUBJECTS),
                    "target_class_ids": list(TARGET_CLASSES),
                    "metrics": metrics,
                }
                reference = deepcopy(common)
                reference["winner_freeze_sha256"] = None
                (references / f"seed{seed}.json").write_text(
                    json.dumps(reference)
                )
                candidate = deepcopy(common)
                candidate["s3_freeze_sha256"] = hashlib.sha256(
                    freeze.read_bytes()
                ).hexdigest()
                (candidates / f"seed_{seed}.json").write_text(
                    json.dumps(candidate)
                )
            result = baseline_gate(
                candidates, references, freezes, root / "gate.json"
            )
            self.assertTrue(result["eligible_all_seeds"])
            self.assertTrue(
                all(row["eligible"] for row in result["seeds"])
            )

    def test_fusion_input_binds_one_frozen_temporal_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "prepared"
            source_manifest = self.source_fixture(root)
            contract = prepare(root, source_manifest, prepared)
            rows = len(contract["slices"]["screen"]) * 2
            cache = root / "temporal_seed_1.npz"
            probabilities = np.zeros((rows, 10), dtype=np.float32)
            probabilities[:, 3] = 1
            np.savez(
                cache,
                seed=np.asarray(1),
                probabilities=probabilities,
                boundary_probabilities=np.zeros(rows, dtype=np.float32),
                y=np.tile([2, 3], rows // 2),
                appearance=np.zeros((rows, 3), dtype=np.float32),
                availability=np.ones(rows, dtype=np.uint8),
                fresh=np.ones(rows, dtype=np.uint8),
            )
            freeze = root / "freeze.json"
            freeze.write_text(json.dumps({
                "seed": 1,
                "temporal_cache_sha256": hashlib.sha256(
                    cache.read_bytes()
                ).hexdigest(),
            }))
            output = root / "fusion"
            manifest = build_fusion_input(
                prepared, cache, freeze, output, 1
            )
            self.assertEqual(
                manifest["s3_contract"],
                "frozen_true_s3_temporal_seed",
            )
            values = np.fromfile(
                output / "skeleton_probabilities.f32", dtype="<f4"
            ).reshape(rows, 10)
            np.testing.assert_allclose(values[:, 3], 1)
            with self.assertRaises(FileExistsError):
                build_fusion_input(prepared, cache, freeze, output, 1)

    def test_fusion_validation_rejects_missing_control_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_directory = root / "fusion"
            input_directory.mkdir()
            receipts = {}
            for name in (
                "labels.i32",
                "skeleton_probabilities.f32",
                "appearance_features.f32",
                "boundary_probabilities.f32",
                "availability.u8",
                "fresh.u8",
            ):
                path = input_directory / name
                path.write_bytes(b"x")
                receipts[name] = hashlib.sha256(b"x").hexdigest()
            manifest = {
                "version": 1,
                "appearance_contract": "causal_localized_cls_same_update",
                "skeleton_contract": "frozen_family_mass_and_timing",
                "s3_contract": "frozen_true_s3_temporal_seed",
                "s3_seed": 0,
                "seed_freeze_sha256": "0" * 64,
                "rows": 1,
                "class_count": 10,
                "appearance_dimensions": 1,
                "background_id": 0,
                "recordings": [],
                "receipts": receipts,
                "s3_cache_sha256": "0" * 64,
            }
            (input_directory / "manifest.json").write_text(json.dumps(manifest))
            report = {
                "artifact_version": 1,
                "experiment": "localized_appearance_skeleton_screen",
                "protocol": {
                    "evaluation_used_for_training_or_selection": False
                },
                "input": {
                    "manifest_sha256": hashlib.sha256(
                        (input_directory / "manifest.json").read_bytes()
                    ).hexdigest()
                },
                "seeds": [{"seed": 0}],
                "acceptance_passed_all_seeds": False,
            }
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ContractError, "contract drifted"):
                validate_fusion_seed_result(input_directory, report_path, 0)

    def test_fusion_validation_accepts_only_the_complete_control_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_directory = root / "fusion"
            input_directory.mkdir()
            receipts = {}
            for name in (
                "labels.i32",
                "skeleton_probabilities.f32",
                "appearance_features.f32",
                "boundary_probabilities.f32",
                "availability.u8",
                "fresh.u8",
            ):
                path = input_directory / name
                path.write_bytes(b"x")
                receipts[name] = hashlib.sha256(b"x").hexdigest()
            manifest = {
                "version": 1,
                "appearance_contract": "causal_localized_cls_same_update",
                "skeleton_contract": "frozen_family_mass_and_timing",
                "s3_contract": "frozen_true_s3_temporal_seed",
                "s3_seed": 0,
                "seed_freeze_sha256": "0" * 64,
                "rows": 1,
                "class_count": 10,
                "appearance_dimensions": 1,
                "background_id": 0,
                "recordings": [],
                "receipts": receipts,
                "s3_cache_sha256": "0" * 64,
            }
            manifest_path = input_directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            metric = {
                "frame_accuracy": 0.5,
                "global_macro_f1": 0.4,
                "f1_at_50": 0.3,
                "edit": 50.0,
                "background_false_positive_rate": 0.1,
                "latency_proxy_seconds": None,
                "target_macro_f1": 0.2,
                "target_per_class": {
                    str(item): 0.2 for item in TARGET_CLASSES
                },
                "per_subject_target_macro_f1": {
                    item: 0.2 for item in CALIBRATION_SUBJECTS
                },
            }
            acceptance = {
                "passed": False,
                "checks": {
                    name: name == "exact_missing_fallback"
                    for name in FUSION_CHECKS
                },
                "deltas": {
                    "target_macro_f1": 0.0,
                    "global_macro_f1": 0.0,
                    "edit": 0.0,
                    "per_subject_target_macro_f1": {
                        item: 0.0 for item in CALIBRATION_SUBJECTS
                    },
                },
                "family_confusion_reduction": {
                    name: {
                        "skeleton_errors": 1,
                        "fused_errors": 1,
                        "reduction": 0.0,
                    }
                    for name in ("2_8", "3_9")
                },
            }
            report = {
                "artifact_version": 1,
                "experiment": "localized_appearance_skeleton_screen",
                "protocol": {
                    "target_class_ids": list(TARGET_CLASSES),
                    "families": TARGET_FAMILIES,
                    "fit_subjects": list(FIT_SUBJECTS),
                    "evaluation_subjects": list(CALIBRATION_SUBJECTS),
                    "recordings": [*FIT_RECORDINGS, *CALIBRATION_RECORDINGS],
                    "seeds": [0],
                    "evaluation_used_for_training_or_selection": False,
                },
                "recipe": FUSION_RECIPE,
                "input": {
                    "manifest_sha256": hashlib.sha256(
                        manifest_path.read_bytes()
                    ).hexdigest(),
                    "receipts": receipts,
                    "rows": 1,
                    "class_count": 10,
                    "appearance_dimensions": 1,
                    "cadence_seconds": None,
                },
                "seeds": [
                    {
                        "seed": 0,
                        "reports": {
                            condition: deepcopy(metric)
                            for condition in FUSION_CONDITIONS
                        },
                        "acceptance": deepcopy(acceptance),
                    }
                ],
                "acceptance_passed_all_seeds": False,
            }
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))
            validate_fusion_seed_result(input_directory, report_path, 0)

            del report["seeds"][0]["reports"]["wrong_object"]
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ContractError, "control set drifted"):
                validate_fusion_seed_result(input_directory, report_path, 0)


if __name__ == "__main__":
    unittest.main()
