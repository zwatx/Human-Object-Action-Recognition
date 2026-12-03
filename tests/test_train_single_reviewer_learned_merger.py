import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_single_reviewer_learned_merger import (
    boundary_signal,
    canonical_json,
    deterministic_npz,
    inner_recording_split,
    promotion_policy,
    recording_slices,
    shuffled_within_recording,
    subject_disjoint_folds,
    verify_inputs,
    wrong_object_control,
)
from har.reliability_fusion import CausalFactorizedReliabilityStacker


class InputSafetyTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        files = {
            "manifest": root / "outputs/oof_prediction_cache_phase32_clean_s0_v2/expert_predictions.manifest.json",
            "npz": root / "outputs/oof_prediction_cache_phase32_clean_s0_v2/expert_predictions.npz",
            "evidence": root / "outputs/g2_public_v3/private/observation_evidence_v1.json",
            "primary": root / "outputs/g2_public_v3/private/completed_observations/primary.json",
        }
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        files["npz"].write_bytes(b"npz")
        files["evidence"].write_bytes(b"evidence")
        files["primary"].write_bytes(b"primary")
        manifest = {
            "manifest_sha256": "", "protected_final_included": False,
            "scientific_provenance_eligible": True, "merger_training_justified": False,
            "npz_sha256": hashlib.sha256(b"npz").hexdigest(), "rows": 3357,
            "expert_influence_subjects_by_fold": {"held_P15": {}, "held_P16": {}},
        }
        unsigned = dict(manifest)
        unsigned.pop("manifest_sha256")
        manifest["manifest_sha256"] = hashlib.sha256(canonical_json(unsigned)).hexdigest()
        files["manifest"].write_bytes(canonical_json(manifest))
        protocol = root / "protocol.json"
        hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
        protocol.write_bytes(canonical_json({
            "single_reviewer_waiver": True, "user_training_authorized": True,
            "merger_training_justified": True, "protected_final_accessed": False,
            "accepted_inputs": {
                "expert_predictions_manifest": {"sha256": hashes["manifest"]},
                "expert_predictions_npz": {"sha256": hashes["npz"]},
                "observation_evidence": {"sha256": hashes["evidence"]},
                "primary_observations": {"sha256": hashes["primary"]},
            },
        }))
        expected = {**hashes, "declared_manifest": manifest["manifest_sha256"]}
        return root, protocol, expected, files

    def test_hash_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root, protocol, expected, _ = self.fixture(directory)
            expected["npz"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_inputs(root, protocol, expected)

    def test_protected_final_and_rejected_cache_rejected_before_npz_open(self):
        for field, value, message in (
            ("protected_final_included", True, "protected-final"),
            ("scientific_provenance_eligible", False, "rejected cache"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root, protocol, expected, files = self.fixture(directory)
                manifest = json.loads(files["manifest"].read_text())
                manifest[field] = value
                unsigned = dict(manifest)
                unsigned.pop("manifest_sha256")
                manifest["manifest_sha256"] = hashlib.sha256(canonical_json(unsigned)).hexdigest()
                files["manifest"].write_bytes(canonical_json(manifest))
                expected["manifest"] = hashlib.sha256(files["manifest"].read_bytes()).hexdigest()
                expected["declared_manifest"] = manifest["manifest_sha256"]
                data = json.loads(protocol.read_text())
                data["accepted_inputs"]["expert_predictions_manifest"]["sha256"] = expected["manifest"]
                protocol.write_bytes(canonical_json(data))
                with self.assertRaisesRegex(ValueError, message):
                    verify_inputs(root, protocol, expected)


class SplitAndControlTests(unittest.TestCase):
    def test_subject_and_recording_disjoint_splits(self):
        self.assertEqual(subject_disjoint_folds(np.array(["P15", "P16"])),
                         (("P15", "P16"), ("P16", "P15")))
        train, val = inner_recording_split("P15", np.array(["P15_R01", "P15_R02", "P16_R01"]))
        self.assertFalse(set(train) & set(val))
        self.assertTrue(all(name.startswith("P15_") for name in train + val))

    def test_recording_shuffle_is_confined_and_boundary_is_causal(self):
        recordings = np.array(["a", "a", "a", "b", "b"])
        values = np.arange(10).reshape(5, 2)
        shuffled = shuffled_within_recording(values, recordings)
        for _, rows in recording_slices(recordings):
            self.assertEqual({tuple(x) for x in shuffled[rows]}, {tuple(x) for x in values[rows]})
        skeleton = np.eye(5, dtype=np.float32)
        original = boundary_signal(skeleton, recordings)
        changed = skeleton.copy()
        changed[3:] = changed[3:][::-1]
        self.assertTrue(np.array_equal(original[:3], boundary_signal(changed, recordings)[:3]))
        self.assertEqual(original[0], 0)
        self.assertEqual(original[3], 0)

    def test_wrong_object_control_uses_opposite_target_class(self):
        data = {
            "object": np.arange(24).reshape(6, 4),
            "label": np.array([2, 8, 3, 9, 0, 0]),
        }
        rows = np.arange(6)
        controlled = wrong_object_control(data, rows)
        self.assertTrue(np.array_equal(controlled[0], data["object"][1]))
        self.assertTrue(np.array_equal(controlled[1], data["object"][0]))
        self.assertTrue(np.array_equal(controlled[2], data["object"][3]))
        self.assertTrue(np.array_equal(controlled[3], data["object"][2]))
        self.assertTrue(np.array_equal(controlled[4:], data["object"][4:]))

    def test_causality_and_exact_fallback(self):
        torch.manual_seed(1)
        model = CausalFactorizedReliabilityStacker(((0, 1), (2, 3)))
        skeleton = torch.softmax(torch.randn(1, 7, 4), 2)
        obj = torch.softmax(torch.randn(1, 7, 4), 2)
        boundary = torch.rand(1, 7)
        valid = torch.ones(1, 7, dtype=torch.bool)
        quality = torch.ones(1, 7)
        with torch.no_grad():
            original = model(skeleton, obj, boundary, valid, valid, quality)[0]
            changed = obj.clone()
            changed[:, 4:] = torch.flip(changed[:, 4:], (1,))
            perturbed = model(skeleton, changed, boundary, valid, valid, quality)[0]
            missing = model(skeleton, obj, boundary, torch.zeros_like(valid), valid, quality)[0]
            stale = model(skeleton, obj, boundary, valid, torch.zeros_like(valid), quality)[0]
        self.assertTrue(torch.equal(original[:, :4], perturbed[:, :4]))
        self.assertTrue(torch.equal(missing, skeleton))
        self.assertTrue(torch.equal(stale, skeleton))

    def test_deterministic_output(self):
        arrays = {"b": np.arange(3), "a": np.eye(2)}
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "1.npz", Path(directory) / "2.npz"
            deterministic_npz(first, arrays)
            deterministic_npz(second, arrays)
            self.assertEqual(first.read_bytes(), second.read_bytes())


class DecisionTests(unittest.TestCase):
    def metrics(self, accuracy, macro):
        return {"target_accuracy": accuracy, "target_macro_f1_supported": macro}

    def test_accuracy_promotion_with_macro_tradeoff(self):
        learned = self.metrics(.81, .70)
        skeleton = self.metrics(.78, .72)
        average = self.metrics(.80, .71)
        folds = [{"learned": learned, "skeleton": skeleton, "fixed_average": average}]
        result = promotion_policy(learned, skeleton, average, folds)
        self.assertTrue(result["promotion"])
        self.assertTrue(result["accuracy_candidate"])
        self.assertTrue(result["macro_f1_tradeoff"])

    def test_no_promotion_without_fixed_average_gain(self):
        learned = self.metrics(.80, .75)
        skeleton = self.metrics(.78, .72)
        average = self.metrics(.80, .74)
        folds = [{"learned": learned, "skeleton": skeleton, "fixed_average": average}]
        self.assertFalse(promotion_policy(learned, skeleton, average, folds)["promotion"])


if __name__ == "__main__":
    unittest.main()
