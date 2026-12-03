import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from build_phase38_oos_prediction_cache import (
    EXPECTED_HASHES,
    build_cache,
    reconstruct_rgb_logits,
)
from har.prediction_cache import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    load_prediction_cache,
    save_prediction_cache,
    validate_prediction_cache,
)
from tests.local_evidence import require_local_evidence


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phase16_fusion_s0"
RGB_RUN = ROOT / "outputs/phase38/target_fusion_smoke_s0"


def valid_cache():
    subjects = np.asarray(["P13", "P13", "P14"])
    arrays = {
        "subject": subjects,
        "recording": np.asarray(["P13_R1", "P13_R1", "P14_R1"]),
        "causal_update_ordinal": np.asarray([0, 1, 0], dtype=np.int64),
        "window_position": np.asarray([0, 1, 2], dtype=np.int64),
        "split": np.asarray(["calibration"] * 3),
        "fold": np.asarray(["held_P13", "held_P13", "held_P14"]),
        "sequence_id": np.asarray(["P13_R1", "P13_R1", "P14_R1"]),
        "sequence_start": np.asarray([0, 0, 2], dtype=np.int64),
        "sequence_stop": np.asarray([2, 2, 3], dtype=np.int64),
        "label": np.asarray([0, 1, 0], dtype=np.int64),
        "skeleton_raw_logits": np.zeros((3, 2), dtype=np.float32),
        "skeleton_calibrated_logits": np.zeros((3, 2), dtype=np.float32),
        "object_raw_logits": np.zeros((3, 2), dtype=np.float32),
        "object_calibrated_logits": np.zeros((3, 2), dtype=np.float32),
        "object_available": np.asarray([True, True, False]),
        "object_fresh": np.asarray([True, False, False]),
        "object_quality": np.asarray([1, 0, 0], dtype=np.float32),
    }
    roles = {
        "gradient_fit_subjects": ["P01"],
        "checkpoint_selection_subjects": ["P15"],
        "calibration_subjects": [],
    }
    manifest = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "class_names": ["a", "b"],
        "expert_influence_subjects_by_fold": {
            "held_P13": {
                "skeleton": {**roles, "calibration_subjects": ["P14"]},
                "object": {**roles, "checkpoint_selection_subjects": [],
                           "calibration_subjects": ["P14"]},
            },
            "held_P14": {
                "skeleton": {**roles, "calibration_subjects": ["P13"]},
                "object": {**roles, "checkpoint_selection_subjects": [],
                           "calibration_subjects": ["P13"]},
            },
        },
        "source_hashes": {"data": "a" * 64},
        "checkpoint_hashes": {"skeleton": "b" * 64, "object": "c" * 64},
        "checkpoint_config_hashes": {
            "skeleton_endpoint": "d" * 64,
            "skeleton_temporal": "e" * 64,
            "object": "f" * 64,
        },
        "expert_protocol_evidence_by_fold": {
            fold: {
                "skeleton": {
                    "protocol_id": "inhard_subject_dev_v2",
                    "protocol_evidence_kind": "declared_clean_protocol",
                    "checkpoint_role": "calibration",
                    "selection_used_for_training_or_checkpointing": False,
                    "protected_final_used": False,
                    "config_evidence": {
                        "endpoint": "d" * 64,
                        "temporal": "e" * 64,
                    },
                },
                "object": {
                    "protocol_id": None,
                    "protocol_evidence_kind": (
                        "declared_subject_partition_and_exclusion_fields"
                    ),
                    "checkpoint_role": "calibration",
                    "selection_used_for_training_or_checkpointing": False,
                    "protected_final_used": False,
                    "config_evidence": {"rgb": "f" * 64},
                },
            }
            for fold in ("held_P13", "held_P14")
        },
        "timing": {
            "field": "causal_update_ordinal",
            "unit": "update",
            "derivation": "zero_based_position_within_complete_recording",
        },
        "object_quality": {
            "field": "object_quality",
            "derivation": "binary_conjunction_of_object_available_and_object_fresh",
            "independent_detector_score": False,
        },
        "scientific_provenance_eligible": True,
        "merger_training_justified": False,
        "protected_final_included": False,
    }
    return arrays, manifest


class StrictCacheSchemaTests(unittest.TestCase):
    def test_each_expert_influence_role_rejects_held_subject(self):
        for expert in ("skeleton", "object"):
            for role in (
                "gradient_fit_subjects",
                "checkpoint_selection_subjects",
                "calibration_subjects",
            ):
                arrays, manifest = valid_cache()
                manifest["expert_influence_subjects_by_fold"]["held_P13"][expert][
                    role
                ].append("P13")
                with self.subTest(expert=expert, role=role), self.assertRaisesRegex(
                    ValueError, role
                ):
                    validate_prediction_cache(arrays, manifest)

    def test_cross_fitted_calibration_provenance(self):
        arrays, manifest = valid_cache()
        validate_prediction_cache(arrays, manifest)
        for held, calibrator in (("P13", "P14"), ("P14", "P13")):
            fold = manifest["expert_influence_subjects_by_fold"][f"held_{held}"]
            self.assertEqual(fold["skeleton"]["calibration_subjects"], [calibrator])
            self.assertEqual(fold["object"]["calibration_subjects"], [calibrator])

    def test_explicit_quality_and_ordinal_contracts(self):
        for key in ("timing", "object_quality"):
            arrays, manifest = valid_cache()
            del manifest[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_prediction_cache(arrays, manifest)

    def test_schema_v2_requires_provenance_without_merger_training_permission(self):
        for field, value in (
            ("scientific_provenance_eligible", None),
            ("scientific_provenance_eligible", False),
            ("merger_training_justified", None),
            ("merger_training_justified", True),
            ("scientific_training_eligible", True),
        ):
            arrays, manifest = valid_cache()
            if value is None:
                del manifest[field]
            else:
                manifest[field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                ValueError, "provenance eligibility|merger training"
            ):
                validate_prediction_cache(arrays, manifest)

    def test_round_trip_is_immutable_and_payload_is_deterministic(self):
        arrays, manifest = valid_cache()
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "a/expert_predictions.npz"
            second = Path(directory) / "b/expert_predictions.npz"
            first_saved = save_prediction_cache(first, arrays, manifest)
            second_saved = save_prediction_cache(second, arrays, manifest)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(first_saved, second_saved)
            loaded, loaded_manifest = load_prediction_cache(first)
            self.assertTrue(np.array_equal(loaded["label"], arrays["label"]))
            self.assertEqual(loaded_manifest, first_saved)
            with self.assertRaises(FileExistsError):
                save_prediction_cache(first, arrays, manifest)


class Phase38ReconstructionTests(unittest.TestCase):
    def test_rgb_checkpoint_reconstruction_shape_and_repeatability(self):
        require_local_evidence(self, DATA / "train.npz", RGB_RUN / "rgb.pt")
        with np.load(DATA / "train.npz", allow_pickle=False) as values:
            features = np.asarray(values["rgb_features"][:7], dtype=np.float32)
        first = reconstruct_rgb_logits(features, RGB_RUN / "rgb.pt", 768, 14)
        second = reconstruct_rgb_logits(features, RGB_RUN / "rgb.pt", 768, 14)
        self.assertEqual(first.shape, (7, 14))
        self.assertTrue(np.array_equal(first, second))

    def test_historical_phase16_builder_is_rejected_by_schema_v2(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "expert_predictions.npz"
            with (
                mock.patch("numpy.load") as load,
                mock.patch(
                    "build_phase38_oos_prediction_cache.reconstruct_rgb_logits"
                ) as reconstruct,
                self.assertRaisesRegex(ValueError, "ineligible"),
            ):
                build_cache(DATA, RGB_RUN, output)
            load.assert_not_called()
            reconstruct.assert_not_called()

    def test_hash_drift_and_protected_final_fail_before_array_open(self):
        drifted = copy.deepcopy(EXPECTED_HASHES)
        drifted["rgb_checkpoint"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "ineligible"):
                build_cache(
                    DATA, RGB_RUN, Path(directory) / "expert_predictions.npz",
                    expected_hashes=drifted,
                )
        with mock.patch("numpy.load") as load:
            with self.assertRaisesRegex(ValueError, "ineligible"):
                build_cache(Path("val.npz"), RGB_RUN, Path("unused.npz"))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
