import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from build_phase32_clean_oos_prediction_cache import (
    EXPECTED_HASHES,
    _paths,
    build_cache,
    verify_inputs,
)
from har.evidence import sha256_file
from har.prediction_cache import load_prediction_cache
from har.protocol import CALIBRATION_SUBJECTS, FINAL_SUBJECTS, FIT_SUBJECTS


ROOT = Path(__file__).resolve().parents[1]
SKELETON_DATA = ROOT / "data/processed_xsubject_phase16"
RGB_DATA = ROOT / "data/phase16_fusion_s0"
PHASE32_RUN = (
    ROOT
    / "outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0"
)
RGB_RUN = ROOT / "outputs/phase38/target_fusion_smoke_s0"


class CleanPhase32ProvenanceTests(unittest.TestCase):
    def require_registered_inputs(self):
        missing = [name for name, path in _paths(SKELETON_DATA, RGB_DATA, PHASE32_RUN, RGB_RUN).items()
                   if not path.is_file()]
        if missing:
            self.skipTest(f"registered Phase 32 development inputs unavailable: {', '.join(missing)}")

    def test_hash_and_protocol_drift_fail_before_array_open(self):
        with tempfile.TemporaryDirectory() as directory:
            data = tuple(Path(directory) / name for name in ("skeleton", "rgb", "phase32", "expert"))
            paths = _paths(*data)
            for path in set(paths.values()):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(path.name))
            expected = {name: sha256_file(path) for name, path in paths.items()}
            for key in ("endpoint_config", "temporal_config", "rgb_config"):
                drifted = copy.deepcopy(expected)
                drifted[key] = "0" * 64
                with self.subTest(key=key), mock.patch("numpy.load") as load:
                    with self.assertRaisesRegex(ValueError, "hashes drifted"):
                        verify_inputs(*data, drifted)
                    load.assert_not_called()

    def test_verified_protocols_are_clean_and_subject_disjoint(self):
        self.require_registered_inputs()
        _, endpoint, temporal, rgb = verify_inputs(
            SKELETON_DATA,
            RGB_DATA,
            PHASE32_RUN,
            RGB_RUN,
            EXPECTED_HASHES,
        )
        for protocol in (
            endpoint["protocol"],
            temporal["protocol"],
            temporal["embedding_config"]["protocol"],
        ):
            self.assertEqual(protocol["protocol_id"], "inhard_subject_dev_v2")
            self.assertEqual(set(protocol["fit_subjects"]), set(FIT_SUBJECTS))
            self.assertEqual(protocol["checkpoint_role"], "calibration")
            self.assertFalse(
                protocol["selection_used_for_training_or_checkpointing"]
            )
        self.assertEqual(set(rgb["fit_subjects"]), set(FIT_SUBJECTS))
        self.assertFalse(rgb["selection_used_for_training_or_checkpointing"])
        self.assertFalse(rgb["protected_final_used"])

    def test_complete_reconstruction_is_deterministic_and_never_opens_final(self):
        self.require_registered_inputs()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first/expert_predictions.npz"
            second = root / "second/expert_predictions.npz"
            real_load = np.load
            opened = []

            def guarded_load(path, *args, **kwargs):
                current = Path(path)
                opened.append(current)
                if current.name == "val.npz":
                    raise AssertionError("protected-final array opened")
                return real_load(path, *args, **kwargs)

            with mock.patch("numpy.load", side_effect=guarded_load):
                _, first_report = build_cache(
                    SKELETON_DATA, RGB_DATA, PHASE32_RUN, RGB_RUN, first
                )
                _, second_report = build_cache(
                    SKELETON_DATA, RGB_DATA, PHASE32_RUN, RGB_RUN, second
                )
            self.assertFalse(any(path.name == "val.npz" for path in opened))
            for name in (
                "expert_predictions.npz",
                "expert_predictions.manifest.json",
                "build_report.json",
            ):
                self.assertEqual(
                    (first.parent / name).read_bytes(),
                    (second.parent / name).read_bytes(),
                )
            arrays, manifest = load_prediction_cache(first)

        expected_recordings = ["P15_R01", "P15_R02", "P16_R02", "P16_R01"]
        self.assertEqual(first_report["recordings"], expected_recordings)
        self.assertEqual(first_report, second_report)
        self.assertEqual(set(arrays["subject"]), {"P15", "P16"})
        self.assertEqual(set(arrays["fold"]), {"held_P15", "held_P16"})
        self.assertEqual(arrays["skeleton_raw_logits"].shape[1], 14)
        self.assertEqual(arrays["object_raw_logits"].shape, arrays["skeleton_raw_logits"].shape)
        self.assertEqual(manifest["temperatures"]["fit_subjects"], sorted(CALIBRATION_SUBJECTS))
        self.assertTrue(manifest["scientific_provenance_eligible"])
        self.assertFalse(manifest["merger_training_justified"])
        self.assertNotIn("scientific_training_eligible", manifest)
        self.assertEqual(
            first_report["superseded_prior_clean_cache"]["path"],
            "outputs/oof_prediction_cache_phase32_clean_s0",
        )
        self.assertIn(
            "ambiguous scientific_training_eligible flag",
            first_report["superseded_prior_clean_cache"]["reason"],
        )
        for fold, experts in manifest["expert_influence_subjects_by_fold"].items():
            held = fold.removeprefix("held_")
            for expert in experts.values():
                self.assertEqual(set(expert["gradient_fit_subjects"]), set(FIT_SUBJECTS))
                expected_checkpoint = (
                    set(CALIBRATION_SUBJECTS) if expert is experts["skeleton"] else set()
                )
                self.assertEqual(
                    set(expert["checkpoint_selection_subjects"]), expected_checkpoint
                )
                self.assertEqual(
                    set(expert["calibration_subjects"]), set(CALIBRATION_SUBJECTS)
                )
                self.assertNotIn(held, set().union(*map(set, expert.values())))
                self.assertFalse(set(FINAL_SUBJECTS) & set().union(*map(set, expert.values())))
        for sequence in np.unique(arrays["sequence_id"]):
            selected = arrays["sequence_id"] == sequence
            self.assertTrue(
                np.array_equal(
                    arrays["causal_update_ordinal"][selected],
                    np.arange(selected.sum()),
                )
            )


if __name__ == "__main__":
    unittest.main()
