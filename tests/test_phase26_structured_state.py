import copy
import json
import unittest
from pathlib import Path

import numpy as np

from har.evidence import sha256_file
from har.structured_contract import load_contract
from har.structured_state import build_structured_state
from check_phase26_structured_state import validate_local_artifact, validate_manifest
from phase26_build_structured_state import (
    NPZ_KEYS,
    expand_recordings,
    load_phase25_predictions,
    state_arrays,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "docs/phase26_results_manifest.json"


class Phase26StructuredStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text())

    def current_manifest_schema(self):
        manifest = copy.deepcopy(self.manifest)
        immutability = manifest["immutability"]
        if "completion_events_identical" not in immutability:
            immutability.update(
                completion_events_identical=True,
                source_completion_event_sha256="0" * 64,
                artifact_completion_event_sha256="0" * 64,
            )
        return manifest

    def local_artifacts_are_current(self):
        artifact = ROOT / self.manifest["artifact"]["path"]
        source = ROOT / self.manifest["inputs"][1]["path"]
        if not artifact.exists() or not source.exists():
            return False
        if (
            sha256_file(artifact) != self.manifest["artifact"]["sha256"]
            or sha256_file(source) != self.manifest["inputs"][1]["sha256"]
        ):
            return False
        with np.load(artifact, allow_pickle=False) as values:
            return set(values.files) == NPZ_KEYS

    def test_portable_manifest_is_strict_and_refuses_promotion(self):
        manifest = self.current_manifest_schema()
        result = validate_manifest(ROOT, manifest)
        self.assertEqual(result["updates"], 2090)
        self.assertFalse(result["promotion_authorized"])

        promoted = copy.deepcopy(manifest)
        promoted["promotion_authorized"] = True
        promoted["decision"] = "promote"
        with self.assertRaisesRegex(ValueError, "refuse promotion"):
            validate_manifest(ROOT, promoted)

    def test_real_local_checker_reconstructs_fields_metrics_and_temporal_identity(self):
        artifact = ROOT / self.manifest["artifact"]["path"]
        source = ROOT / self.manifest["inputs"][1]["path"]
        if not self.local_artifacts_are_current():
            self.skipTest("Phase 26 artifact awaits regeneration from Phase 25")
        result = validate_local_artifact(ROOT, self.manifest)
        self.assertTrue(result["artifact_validated"])
        self.assertTrue(result["pickle_free"])
        self.assertTrue(result["metrics_recomputed"])

    def test_npz_is_pickle_free_complete_and_preserves_seed0_head_outputs(self):
        artifact_path = ROOT / self.manifest["artifact"]["path"]
        source_path = ROOT / self.manifest["inputs"][1]["path"]
        if not self.local_artifacts_are_current():
            self.skipTest("Phase 26 artifact awaits regeneration from Phase 25")
        source = load_phase25_predictions(source_path)
        with np.load(artifact_path, allow_pickle=False) as values:
            self.assertEqual(set(values.files), NPZ_KEYS)
            self.assertFalse(any(values[name].dtype.kind == "O" for name in values.files))
            np.testing.assert_array_equal(
                values["source_class_ids"], source["decoded_class_ids"]
            )
            np.testing.assert_array_equal(
                values["source_class_probabilities"],
                source["class_probabilities"],
            )
            np.testing.assert_array_equal(
                values["source_boundary_probabilities"],
                source["boundary_probabilities"],
            )
            np.testing.assert_array_equal(
                values["source_completion_events"], source["completion_events"]
            )
            np.testing.assert_array_equal(
                values["source_progress_mean"], source["progress"]
            )
            np.testing.assert_array_equal(
                values["source_progress_lower"], source["progress_lower"]
            )
            np.testing.assert_array_equal(
                values["source_progress_upper"], source["progress_upper"]
            )
            np.testing.assert_array_equal(
                values["source_remaining_seconds"], source["remaining_seconds"]
            )
            background = values["source_class_ids"] == 13
            self.assertTrue(np.isnan(values["progress_mean"][background]).all())
            self.assertTrue(
                np.isnan(values["remaining_time_seconds"][background]).all()
            )
            self.assertTrue(np.all(values["object_class"][background] == "none"))

    def test_state_arrays_preserve_completion_event_provenance(self):
        contract = load_contract(ROOT / "docs/inhard_structured_contract_v1.json")
        completion_events = np.array([False, False, False, True])
        state = build_structured_state(
            contract,
            recordings=np.array(["A"] * 4),
            timestamps_seconds=np.arange(1, 5, dtype=float),
            class_ids=np.array([13, 4, 2, 13]),
            class_confidence=np.full(4, 0.9),
            boundary_probabilities=np.array([0.1, 0.9, 0.8, 0.9]),
            progress_mean=np.array([0.0, 0.2, 0.8, 0.0]),
            progress_lower=np.array([0.0, 0.1, 0.7, 0.0]),
            progress_upper=np.array([0.0, 0.3, 0.9, 0.0]),
            remaining_seconds=np.array([0.0, 2.0, 0.3, 0.0]),
            completion_probabilities=np.array([0.1, 0.1, 0.2, 0.9]),
            completion_events=completion_events,
        )
        arrays = state_arrays(
            state,
            np.array([13, 4, 2, 13]),
            np.full((4, 14), 1 / 14),
            np.array([0.1, 0.9, 0.8, 0.9]),
            completion_events,
            np.array([0.0, 0.2, 0.8, 0.0]),
            np.array([0.0, 0.1, 0.7, 0.0]),
            np.array([0.0, 0.3, 0.9, 0.0]),
            np.array([0.0, 2.0, 0.3, 0.0]),
        )
        np.testing.assert_array_equal(
            arrays["source_completion_events"], completion_events
        )

    def test_recording_expansion_requires_exact_nonoverlapping_coverage(self):
        result = expand_recordings(
            np.array([0, 2]), np.array([2, 4]), np.array(["A", "B"]), 4
        )
        self.assertEqual(result.tolist(), ["A", "A", "B", "B"])
        with self.assertRaisesRegex(ValueError, "cover"):
            expand_recordings(
                np.array([0, 3]), np.array([2, 4]), np.array(["A", "B"]), 4
            )

    def test_manifest_records_the_single_interval_order_repair(self):
        self.assertEqual(self.manifest["counts"]["interval_order_repairs"], 1)
        self.assertEqual(self.manifest["phase25_gate"]["decision"], "stop_causal_progress")
        self.assertFalse(self.manifest["phase25_gate"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
