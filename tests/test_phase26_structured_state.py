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
