import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_arbiter_component_ablation as ablation


class ArbiterAblationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        size = 56
        logits = [rng.normal(size=(size, 14)).astype(np.float32) for _ in range(3)]
        self.data = {
            "strict_logits": logits[0], "full_raw_logits": logits[1], "full_logits": logits[1],
            "strict": ablation.base.softmax(logits[0]), "full": ablation.base.softmax(logits[1]),
            "object": ablation.base.softmax(logits[2]),
            "label": np.tile(np.arange(14), 4),
            "subject": np.repeat(["P15", "P16"], 28),
            "recording": np.repeat(["P15_R01", "P15_R02", "P16_R01", "P16_R02"], 14),
        }
        self.direction = {"fit_recordings": ["P15_R01"], "selection_recordings": ["P15_R02"],
                          "refit_recordings": ["P15_R01", "P15_R02"], "evaluation_subject": "P16"}
        self.config = {"candidate": {"C": 0.1, "target_weight": 4., "seed": 7}, "conditions": ablation.CONDITIONS}
        self.protocol = {"full_context_calibration": {"bounds": [0.01831563888873418, 54.598150033144236]}}

    def test_removed_expert_and_reliability_are_invariant(self):
        columns = {"strict": ("strict_logits", "strict"), "full_context": ("full_logits", "full"), "object": ("object",)}
        for expert, names in columns.items():
            changed = copy.deepcopy(self.data)
            for name in names:
                changed[name] = np.roll(changed[name], 3, axis=0) * 0.3
            experts = [key for key in columns if key != expert]
            np.testing.assert_array_equal(
                ablation.features(self.data, np.arange(56), experts),
                ablation.features(changed, np.arange(56), experts),
            )

    def test_full_and_no_object_match_original_feature_contract(self):
        for use_object, experts in ((True, ablation.CONDITIONS["full"]), (False, ablation.CONDITIONS["without_object"])):
            expected = ablation.base.stacker_features(
                self.data["strict_logits"], self.data["full_logits"], self.data["strict"],
                self.data["full"], self.data["object"], np.ones(56, dtype=bool), use_object,
            )
            np.testing.assert_array_equal(ablation.features(self.data, np.arange(56), experts), expected)

    def test_held_labels_cannot_affect_any_fit_or_predictions(self):
        original = ablation.fit_direction(self.data, self.direction, self.config, self.protocol)
        changed = copy.deepcopy(self.data)
        changed["label"][28:] = 99  # Would fail calibration/model fitting if held labels entered training.
        perturbed = ablation.fit_direction(changed, self.direction, self.config, self.protocol)
        self.assertEqual(original[3], perturbed[3])
        for name in original[1]:
            np.testing.assert_array_equal(original[1][name], perturbed[1][name])

    def test_held_subject_overlap_rejected(self):
        direction = dict(self.direction, refit_recordings=["P15_R01", "P16_R01"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            ablation.fit_direction(self.data, direction, self.config, self.protocol)

    def test_refit_must_equal_training_and_selection_union(self):
        direction = dict(self.direction, refit_recordings=["P15_R01"])
        with self.assertRaisesRegex(ValueError, "refit must equal"):
            ablation.fit_direction(self.data, direction, self.config, self.protocol)

    def test_config_tampering_fails_before_input_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{}')
            with patch.object(ablation.base, "verify_protocol_and_inputs") as verify:
                with self.assertRaisesRegex(ValueError, "config hash mismatch"):
                    ablation.verify_sources(Path(directory), path)
                verify.assert_not_called()

    def test_reference_tampering_fails_before_data_preparation(self):
        config_path = ablation.ROOT / "configs/arbiter_component_ablation_20260904.json"
        config = json.loads(config_path.read_text())
        def digest(path):
            if Path(path) == config_path:
                return ablation.CONFIG_SHA256
            if Path(path) == ablation.ROOT / config["base_protocol"]:
                return ablation.base.EXPECTED_PROTOCOL_SHA256
            return "tampered"
        with patch.object(ablation.base, "sha256_file", side_effect=digest), \
             patch.object(ablation.base, "verify_protocol_and_inputs", return_value=({}, {})), \
             patch.object(ablation.base, "prepare_data") as prepare:
            with self.assertRaisesRegex(ValueError, "reference hash mismatch"):
                ablation.run(ablation.ROOT, config_path)
            prepare.assert_not_called()
        self.assertIn("reference_predictions", config["reference_sha256"])


if __name__ == "__main__":
    unittest.main()
