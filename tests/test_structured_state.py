import unittest
from pathlib import Path

import numpy as np

from har.structured_contract import load_contract
from har.structured_state import build_structured_state, structured_state_metrics


ROOT = Path(__file__).resolve().parents[1]


class StructuredStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract(ROOT / "docs/inhard_structured_contract_v1.json")

    def inputs(self):
        return {
            "recordings": np.array(["A", "A", "A", "A"]),
            "timestamps_seconds": np.array([0.5, 1.0, 1.5, 2.0]),
            "class_ids": np.array([13, 4, 2, 13], dtype=np.int64),
            "class_confidence": np.array([0.9, 0.8, 0.95, 0.9]),
            "boundary_probabilities": np.array([0.1, 0.9, 0.8, 0.9]),
            "progress_mean": np.array([0.0, 0.2, 0.8, 0.0]),
            "progress_lower": np.array([0.0, 0.1, 0.7, 0.0]),
            "progress_upper": np.array([0.0, 0.3, 0.9, 0.0]),
            "remaining_seconds": np.array([0.0, 2.0, 0.3, 0.0]),
            "completion_probabilities": np.array([0.1, 0.1, 0.2, 0.9]),
        }

    def test_readout_emits_explicit_background_unknown_phase_event_and_abstention(self):
        artifact = build_structured_state(self.contract, **self.inputs())
        self.assertEqual(artifact["state_schema"], "har_structured_state_v1")
        background, unsupported, supported, completion = artifact["updates"]
        self.assertEqual(background["verb_family"], "none")
        self.assertEqual(background["object_class"], "none")
        self.assertTrue(np.isnan(background["progress_mean"]))
        self.assertTrue(np.isnan(background["remaining_time_seconds"]))
        self.assertEqual(background["action_phase"], "none")
        self.assertEqual(background["abstain_reason"], "background")
        self.assertEqual(unsupported["object_class"], "unknown")
        self.assertEqual(unsupported["abstain_reason"], "unsupported_object")
        self.assertEqual(unsupported["event"], "onset")
        self.assertEqual(supported["action_phase"], "finishing")
        self.assertEqual(supported["event"], "transition")
        self.assertEqual(supported["abstain_reason"], "none")
        self.assertEqual(completion["event"], "completion")

    def test_low_confidence_reason_precedes_unsupported_object(self):
        values = self.inputs()
        values["class_confidence"][1] = 0.2
        artifact = build_structured_state(
            self.contract, **values, class_abstain_threshold=0.5
        )
        self.assertEqual(
            artifact["updates"][1]["abstain_reason"], "low_class_confidence"
        )

    def test_completion_requires_active_exit_and_recent_rise_without_repeats(self):
        values = self.inputs()
        values.update(
            recordings=np.array(["A"] * 5),
            timestamps_seconds=np.arange(1, 6, dtype=float),
            class_ids=np.array([2, 2, 2, 13, 13]),
            class_confidence=np.full(5, 0.9),
            boundary_probabilities=np.zeros(5),
            progress_mean=np.array([0.1, 0.2, 0.3, 0.0, 0.0]),
            progress_lower=np.array([0.0, 0.1, 0.2, 0.0, 0.0]),
            progress_upper=np.array([0.2, 0.3, 0.4, 0.0, 0.0]),
            remaining_seconds=np.array([2.0, 1.5, 1.0, 0.0, 0.0]),
            completion_probabilities=np.full(5, 0.9),
        )
        artifact = build_structured_state(self.contract, **values)
        self.assertNotIn("completion", [row["event"] for row in artifact["updates"]])

        values["class_ids"] = np.array([2, 13, 13, 13, 13])
        values["completion_probabilities"] = np.array([0.1, 0.9, 0.9, 0.9, 0.9])
        artifact = build_structured_state(self.contract, **values)
        self.assertEqual(
            [row["event"] for row in artifact["updates"]].count("completion"), 1
        )

    def test_supplied_completion_mask_must_equal_registered_decoder(self):
        values = self.inputs()
        values["completion_events"] = np.array([False, False, False, True])
        build_structured_state(self.contract, **values)
        values["completion_events"][-1] = False
        with self.assertRaisesRegex(ValueError, "disagree"):
            build_structured_state(self.contract, **values)

    def test_shuffled_or_repeated_timestamps_fail_within_recording(self):
        for timestamps in (
            np.array([0.5, 1.5, 1.0, 2.0]),
            np.array([0.5, 1.0, 1.0, 2.0]),
        ):
            values = self.inputs()
            values["timestamps_seconds"] = timestamps
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                build_structured_state(self.contract, **values)

        values = self.inputs()
        values["recordings"] = np.array(["A", "B", "A", "B"])
        values["timestamps_seconds"] = np.array([1.0, 1.0, 0.5, 2.0])
        with self.assertRaisesRegex(ValueError, "strictly increasing for A"):
            build_structured_state(self.contract, **values)

    def test_invalid_mapping_and_invalid_active_interval_fail(self):
        values = self.inputs()
        values["class_ids"][2] = 14
        with self.assertRaisesRegex(ValueError, "no structured mapping"):
            build_structured_state(self.contract, **values)

        values = self.inputs()
        values["progress_lower"][2] = 0.9
        with self.assertRaisesRegex(ValueError, "interval"):
            build_structured_state(self.contract, **values)

    def test_source_prediction_arrays_remain_byte_identical(self):
        values = self.inputs()
        protected = {
            name: value.tobytes()
            for name, value in values.items()
            if isinstance(value, np.ndarray)
        }
        build_structured_state(self.contract, **values)
        self.assertEqual(
            protected,
            {
                name: value.tobytes()
                for name, value in values.items()
                if isinstance(value, np.ndarray)
            },
        )

    def test_metrics_join_components_phase_progress_interval_and_completion(self):
        result = structured_state_metrics(
            self.contract,
            recordings=np.array(["A", "A", "A", "B"]),
            target_class_ids=np.array([2, 2, 13, 8]),
            predicted_class_ids=np.array([2, 3, 13, 8]),
            target_progress=np.array([0.1, 0.8, np.nan, 0.5]),
            target_remaining_seconds=np.array([2.0, 0.2, np.nan, 1.0]),
            target_completion=np.array([0.0, 1.0, 0.0, 1.0]),
            predicted_progress=np.array([0.2, 0.7, np.nan, 0.4]),
            predicted_progress_lower=np.array([0.05, 0.6, np.nan, 0.3]),
            predicted_progress_upper=np.array([0.25, 0.9, np.nan, 0.6]),
            predicted_remaining_seconds=np.array([1.8, 0.4, np.nan, 1.2]),
            predicted_completion_events=np.array([False, True, False, True]),
        )
        self.assertAlmostEqual(
            result["components"]["decomposed_meta_action_tuple"]["pooled"]["accuracy"],
            2 / 3,
        )
        self.assertEqual(result["phase"]["eligible"], 3)
        self.assertLess(result["phase"]["macro_f1"], 1.0)
        self.assertAlmostEqual(result["progress"]["progress_mae"], 0.1)
        self.assertEqual(result["progress"]["interval"]["eligible"], 3)
        self.assertEqual(result["completion_event"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
