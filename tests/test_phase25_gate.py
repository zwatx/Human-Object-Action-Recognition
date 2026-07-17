import copy
import unittest

import check_phase25_progress_gate


def report(seed, progress=0.20, remaining=0.20, coverage=0.80,
           violation=0.0, completion=0.04):
    subjects = {}
    for subject, other in (("P13", "P14"), ("P14", "P13")):
        subjects[subject] = {
            "controls": {
                "elapsed_isotonic": {
                    "progress_mae": 0.25,
                    "remaining_mae_seconds": 1.0,
                    "eligible": 10,
                },
                "predicted_class_duration": {
                    "progress_mae": 0.30,
                    "remaining_mae_seconds": 1.2,
                    "eligible": 10,
                },
            },
            "candidate": {
                "progress_mae": 0.20,
                "remaining_mae_seconds": 0.8,
                "eligible": 10,
            },
            "improvement": {
                "progress_relative": progress,
                "remaining_seconds": remaining,
            },
            "monotonic": {
                "raw_violation_rate": 0.2,
                "decoded_violation_rate": violation,
            },
            "interval_80": {
                "coverage": coverage,
                "mean_width": 0.25,
                "eligible": 10,
                "source_subject": other,
                "expansion": 0.05,
            },
            "completion_event": {
                "candidate": {"tp": 6, "fp": 2, "fn": 2, "f1": 0.75},
                "boundary_only": {"tp": 5, "fp": 3, "fn": 3, "f1": 0.625},
                "f1_improvement": completion,
            },
        }
    return {
        "artifact_version": 1,
        "experiment": "phase25_causal_action_progress",
        "seed": seed,
        "split": "calibration",
        "subjects": subjects,
        "frozen_identity": {
            "class_probabilities_identical": True,
            "boundary_probabilities_identical": True,
            "source_class_sha256": "a" * 64,
            "artifact_class_sha256": "a" * 64,
            "source_boundary_sha256": "b" * 64,
            "artifact_boundary_sha256": "b" * 64,
        },
        "accessed_roles": ["calibration"],
        "calibration_used_for_training_or_checkpointing": False,
        "selection_or_final_opened": False,
        "completion_event": {
            "decoder": copy.deepcopy(
                check_phase25_progress_gate.COMPLETION_DECODER_CONFIG
            ),
            "tolerance_updates": 1,
        },
        "source": {
            "cache_config_sha256": "c" * 64,
            "calibration_artifact_sha256": "d" * 64,
            "clock_sha256": "e" * 64,
            "checkpoint_sha256": str(seed) * 64,
        },
    }


class Phase25GateTests(unittest.TestCase):
    def test_seed0_continues_when_either_registered_screen_passes(self):
        result = check_phase25_progress_gate.evaluate_seed0(
            report(0, progress=0.06, remaining=0.0)
        )
        self.assertTrue(result["continue_three_seeds"])
        self.assertEqual(result["decision"], "continue_three_seeds")

    def test_seed0_stops_only_when_both_improvements_miss(self):
        result = check_phase25_progress_gate.evaluate_seed0(
            report(0, progress=0.049, remaining=0.049)
        )
        self.assertFalse(result["continue_three_seeds"])
        self.assertEqual(result["decision"], "stop_after_seed0")

    def test_three_seed_gate_applies_every_metric_per_subject(self):
        reports = [report(seed) for seed in range(3)]
        result = check_phase25_progress_gate.evaluate_three_seed_gate(reports)
        self.assertTrue(result["all_gates_passed"])
        self.assertEqual(result["decision"], "promote_causal_progress")
        self.assertEqual(len(result["gate_rows"]), 12)

        failing = copy.deepcopy(reports)
        for row in failing:
            row["subjects"]["P14"]["improvement"]["progress_relative"] = 0.14
        result = check_phase25_progress_gate.evaluate_three_seed_gate(failing)
        self.assertFalse(result["all_gates_passed"])
        failed = [row for row in result["gate_rows"] if not row["passed"]]
        self.assertEqual(
            [(row["subject"], row["metric"]) for row in failed],
            [("P14", "progress_relative_improvement")],
        )

    def test_three_seed_gate_rejects_work_past_failed_seed0_stop(self):
        reports = [report(seed) for seed in range(3)]
        reports[0] = report(0, progress=0.0, remaining=0.0)
        with self.assertRaisesRegex(ValueError, "despite.*seed-0 stop"):
            check_phase25_progress_gate.evaluate_three_seed_gate(reports)

    def test_gate_rejects_frozen_output_drift(self):
        changed = report(0)
        changed["frozen_identity"]["boundary_probabilities_identical"] = False
        with self.assertRaisesRegex(ValueError, "preserve frozen"):
            check_phase25_progress_gate.evaluate_seed0(changed)

    def test_gate_requires_other_subject_crossfit(self):
        changed = report(0)
        changed["subjects"]["P13"]["interval_80"]["source_subject"] = "P13"
        with self.assertRaisesRegex(ValueError, "not cross-fit"):
            check_phase25_progress_gate.evaluate_seed0(changed)

    def test_gate_rejects_completion_decoder_provenance_drift(self):
        changed = report(0)
        changed["completion_event"]["decoder"]["rise_lookback_updates"] = 2
        with self.assertRaisesRegex(ValueError, "decoder provenance"):
            check_phase25_progress_gate.evaluate_seed0(changed)


if __name__ == "__main__":
    unittest.main()
