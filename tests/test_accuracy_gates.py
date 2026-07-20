import unittest

from har.accuracy_gates import clean_baseline_gate, dense_skeleton_gate
from har.protocol import SELECTION_SUBJECTS


def report(metrics, subject_score=0.5):
    per_recording = []
    for subject in sorted(SELECTION_SUBJECTS):
        tp = int(subject_score * 10)
        per_recording.append(
            {
                "recording": f"{subject}_R01",
                "f1_counts": {"50": {"tp": tp, "fp": 10 - tp, "fn": 10 - tp}},
            }
        )
    return {"metrics": [metrics], "per_recording": per_recording}


class AccuracyGateTests(unittest.TestCase):
    def test_clean_gate_requires_complete_distinct_calibration_runs(self):
        records = [
            {
                "seed": seed,
                "epochs": 60,
                "epochs_completed": 60,
                "endpoint_epochs": 60,
                "endpoint_epochs_completed": 60,
                "protocol": {
                    "checkpoint_role": "calibration",
                    "selection_used_for_training_or_checkpointing": False,
                },
                "selection_evaluations": 1,
                "protected_final_opened": False,
            }
            for seed in range(3)
        ]
        self.assertTrue(clean_baseline_gate(records)["passed"])
        records[2]["endpoint_epochs_completed"] = 59
        self.assertFalse(clean_baseline_gate(records)["passed"])

    def test_dense_gate_requires_metric_and_subject_gains(self):
        baseline_metrics = {
            "frame_accuracy": 0.60,
            "frame_macro_f1": 0.50,
            "f1_50": 0.50,
            "edit_score": 70.0,
        }
        candidate_metrics = {
            "frame_accuracy": 0.64,
            "frame_macro_f1": 0.56,
            "f1_50": 0.55,
            "edit_score": 69.0,
        }
        baseline = [report(baseline_metrics, 0.4) for _ in range(3)]
        candidate = [report(candidate_metrics, 0.6) for _ in range(3)]
        self.assertTrue(dense_skeleton_gate(candidate, baseline)["passed"])
        candidate_metrics["frame_accuracy"] = 0.62
        candidate = [report(candidate_metrics, 0.6) for _ in range(3)]
        self.assertFalse(dense_skeleton_gate(candidate, baseline)["passed"])


if __name__ == "__main__":
    unittest.main()
