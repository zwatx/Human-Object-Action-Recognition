import unittest

from check_phase22_gate import evaluate_gate


def summary(seed, baseline, candidate, ratio=1.4):
    keys = (
        "f1_50",
        "frame_macro_f1",
        "edit_score",
        "latency_sec_median",
        "short_action_recall",
    )
    return {
        "seed": seed,
        "update_ratio": ratio,
        "modes": {
            "fixed15": dict(zip(keys, baseline)),
            "adaptive": dict(zip(keys, candidate)),
            "fixed5": dict(zip(keys, candidate)),
        },
    }


class Phase22GateTests(unittest.TestCase):
    def test_all_registered_thresholds_are_required(self):
        baseline = (0.5, 0.4, 60.0, 0.9, 0.1)
        candidate = (0.511, 0.406, 59.1, 0.74, 0.16)
        result = evaluate_gate([summary(seed, baseline, candidate) for seed in range(3)])
        self.assertTrue(result["all_gates_passed"])
        self.assertEqual(result["decision"], "promote_adaptive_cadence")

    def test_one_failed_metric_stops_promotion(self):
        baseline = (0.5, 0.4, 60.0, 0.9, 0.1)
        candidate = (0.509, 0.41, 60.0, 0.7, 0.2)
        result = evaluate_gate([summary(seed, baseline, candidate) for seed in range(3)])
        self.assertFalse(result["all_gates_passed"])
        failed = [row["metric"] for row in result["gate_rows"] if not row["passed"]]
        self.assertEqual(failed, ["f1_50_delta"])


if __name__ == "__main__":
    unittest.main()
