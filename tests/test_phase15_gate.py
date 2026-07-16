import copy
import tempfile
import unittest
from pathlib import Path

from check_phase15_gate import GateError, _gate, _load_tau_zero, evaluate_frozen_gate


class Phase15GateTests(unittest.TestCase):
    def test_registered_gate_is_conjunctive(self):
        baseline = {
            "frame_accuracy": 0.45,
            "frame_macro_f1": 0.24,
            "f1_50": 0.13,
        }
        candidate = copy.deepcopy(baseline)
        candidate.update(
            frame_accuracy=0.47,
            frame_macro_f1=0.28,
            f1_50=0.136,
        )
        result = _gate(candidate, baseline)
        self.assertFalse(result["passes"])
        self.assertAlmostEqual(result["deltas"]["f1_50"], 0.006)

    def test_report_protocol_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(
                '{"dataset":"inhard","window":90,"stride":15,'
                '"recordings":9,"metrics":[{"threshold":0.0,'
                '"frame_accuracy":0.4,"frame_macro_f1":0.2,"f1_50":0.1}]}'
            )
            with self.assertRaisesRegex(GateError, "window is 90"):
                _load_tau_zero(path)

    def test_frozen_reports_reproduce_non_promotion(self):
        result = evaluate_frozen_gate()
        self.assertTrue(result["seed0_gate"]["passes"])
        self.assertFalse(result["vs_s0"]["passes"])
        self.assertFalse(result["vs_t1"]["passes"])
        self.assertAlmostEqual(
            result["means"]["s1"]["f1_50"], 0.13879511394097246
        )


if __name__ == "__main__":
    unittest.main()
