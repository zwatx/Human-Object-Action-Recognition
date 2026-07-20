import unittest

from har.final_freeze import TARGETS, authorize_protected_final


class FinalFreezeTests(unittest.TestCase):
    def test_final_requires_every_gate_target_and_closed_split(self):
        gates = {
            phase: {"passed": True, "protected_final_opened": False}
            for phase in (32, 33, 34, 35)
        }
        gates[35]["mean_metrics"] = {"gated": dict(TARGETS)}
        phase36 = {
            "protected_final_authorized": True,
            "capture_authorized": False,
            "protected_final_opened": False,
        }
        result = authorize_protected_final(gates, phase36)
        self.assertTrue(result["protected_final_authorized"])
        self.assertEqual(result["allowed_evaluations"], 1)
        gates[35]["mean_metrics"]["gated"]["f1_50"] = TARGETS["f1_50"] - 0.001
        self.assertFalse(authorize_protected_final(gates, phase36)["passed"])

    def test_final_stays_closed_after_any_prior_opening(self):
        gates = {
            phase: {"passed": True, "protected_final_opened": phase == 34}
            for phase in (32, 33, 34, 35)
        }
        gates[35]["mean_metrics"] = {"gated": dict(TARGETS)}
        phase36 = {
            "protected_final_authorized": True,
            "capture_authorized": False,
            "protected_final_opened": False,
        }
        self.assertFalse(authorize_protected_final(gates, phase36)["passed"])


if __name__ == "__main__":
    unittest.main()
