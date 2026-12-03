import unittest

from har.target_runtime import latency_summary, validate_causal_sidecar


class TargetRuntimeTests(unittest.TestCase):
    def test_latency_summary_reports_tail(self):
        result = latency_summary([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["mean_ms_per_update"], 2.5)
        self.assertGreater(result["p95_ms_per_update"], result["p50_ms_per_update"])

    def test_causal_sidecar_requires_remaining_prior_slot_lag(self):
        sidecar = {
            "artifact_version": 3,
            "causal": True,
            "sampling_kind": "ffmpeg_fps6_prior_slot_v1",
            "nominal_causal_safety_lag_seconds": 1 / 6,
            "alignment_qc": {"max_abs_residual_seconds": 0.004},
        }
        self.assertTrue(validate_causal_sidecar(sidecar)["passed"])
        sidecar["alignment_qc"]["max_abs_residual_seconds"] = 0.2
        with self.assertRaisesRegex(ValueError, "safety lag"):
            validate_causal_sidecar(sidecar)


if __name__ == "__main__":
    unittest.main()
