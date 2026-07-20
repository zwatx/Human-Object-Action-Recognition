"""Protected-final authorization for the accuracy-reset campaign."""

from __future__ import annotations


TARGETS = {
    "frame_accuracy": 0.75,
    "frame_macro_f1": 0.65,
    "f1_50": 0.68,
    "edit_score": 75.0,
}


def authorize_protected_final(gates, phase36):
    """Authorize one final opening only after all gates and targets are frozen."""

    required = (32, 33, 34, 35)
    checks = {
        f"phase{phase}_passed": gates.get(phase, {}).get("passed") is True
        for phase in required
    }
    metrics = gates.get(35, {}).get("mean_metrics", {}).get("gated", {})
    checks.update(
        {
            f"target_{metric}": float(metrics.get(metric, float("-inf"))) >= target
            for metric, target in TARGETS.items()
        }
    )
    checks["phase36_authorized_final"] = (
        phase36.get("protected_final_authorized") is True
        and phase36.get("capture_authorized") is False
    )
    checks["protected_final_still_closed"] = all(
        gate.get("protected_final_opened") is not True for gate in gates.values()
    ) and phase36.get("protected_final_opened") is not True
    passed = all(checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "protected_final_authorized": passed,
        "allowed_evaluations": 1 if passed else 0,
        "decision": "open_protected_final_once" if passed else "keep_protected_final_closed",
    }
