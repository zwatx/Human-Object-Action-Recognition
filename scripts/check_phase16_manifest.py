#!/usr/bin/env python3
"""Validate the compact, repository-portable Phase 16 decision record."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from har.evidence import SHA256_PATTERN, EvidenceError, sha256_file


METRICS = (
    "frame_accuracy",
    "frame_macro_f1",
    "f1_50",
    "edit_score",
    "bg_fp_rate",
    "latency_sec_median",
    "short_recall",
)
GATE_METRICS = (
    "frame_accuracy",
    "frame_macro_f1",
    "f1_50",
    "edit_score",
    "latency_sec_median",
)
TOLERANCE = 1e-12


def _finite(value: object, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{location} must be finite numeric evidence")
    value = float(value)
    if not math.isfinite(value):
        raise EvidenceError(f"{location} must be finite numeric evidence")
    return value


def _close(actual: float, expected: float, location: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=TOLERANCE):
        raise EvidenceError(
            f"{location} drifted: expected {expected}, recomputed {actual}"
        )


def _mean(runs: dict, section: str, metric: str) -> float:
    return sum(_finite(run[section]["metrics"][metric], f"{section}.{metric}") for run in runs.values()) / len(runs)


def _validate_hashes(value: object, location: str = "manifest") -> int:
    count = 0
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            if key.endswith("sha256") and isinstance(child, str):
                if not isinstance(child, str) or not SHA256_PATTERN.fullmatch(child):
                    raise EvidenceError(f"{child_location} is not a SHA-256 digest")
                count += 1
            else:
                count += _validate_hashes(child, child_location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            count += _validate_hashes(child, f"{location}[{index}]")
    return count


def validate_manifest(manifest: dict) -> dict[str, object]:
    if manifest.get("artifact_version") != 1:
        raise EvidenceError("Phase 16 manifest artifact version drifted")
    if manifest.get("status") != "complete_positive_result":
        raise EvidenceError("Phase 16 status is not a complete positive result")
    if manifest.get("decision") != "promote_temporal_family_retain_age_boundary_reference":
        raise EvidenceError("Phase 16 decision drifted")
    protocol = manifest.get("protocol", {})
    if (
        protocol.get("seeds") != [0, 1, 2]
        or protocol.get("endpoint_epochs") != 60
        or protocol.get("new_protected_final_selection") is not False
    ):
        raise EvidenceError("Phase 16 protocol or protected-final contract drifted")
    runs = manifest.get("runs")
    if not isinstance(runs, dict) or set(runs) != {"0", "1", "2"}:
        raise EvidenceError("Phase 16 manifest must contain exactly seeds 0, 1, and 2")
    for seed, run in runs.items():
        if run.get("endpoint", {}).get("epochs") != 60:
            raise EvidenceError(f"seed {seed} endpoint did not complete 60 epochs")
        for section in ("temporal", "adaptive_age_boundary"):
            metrics = run.get(section, {}).get("metrics")
            if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
                raise EvidenceError(f"seed {seed} {section} metric set drifted")
            for metric in METRICS:
                _finite(metrics[metric], f"seed {seed} {section}.{metric}")

    gate = manifest.get("registered_temporal_gate", {})
    candidate = gate.get("candidate_mean", {})
    baseline = gate.get("baseline_mean", {})
    rows = gate.get("rows", {})
    if set(candidate) != set(GATE_METRICS) or set(baseline) != set(GATE_METRICS):
        raise EvidenceError("registered gate mean metric set drifted")
    if set(rows) != set(GATE_METRICS):
        raise EvidenceError("registered gate row set drifted")
    for metric in GATE_METRICS:
        recomputed_mean = _mean(runs, "temporal", metric)
        recorded_mean = _finite(candidate[metric], f"gate candidate {metric}")
        _close(recomputed_mean, recorded_mean, f"gate candidate mean {metric}")
        recorded_baseline = _finite(baseline[metric], f"gate baseline {metric}")
        delta = recorded_mean - recorded_baseline
        _close(delta, _finite(rows[metric]["delta"], f"gate delta {metric}"), f"gate delta {metric}")
        if metric == "latency_sec_median":
            passes = recorded_mean <= recorded_baseline + TOLERANCE
        else:
            passes = delta + TOLERANCE >= _finite(rows[metric]["required"], f"gate threshold {metric}")
        if rows[metric].get("passes") is not passes:
            raise EvidenceError(f"gate verdict drifted for {metric}")
    recomputed_gate = all(row["passes"] for row in rows.values())
    if gate.get("passes") is not recomputed_gate or not recomputed_gate:
        raise EvidenceError("registered Phase 16 promotion verdict drifted")

    adaptive = manifest.get("adaptive_replication", {})
    adaptive_mean = adaptive.get("candidate_mean", {})
    deltas = adaptive.get("deltas_vs_temporal", {})
    if set(adaptive_mean) != set(METRICS) or set(deltas) != set(METRICS):
        raise EvidenceError("adaptive replication metric set drifted")
    for metric in METRICS:
        recomputed_adaptive = _mean(runs, "adaptive_age_boundary", metric)
        recorded_adaptive = _finite(adaptive_mean[metric], f"adaptive mean {metric}")
        _close(recomputed_adaptive, recorded_adaptive, f"adaptive mean {metric}")
        expected_delta = recorded_adaptive - _mean(runs, "temporal", metric)
        _close(expected_delta, _finite(deltas[metric], f"adaptive delta {metric}"), f"adaptive delta {metric}")
    digest_count = _validate_hashes(manifest)
    if digest_count < 30:
        raise EvidenceError("Phase 16 manifest lost required artifact digests")
    return {"seeds": 3, "digests": digest_count, "promotion_passes": True}


def verify_local_artifacts(root: Path, manifest: dict) -> int:
    paths = {}
    for seed in manifest["runs"]:
        paths.update({
            f"runs.{seed}.endpoint.best_sha256": root / f"outputs/phase16/endpoint_s{seed}/best.pt",
            f"runs.{seed}.endpoint.last_sha256": root / f"outputs/phase16/endpoint_s{seed}/last.pt",
            f"runs.{seed}.endpoint.train_state_sha256": root / f"outputs/phase16/endpoint_s{seed}/train_state.pt",
            f"runs.{seed}.endpoint.history_sha256": root / f"outputs/phase16/endpoint_s{seed}/history.json",
            f"runs.{seed}.temporal.best_sha256": root / f"outputs/phase16/temporal_s{seed}/best.pt",
            f"runs.{seed}.temporal.report_sha256": root / f"outputs/phase16/temporal_stream_s{seed}/stream_report.json",
            f"runs.{seed}.temporal.prediction_sha256": root / f"outputs/phase16/temporal_stream_s{seed}/stream_predictions.npz",
            f"runs.{seed}.temporal.audit_sha256": root / f"outputs/phase16/temporal_stream_s{seed}/stream_audit.json",
            f"runs.{seed}.adaptive_age_boundary.best_sha256": root / f"outputs/ssnet/head_s{seed}/best.pt",
            f"runs.{seed}.adaptive_age_boundary.report_sha256": root / f"outputs/ssnet/stream_s{seed}_gated_fusion/stream_report.json",
        })
    checked = 0
    for location, path in paths.items():
        value = manifest
        for key in location.split("."):
            value = value[key]
        if not path.is_file():
            raise EvidenceError(f"local Phase 16 artifact is missing: {path.relative_to(root)}")
        actual = sha256_file(path)
        if actual != value:
            raise EvidenceError(f"local Phase 16 artifact drifted: {path.relative_to(root)}")
        checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="docs/phase16_results_manifest.json")
    parser.add_argument("--verify-local-artifacts", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = json.loads((root / args.manifest).read_text())
    result = validate_manifest(manifest)
    if args.verify_local_artifacts:
        result["local_artifacts"] = verify_local_artifacts(root, manifest)
    print(json.dumps(result, indent=2))
    print("PASS: Phase 16 portable manifest")


if __name__ == "__main__":
    main()
