#!/usr/bin/env python3
"""Verify and aggregate the three clean Phase 32 baseline seeds."""

import argparse
import json
from pathlib import Path

from har.accuracy_gates import clean_baseline_gate, mean_metrics
from har.evidence import atomic_write_json, sha256_file
from har.protocol import CLEAN_PROTOCOL_ID


def load_seed(root):
    root = Path(root)
    endpoint = json.loads((root / "endpoint/config.json").read_text())
    endpoint_history = json.loads((root / "endpoint/history.json").read_text())
    temporal = json.loads((root / "temporal/config.json").read_text())
    temporal_history = json.loads((root / "temporal/history.json").read_text())
    report_path = root / "selection/stream_report.json"
    report = json.loads(report_path.read_text())
    protocol = endpoint.get("protocol", {})
    if protocol.get("protocol_id") != CLEAN_PROTOCOL_ID:
        raise ValueError(f"{root}: endpoint does not use clean protocol v2")
    if temporal.get("protocol") != protocol or report.get("protocol") != protocol:
        raise ValueError(f"{root}: clean protocol provenance drifted")
    if endpoint.get("seed") != temporal.get("seed"):
        raise ValueError(f"{root}: endpoint and temporal seeds differ")
    return {
        "seed": endpoint["seed"],
        "epochs": temporal["epochs"],
        "epochs_completed": len(temporal_history),
        "endpoint_epochs": endpoint["epochs"],
        "endpoint_epochs_completed": len(endpoint_history),
        "protocol": protocol,
        "selection_evaluations": 1,
        "protected_final_opened": False,
        "report": report,
        "report_sha256": sha256_file(report_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-roots", nargs=3, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = [load_seed(root) for root in args.seed_roots]
    gate = clean_baseline_gate(records)
    gate.update(
        {
            "artifact_version": 1,
            "experiment": "phase32_clean_streaming_baseline",
            "mean_metrics": mean_metrics([row["report"] for row in records]),
            "seed_reports_sha256": [row["report_sha256"] for row in records],
            "protected_final_opened": False,
        }
    )
    atomic_write_json(Path(args.out), gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
