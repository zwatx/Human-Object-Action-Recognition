#!/usr/bin/env python3
"""Validate a blinded human-QC export and finalize the visibility gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json
from har.target_visibility import (
    evaluate_annotations,
    validate_completed_human_qc,
)


DEFAULT_ROOT = Path("docs/phase38_visibility_audit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_ROOT / "visibility_audit_manifest.json",
    )
    parser.add_argument(
        "--pending",
        type=Path,
        default=DEFAULT_ROOT / "visibility_annotations.model_assisted.json",
    )
    parser.add_argument(
        "--annotations-out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_annotations.model_assisted.json",
    )
    parser.add_argument(
        "--gate-out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_gate.json",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    pending = json.loads(args.pending.read_text())
    completed = json.loads(args.completed.read_text())
    validated = validate_completed_human_qc(pending, completed)
    gate = evaluate_annotations(manifest, validated)

    atomic_write_json(args.annotations_out, validated)
    atomic_write_json(args.gate_out, gate)
    visibility = gate["visibility_gate"]
    print(
        f"visibility={visibility['status']} "
        f"yes={visibility['final_decision_counts']['yes']} "
        f"no={visibility['final_decision_counts']['no']} "
        f"uncertain={visibility['final_decision_counts']['uncertain']}"
    )
    print(f"object_lane={gate['object_lane']['status']}")


if __name__ == "__main__":
    main()
