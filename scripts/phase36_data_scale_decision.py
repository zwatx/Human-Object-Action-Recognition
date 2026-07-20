#!/usr/bin/env python3
"""Write the gated Phase 36 compute-versus-capture decision."""

import argparse
import json
from pathlib import Path

from har.data_scale import data_scale_decision, prioritize_capture_classes
from har.evidence import atomic_write_json, sha256_file


def load_gate(path):
    path = Path(path)
    gate = json.loads(path.read_text())
    if gate.get("protected_final_opened") is True:
        raise ValueError(f"{path}: protected final was already opened")
    return gate, sha256_file(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase32-gate", required=True)
    parser.add_argument("--phase33-gate", required=True)
    parser.add_argument("--phase34-gate", required=True)
    parser.add_argument("--phase35-gate", required=True)
    parser.add_argument("--error-inventory")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    gates, hashes = {}, {}
    for phase in (32, 33, 34, 35):
        gate, digest = load_gate(getattr(args, f"phase{phase}_gate"))
        gates[phase], hashes[f"phase{phase}"] = gate, digest
    decision = data_scale_decision(
        gates[32], gates[33], gates[34], gates[35]
    )
    priorities = []
    if args.error_inventory:
        inventory = json.loads(Path(args.error_inventory).read_text())
        priorities = prioritize_capture_classes(inventory.get("classes", []))
        hashes["error_inventory"] = sha256_file(Path(args.error_inventory))
    decision.update(
        {
            "artifact_version": 1,
            "experiment": "phase36_data_scale_decision",
            "source_sha256": hashes,
            "priority_class_ids": priorities,
            "required_modalities": ["synchronized_skeleton", "rgb"],
            "required_annotation": "frame_accurate_action_boundaries",
            "protected_final_opened": False,
        }
    )
    atomic_write_json(Path(args.out), decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
