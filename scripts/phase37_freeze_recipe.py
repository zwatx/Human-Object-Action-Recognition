#!/usr/bin/env python3
"""Freeze one immutable Phase 37 recipe before protected-final access."""

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json, sha256_file
from har.final_freeze import authorize_protected_final


def load(path):
    path = Path(path)
    return json.loads(path.read_text()), sha256_file(path)


def main():
    parser = argparse.ArgumentParser()
    for phase in (32, 33, 34, 35):
        parser.add_argument(f"--phase{phase}-gate", required=True)
    parser.add_argument("--phase36-decision", required=True)
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    gates, source_hashes = {}, {}
    for phase in (32, 33, 34, 35):
        gate, digest = load(getattr(args, f"phase{phase}_gate"))
        gates[phase] = gate
        source_hashes[f"phase{phase}_gate"] = digest
    phase36, source_hashes["phase36_decision"] = load(args.phase36_decision)
    freeze = authorize_protected_final(gates, phase36)
    artifacts = {}
    for value in args.artifact:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        artifacts[str(path.resolve())] = sha256_file(path)
    if freeze["passed"] and not artifacts:
        raise ValueError("authorized final freeze requires immutable recipe artifacts")
    freeze.update(
        {
            "artifact_version": 1,
            "experiment": "phase37_protected_final_freeze",
            "source_sha256": source_hashes,
            "recipe_artifact_sha256": artifacts,
            "protected_final_opened": False,
            "evaluation_count": 0,
        }
    )
    atomic_write_json(Path(args.out), freeze)
    print(json.dumps(freeze, indent=2))


if __name__ == "__main__":
    main()
