#!/usr/bin/env python3
"""Validate the registered G2-A physical capture and staged evidence."""

import argparse
import json
from pathlib import Path

from har.g2a_readiness import build_readiness_report, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    report = build_readiness_report(Path(args.pilot_root), repository_root)
    write_report(report, Path(args.out))
    print(json.dumps(
        {
            "decision": report["decision"],
            "g2b_collection_authorized": report["g2b_collection_authorized"],
            "training_authorized": report["training_authorized"],
            "missing_physical_inputs": report["missing_physical_inputs"],
            "pending_derived_evidence": report["pending_derived_evidence"],
            "next_human_action": report["next_human_action"],
        },
        indent=2,
        sort_keys=True,
    ))
    if not report["g2b_collection_authorized"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
