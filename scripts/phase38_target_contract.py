#!/usr/bin/env python3
"""Build the development-only four-action target support contract."""

import argparse
import json
from pathlib import Path

from har.target_contract import build_target_contract, write_target_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--data-root", default="data/InHARD")
    parser.add_argument("--out", default="outputs/phase38/target_contract.json")
    args = parser.parse_args()
    command = [
        "scripts/phase38_target_contract.py",
        "--data",
        args.data,
        "--data-root",
        args.data_root,
        "--out",
        args.out,
    ]
    report = build_target_contract(
        Path(args.data), Path(args.data_root), command=command
    )
    write_target_contract(report, Path(args.out))
    print(json.dumps(report["gate"], indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    if not report["gate"]["passed"]:
        raise SystemExit("target contract gate failed")


if __name__ == "__main__":
    main()
