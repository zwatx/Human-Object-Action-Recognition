#!/usr/bin/env python3
"""Run the fixed two-way causal G2-A object/contact oracle."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import run_two_way_oracle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--skeleton-predictions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = run_two_way_oracle(
        Path(args.pilot_root), Path(args.skeleton_predictions), Path(args.out),
        argv=sys.argv,
    )
    print("pass" if report["passed"] else "stop")


if __name__ == "__main__":
    main()
