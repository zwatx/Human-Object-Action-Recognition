#!/usr/bin/env python3
"""Compute immutable pre-adjudication G2-A annotation agreement."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import run_agreement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--primary", required=True)
    parser.add_argument("--secondary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = run_agreement(Path(args.pilot_root), Path(args.primary), Path(args.secondary),
                           Path(args.out), argv=sys.argv)
    print(report["classification"])


if __name__ == "__main__":
    main()
