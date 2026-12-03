#!/usr/bin/env python3
"""Run deterministic shuffle and matched-wrong-object G2-A controls."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import run_negative_controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = run_negative_controls(Path(args.pilot_root), Path(args.oracle),
                                   Path(args.out), argv=sys.argv)
    print("pass" if report["passed"] else "stop")


if __name__ == "__main__":
    main()
