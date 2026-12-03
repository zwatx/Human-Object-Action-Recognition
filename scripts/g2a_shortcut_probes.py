#!/usr/bin/env python3
"""Run fixed subject/scene/location shortcut checks for G2-A."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import run_shortcut_probes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--permutations", type=int, default=199)
    args = parser.parse_args()
    report = run_shortcut_probes(Path(args.pilot_root), Path(args.feature_cache),
                                 Path(args.out), argv=sys.argv, permutations=args.permutations)
    print("pass" if report["passed"] else "review_or_stop")


if __name__ == "__main__":
    main()
