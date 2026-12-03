#!/usr/bin/env python3
"""Evaluate a real frozen-DINOv2 causal G2-A feature cache."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import run_frozen_feature_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = run_frozen_feature_probe(Path(args.pilot_root), Path(args.feature_cache),
                                      Path(args.oracle), Path(args.out), argv=sys.argv)
    print(report["classification"])


if __name__ == "__main__":
    main()
