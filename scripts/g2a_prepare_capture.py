#!/usr/bin/env python3
"""Create the deterministic draft-only G2-A capture kit."""

import argparse
from pathlib import Path

from har.g2a_evidence import prepare_capture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    prepare_capture(Path(args.pilot_root), repository, seed=args.seed)
    print(f"Prepared draft-only G2-A kit: {args.pilot_root}")


if __name__ == "__main__":
    main()
