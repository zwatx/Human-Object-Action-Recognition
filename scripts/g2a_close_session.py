#!/usr/bin/env python3
"""Validate and immutably close one real G2-A capture session."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import close_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--subject", required=True, choices=("N01", "N02"))
    args = parser.parse_args()
    receipt = close_session(Path(args.pilot_root), args.subject, argv=sys.argv)
    print(f"Closed {args.subject}/session_01 with {receipt['raw_capture_count']} raw files")


if __name__ == "__main__":
    main()
