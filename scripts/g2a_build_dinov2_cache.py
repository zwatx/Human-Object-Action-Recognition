#!/usr/bin/env python3
"""Build the registered full-frame G2-A DINOv2 feature cache."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import build_dinov2_feature_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args()
    cache = build_dinov2_feature_cache(
        Path(args.pilot_root), Path(args.out), argv=sys.argv
    )
    print(f"wrote {len(cache['rows'])} replayed DINOv2 vectors")


if __name__ == "__main__":
    main()
