#!/usr/bin/env python3
"""Build the registered G2-A skeleton endpoint from closed BVH captures."""

import argparse
import sys
from pathlib import Path

from har.g2a_evidence import build_skeleton_endpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--endpoint-run", required=True)
    parser.add_argument("--temporal-run", required=True)
    parser.add_argument("--contract-data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args()
    artifact = build_skeleton_endpoint(
        Path(args.pilot_root),
        Path(args.endpoint_run),
        Path(args.temporal_run),
        Path(args.contract_data),
        Path(args.out),
        argv=sys.argv,
    )
    print(f"wrote {len(artifact['rows'])} replayed skeleton endpoints")


if __name__ == "__main__":
    main()
