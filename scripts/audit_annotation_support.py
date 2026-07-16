#!/usr/bin/env python3
"""Write the registered development-only InHARD support/exposure audit."""

import argparse
import json
from pathlib import Path

from har.annotation_audit import build_audit, write_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--data-root", default="data/InHARD")
    parser.add_argument("--out", default="outputs/phase21/annotation_audit.json")
    parser.add_argument(
        "--review-queue",
        default="outputs/phase21/annotation_review_queue.csv",
    )
    args = parser.parse_args()
    report, review_rows = build_audit(Path(args.data), Path(args.data_root))
    write_audit(report, review_rows, Path(args.out), Path(args.review_queue))
    print(json.dumps(report["gate"], indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    print(f"wrote {args.review_queue} ({len(review_rows)} rows)")
    if not report["gate"]["passed"]:
        raise SystemExit("annotation audit gate failed")


if __name__ == "__main__":
    main()
