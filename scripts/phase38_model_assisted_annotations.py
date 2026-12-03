#!/usr/bin/env python3
"""Bind model-assisted visibility judgments and prepare deterministic human QC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json
from har.target_visibility import (
    build_model_assisted_annotations,
    evaluate_annotations,
    human_qc_review_html,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="docs/phase38_visibility_audit/visibility_audit_manifest.json",
    )
    parser.add_argument("--judgments", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--human-qc-seed", type=int, default=3801)
    parser.add_argument("--human-qc-yes-count", type=int, default=20)
    parser.add_argument(
        "--out",
        default="docs/phase38_visibility_audit/visibility_annotations.model_assisted.json",
    )
    parser.add_argument(
        "--gate-out",
        default="docs/phase38_visibility_audit/visibility_gate.json",
    )
    parser.add_argument(
        "--human-qc-review-out",
        default="docs/phase38_visibility_audit/visibility_human_qc_review.html",
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    source = json.loads(Path(args.judgments).read_text())
    judgments = source.get("judgments") if isinstance(source, dict) else source
    if not isinstance(judgments, list):
        raise ValueError("judgments JSON must be a list or contain a judgments list")
    artifact = build_model_assisted_annotations(
        manifest,
        model_id=args.model_id,
        judgments=judgments,
        expected_count=args.expected_count,
        human_qc_seed=args.human_qc_seed,
        human_qc_yes_count=args.human_qc_yes_count,
    )
    gate = evaluate_annotations(manifest, artifact)
    atomic_write_json(Path(args.out), artifact)
    atomic_write_json(Path(args.gate_out), gate)
    review_path = Path(args.human_qc_review_out)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(human_qc_review_html(artifact))
    print(
        f"wrote {args.out}: {len(artifact['annotations'])} model judgments, "
        f"{len(artifact['human_qc'])} required human-QC decisions"
    )
    print(
        f"wrote {args.gate_out}: visibility={gate['visibility_gate']['status']}, "
        f"object_lane={gate['object_lane']['status']}"
    )
    print(f"wrote {review_path}: {len(artifact['human_qc'])} blinded human-QC crops")


if __name__ == "__main__":
    main()
