#!/usr/bin/env python3
"""Prepare the blinded human review for the frozen causal-context repair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json
from har.target_visibility import (
    build_context_repair_artifact,
    build_monotone_context_repair_media,
    context_repair_review_html,
    evaluate_context_repair,
)


DEFAULT_ROOT = Path("docs/phase38_visibility_audit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_ROOT / "visibility_audit_manifest.json",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ROOT / "visibility_annotations.model_assisted.json",
    )
    parser.add_argument(
        "--parent-gate",
        type=Path,
        default=DEFAULT_ROOT / "visibility_gate.json",
    )
    parser.add_argument(
        "--original-media",
        type=Path,
        default=DEFAULT_ROOT / "visibility_review_media.json",
    )
    parser.add_argument(
        "--context-media",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_review_media.json",
    )
    parser.add_argument(
        "--repair-media-out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair_media.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair.json",
    )
    parser.add_argument(
        "--review-out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair_review.html",
    )
    parser.add_argument(
        "--gate-out",
        type=Path,
        default=DEFAULT_ROOT / "visibility_context_repair_gate.json",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    annotations = json.loads(args.annotations.read_text())
    parent_gate = json.loads(args.parent_gate.read_text())
    original_media = json.loads(args.original_media.read_text())
    context_media = json.loads(args.context_media.read_text())
    media = build_monotone_context_repair_media(
        manifest,
        annotations,
        parent_gate,
        original_media,
        context_media,
        args.repair_media_out.parent,
    )
    generated_media = args.repair_media_out.parent / "visibility_context_repair_media.json"
    if args.repair_media_out != generated_media:
        atomic_write_json(args.repair_media_out, media)
    artifact = build_context_repair_artifact(
        manifest, annotations, parent_gate, media
    )
    gate = evaluate_context_repair(
        manifest, annotations, parent_gate, media, artifact
    )
    atomic_write_json(args.out, artifact)
    atomic_write_json(args.gate_out, gate)
    args.review_out.write_text(context_repair_review_html(artifact))
    print(
        f"wrote {args.review_out}: {len(artifact['reviews'])} failed crops to review"
    )
    print("visibility=not_evaluated object_lane=stopped")


if __name__ == "__main__":
    main()
