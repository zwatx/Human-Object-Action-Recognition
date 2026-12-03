#!/usr/bin/env python3
"""Generate or evaluate the Phase 38 target-action causal visibility audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from har.evidence import atomic_write_json, sha256_file
from har.local_rgb import development_entries
from har.target_visibility import (
    annotation_template,
    evaluate_annotations,
    generate_packet,
    render_blinded_causal_crops,
    visibility_manifest_sha256,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--cache", default="data/phase21_local_rgb")
    parser.add_argument("--out", default="outputs/phase38_visibility_audit")
    parser.add_argument(
        "--manifest",
        help="use an existing portable audit manifest instead of regenerating it",
    )
    parser.add_argument("--maximum-per-class", type=int, default=25)
    parser.add_argument("--seed", type=int, default=3801)
    parser.add_argument("--annotations", help="completed annotation JSON to evaluate")
    parser.add_argument(
        "--render-crops",
        action="store_true",
        help="render blinded causal crops only for the selected manifest samples",
    )
    parser.add_argument(
        "--video-root",
        help="directory containing recovered <recording>.mp4 files; used only with --render-crops",
    )
    args = parser.parse_args()
    data, cache, output = Path(args.data), Path(args.cache), Path(args.out)
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
    else:
        index_path = data / "sequence_index.json"
        sequence_index = json.loads(index_path.read_text())
        manifest = generate_packet(
            cache_root=cache,
            data_root=data,
            entries=development_entries(sequence_index),
            sequence_index_sha256=sha256_file(index_path),
            output_dir=output,
            maximum_per_class=args.maximum_per_class,
            seed=args.seed,
        )
    if args.render_crops:
        media = render_blinded_causal_crops(
            manifest,
            output,
            video_root=None if args.video_root is None else Path(args.video_root),
        )
        print(f"wrote {output / 'visibility_review_media.json'}: {len(media['crops'])} blinded crops")
    elif not args.annotations and manifest["visual_review"]["required_source_videos"]:
        print(
            "render-crops requires: "
            + ", ".join(row["recording"] for row in manifest["visual_review"]["required_source_videos"])
        )
        print(
            "recover and render them resumably with: PYTHONPATH=src .venv/bin/python "
            f"scripts/phase38_recover_visibility_media.py --manifest "
            f"{output / 'visibility_audit_manifest.json'} --out {output}"
        )
    if args.annotations:
        annotations = json.loads(Path(args.annotations).read_text())
        gate = evaluate_annotations(manifest, annotations)
        atomic_write_json(output / "visibility_gate.json", gate)
        print(
            f"wrote {output / 'visibility_gate.json'}: "
            f"visibility={gate['visibility_gate']['status']}, "
            f"object_lane={gate['object_lane']['status']}"
        )
    else:
        atomic_write_json(
            output / "visibility_annotations.template.json",
            annotation_template(manifest, visibility_manifest_sha256(manifest)),
        )
        if not args.manifest:
            print(f"wrote {output / 'visibility_audit_manifest.json'}: {manifest['packet_gate']['status']}")
            print(f"wrote {output / 'visibility_audit_review.html'}")
        print(f"wrote {output / 'visibility_annotations.template.json'}")


if __name__ == "__main__":
    main()
