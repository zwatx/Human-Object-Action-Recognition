#!/usr/bin/env python3
"""Recover, render, and release the RGB needed by the target visibility audit.

The InHARD archive is solid and split across sparse local placeholders. This
driver groups the audit recordings by solid block, range-downloads each block
once, renders every selected crop, writes per-recording resume receipts, deletes
only videos it fetched, and resets the sparse archive before moving on.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_inhard_rgb import (  # noqa: E402
    ARCHIVE_DIR,
    fetch_pack_range,
    locate_target,
    skeleton_structure_ready,
    vol_name,
)
from run_phase3_rgb import backup_header_tail, reset_volumes  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from har.evidence import atomic_write_json, sha256_file  # noqa: E402
from har.target_visibility import (  # noqa: E402
    CONTEXT_RENDER_PROFILE,
    finalize_blinded_causal_crops,
    finalize_blinded_causal_context,
    render_blinded_causal_crop_subset,
    render_blinded_causal_context_subset,
    source_video_inventory,
    validate_development_visibility_manifest,
    visibility_context_review_id,
    visibility_manifest_sha256,
    visibility_review_id,
)


DEFAULT_OUTPUT = Path("outputs/phase38/visibility_audit")
DEFAULT_VIDEO_ROOT = Path("data/InHARD/Online/RGB")
MIN_HEADROOM_BYTES = 5_000_000_000
SINGLE_RENDER_PROFILE = "single_frame_176_v1"
RENDER_PROFILES = (SINGLE_RENDER_PROFILE, CONTEXT_RENDER_PROFILE)


def _review_id(sample_id: str, render_profile: str) -> str:
    if render_profile == SINGLE_RENDER_PROFILE:
        return visibility_review_id(sample_id)
    if render_profile == CONTEXT_RENDER_PROFILE:
        return visibility_context_review_id(sample_id)
    raise ValueError(f"unknown visibility render profile: {render_profile}")


def _media_path(output: Path, render_profile: str) -> Path:
    name = (
        "visibility_review_media.json"
        if render_profile == SINGLE_RENDER_PROFILE
        else "visibility_context_review_media.json"
    )
    return output / name


def _crop_path(output: Path, review_id: str, render_profile: str) -> Path:
    directory = (
        "crops"
        if render_profile == SINGLE_RENDER_PROFILE
        else "context_crops"
    )
    return output / directory / f"{review_id}.jpg"


def _samples_by_recording(manifest: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for sample in manifest["samples"]:
        grouped[str(sample["recording"])].append(sample)
    return dict(grouped)


def _receipt_path(output: Path, recording: str) -> Path:
    return output / "media_receipts" / f"{recording}.json"


def _ownership_path(video_root: Path, recording: str) -> Path:
    return video_root / ".phase38_recovery" / f"{recording}.json"


def _ownership_valid(
    video_root: Path,
    recording: str,
    manifest_digest: str,
    source_video_sha256: str,
) -> bool:
    path = _ownership_path(video_root, recording)
    if not path.is_file():
        return False
    return json.loads(path.read_text()) == {
        "artifact_version": 1,
        "kind": "phase38_fetched_video_owner",
        "manifest_sha256": manifest_digest,
        "recording": recording,
        "source_video_sha256": source_video_sha256,
    }


def _write_ownership(
    video_root: Path,
    recording: str,
    manifest_digest: str,
    source_video_sha256: str,
) -> None:
    atomic_write_json(
        _ownership_path(video_root, recording),
        {
            "artifact_version": 1,
            "kind": "phase38_fetched_video_owner",
            "manifest_sha256": manifest_digest,
            "recording": recording,
            "source_video_sha256": source_video_sha256,
        },
    )


def _release_owned_video(
    video_root: Path,
    recording: str,
    manifest_digest: str,
    source_video_sha256: str,
) -> None:
    video = video_root / f"{recording}.mp4"
    if (
        not _ownership_valid(
            video_root,
            recording,
            manifest_digest,
            source_video_sha256,
        )
        or not video.is_file()
        or sha256_file(video) != source_video_sha256
    ):
        raise RuntimeError(f"refusing to delete unverified recovery video: {video}")
    video.unlink()
    _ownership_path(video_root, recording).unlink(missing_ok=True)


def _mismatched_videos(inventory: list[dict]) -> list[dict]:
    """Return every mismatch, even when a stale ownership marker exists."""

    return [row for row in inventory if row.get("status") == "hash_mismatch"]


def _install_verified_videos(
    manifest: dict,
    extracted_root: Path,
    video_root: Path,
    recordings: list[str],
    requirements: dict[str, dict],
    manifest_digest: str,
) -> None:
    """Verify recovery-owned files before atomically installing any of them."""

    extracted = source_video_inventory(
        manifest,
        video_root=extracted_root,
        recordings=recordings,
    )
    invalid = [row for row in extracted if row["status"] != "available"]
    if invalid:
        detail = ", ".join(f"{row['recording']}={row['status']}" for row in invalid)
        raise RuntimeError(f"recovered source-video verification failed: {detail}")
    destinations = {
        recording: video_root / f"{recording}.mp4" for recording in recordings
    }
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        raise RuntimeError(
            "refusing to replace source video created during recovery: "
            + ", ".join(str(path) for path in existing)
        )
    for recording, destination in destinations.items():
        os.replace(extracted_root / destination.name, destination)
        _write_ownership(
            video_root,
            recording,
            manifest_digest,
            requirements[recording]["expected_sha256"],
        )


def _receipt_complete(
    output: Path,
    recording: str,
    samples: list[dict],
    manifest_digest: str,
    source_video_sha256: str,
    *,
    render_profile: str = SINGLE_RENDER_PROFILE,
) -> bool:
    expected = {sample["sample_id"] for sample in samples}
    media_path = _media_path(output, render_profile)
    if media_path.is_file():
        media = json.loads(media_path.read_text())
        records = media.get("crops")
        expected_kind = (
            "phase38_target_visibility_review_media"
            if render_profile == SINGLE_RENDER_PROFILE
            else "target_visibility_context_review_media"
        )
        if (
            media.get("artifact_version") == 1
            and media.get("kind") == expected_kind
            and media.get("audit_manifest_sha256") == manifest_digest
            and isinstance(records, list)
        ):
            selected = [row for row in records if row.get("sample_id") in expected]
            if (
                len(selected) == len(expected)
                and {row.get("sample_id") for row in selected} == expected
            ):
                portable_complete = True
                for row in selected:
                    review_id = _review_id(
                        str(row["sample_id"]), render_profile
                    )
                    crop = _crop_path(output, review_id, render_profile)
                    if (
                        row.get("review_id") != review_id
                        or row.get("path")
                        != crop.relative_to(output).as_posix()
                        or row.get("source_video_sha256") != source_video_sha256
                        or row.get("no_future_frame") is not True
                        or not crop.is_file()
                        or sha256_file(crop) != row.get("sha256")
                    ):
                        portable_complete = False
                        break
                if portable_complete:
                    return True
    path = _receipt_path(output, recording)
    if not path.is_file():
        return False
    receipt = json.loads(path.read_text())
    if (
        receipt.get("manifest_sha256") != manifest_digest
        or receipt.get("source_video_sha256") != source_video_sha256
        or receipt.get("render_profile", SINGLE_RENDER_PROFILE)
        != render_profile
    ):
        return False
    crops = receipt.get("crops")
    if not isinstance(crops, list) or {row.get("sample_id") for row in crops} != expected:
        return False
    for row in crops:
        review_id = _review_id(str(row["sample_id"]), render_profile)
        crop = _crop_path(output, review_id, render_profile)
        if (
            row.get("review_id") != review_id
            or not crop.is_file()
            or sha256_file(crop) != row.get("sha256")
        ):
            return False
    return True


def _write_receipt(
    output: Path,
    recording: str,
    samples: list[dict],
    manifest_digest: str,
    source_video_sha256: str,
    *,
    render_profile: str = SINGLE_RENDER_PROFILE,
) -> None:
    crops = []
    for sample in samples:
        review_id = _review_id(str(sample["sample_id"]), render_profile)
        path = _crop_path(output, review_id, render_profile)
        crops.append(
            {
                "sample_id": sample["sample_id"],
                "review_id": review_id,
                "sha256": sha256_file(path),
            }
        )
    atomic_write_json(
        _receipt_path(output, recording),
        {
            "artifact_version": 1,
            "kind": "phase38_visibility_media_receipt",
            "manifest_sha256": manifest_digest,
            "recording": recording,
            "source_video_sha256": source_video_sha256,
            "render_profile": render_profile,
            "crops": crops,
        },
    )


def _render_recordings(
    manifest: dict,
    output: Path,
    video_root: Path,
    recordings: list[str],
    samples_by_recording: dict[str, list[dict]],
    requirements: dict[str, dict],
    manifest_digest: str,
    *,
    render_profile: str = SINGLE_RENDER_PROFILE,
) -> None:
    renderer = (
        render_blinded_causal_crop_subset
        if render_profile == SINGLE_RENDER_PROFILE
        else render_blinded_causal_context_subset
    )
    renderer(manifest, output, recordings=recordings, video_root=video_root)
    for recording in recordings:
        _write_receipt(
            output,
            recording,
            samples_by_recording[recording],
            manifest_digest,
            requirements[recording]["expected_sha256"],
            render_profile=render_profile,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_OUTPUT / "visibility_audit_manifest.json",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument(
        "--render-profile",
        choices=RENDER_PROFILES,
        default=SINGLE_RENDER_PROFILE,
    )
    parser.add_argument("--keep-fetched-videos", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    validate_development_visibility_manifest(manifest)
    samples_by_recording = _samples_by_recording(manifest)
    manifest_digest = visibility_manifest_sha256(manifest)
    inventory = source_video_inventory(manifest, video_root=args.video_root)
    requirements = {row["recording"]: row for row in inventory}
    owned = {
        recording
        for recording, requirement in requirements.items()
        if _ownership_valid(
            args.video_root,
            recording,
            manifest_digest,
            requirement["expected_sha256"],
        )
    }
    mismatches = _mismatched_videos(inventory)
    if mismatches:
        detail = ", ".join(f"{row['recording']} ({row['path']})" for row in mismatches)
        raise SystemExit(f"refusing to overwrite source video(s) with hash mismatch: {detail}")

    todo = []
    completed_owned = []
    for recording, samples in samples_by_recording.items():
        requirement = requirements[recording]
        complete = _receipt_complete(
            args.out,
            recording,
            samples,
            manifest_digest,
            requirement["expected_sha256"],
            render_profile=args.render_profile,
        )
        if complete and recording in owned and not args.keep_fetched_videos:
            completed_owned.append(recording)
        if not complete:
            todo.append(recording)

    local = sorted(
        recording for recording in todo if requirements[recording]["status"] == "available"
    )
    missing = sorted(
        recording
        for recording in todo
        if requirements[recording]["status"] == "missing"
    )
    blocks: dict[int, list[tuple[str, int]]] = defaultdict(list)
    bootstrap_required = bool(missing) and not skeleton_structure_ready()
    if missing and not args.dry_run:
        backup_header_tail()
        bootstrap_required = False
    if not bootstrap_required:
        for recording in missing:
            start, need = locate_target(f"Online/RGB/{recording}.mp4")
            blocks[start].append((recording, need))

    print(
        json.dumps(
            {
                "manifest_sha256": manifest_digest,
                "samples": len(manifest["samples"]),
                "recordings_complete": len(samples_by_recording) - len(todo),
                "recordings_local": local,
                "archive_bootstrap_required": bootstrap_required,
                "archive_blocks": [
                    {
                        "start": start,
                        "download_bytes": max(need for _, need in members),
                        "recordings": [recording for recording, _ in members],
                    }
                    for start, members in sorted(blocks.items())
                ],
                "download_bytes": sum(max(need for _, need in members) for members in blocks.values()),
                "peak_working_bytes": max(
                    (
                        max(
                            2 * max(need for _, need in members),
                            max(need for _, need in members)
                            + sum(requirements[recording]["expected_bytes"] for recording, _ in members),
                        )
                        + MIN_HEADROOM_BYTES
                    )
                    for members in blocks.values()
                ) if blocks else 0,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    args.video_root.mkdir(parents=True, exist_ok=True)
    for recording in completed_owned:
        _release_owned_video(
            args.video_root,
            recording,
            manifest_digest,
            requirements[recording]["expected_sha256"],
        )
    if local:
        _render_recordings(
            manifest,
            args.out,
            args.video_root,
            local,
            samples_by_recording,
            requirements,
            manifest_digest,
            render_profile=args.render_profile,
        )
        if not args.keep_fetched_videos:
            for recording in local:
                if recording in owned:
                    _release_owned_video(
                        args.video_root,
                        recording,
                        manifest_digest,
                        requirements[recording]["expected_sha256"],
                    )

    for start, members in sorted(blocks.items()):
        recordings = [recording for recording, _ in members]
        download_bytes = max(need for _, need in members)
        extracted_bytes = sum(requirements[recording]["expected_bytes"] for recording in recordings)
        peak_working_bytes = max(2 * download_bytes, download_bytes + extracted_bytes)
        free_bytes = shutil.disk_usage(".").free
        if free_bytes < peak_working_bytes + MIN_HEADROOM_BYTES:
            raise SystemExit(
                f"insufficient disk for block {start}: need {(peak_working_bytes + MIN_HEADROOM_BYTES) / 1e9:.1f} GB, "
                f"have {free_bytes / 1e9:.1f} GB"
            )
        print(
            f"recovering block {start}: {download_bytes / 1e9:.2f} GB for {', '.join(recordings)}",
            flush=True,
        )
        reset_volumes()
        fetch_pack_range(start, download_bytes)
        targets = [f"Online/RGB/{recording}.mp4" for recording in recordings]
        with tempfile.TemporaryDirectory(
            prefix=".phase38_extract_", dir=args.video_root
        ) as temporary_directory:
            extracted_root = Path(temporary_directory)
            subprocess.run(
                [
                    "7zz",
                    "e",
                    str(ARCHIVE_DIR / vol_name(1)),
                    f"-o{extracted_root}",
                    "-aos",
                    *targets,
                ],
                check=True,
            )
            _install_verified_videos(
                manifest,
                extracted_root,
                args.video_root,
                recordings,
                requirements,
                manifest_digest,
            )
        _render_recordings(
            manifest,
            args.out,
            args.video_root,
            recordings,
            samples_by_recording,
            requirements,
            manifest_digest,
            render_profile=args.render_profile,
        )
        if not args.keep_fetched_videos:
            for recording in recordings:
                _release_owned_video(
                    args.video_root,
                    recording,
                    manifest_digest,
                    requirements[recording]["expected_sha256"],
                )
        else:
            for recording in recordings:
                _ownership_path(args.video_root, recording).unlink(missing_ok=True)
        print(f"completed block {start}", flush=True)

    if blocks:
        reset_volumes()
    finalizer = (
        finalize_blinded_causal_crops
        if args.render_profile == SINGLE_RENDER_PROFILE
        else finalize_blinded_causal_context
    )
    media = finalizer(manifest, args.out, video_root_override_used=True)
    print(
        f"wrote {_media_path(args.out, args.render_profile)}: "
        f"{len(media['crops'])} crops",
        flush=True,
    )


if __name__ == "__main__":
    main()
