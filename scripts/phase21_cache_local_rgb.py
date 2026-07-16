#!/usr/bin/env python3
"""Cache causal two-frame DINOv2 CLS and 3x3 patch-grid RGB features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).parent))
import phase15_stageb_inhard as stageb  # noqa: E402

from har.embed import dinov2_spatial_provenance, load_dinov2_spatial_encoder  # noqa: E402
from har.local_rgb import (  # noqa: E402
    ARTIFACT_VERSION,
    cache_config,
    development_entries,
    load_validated_artifact,
    select_entries,
    write_artifact,
)
from har.rgb import (  # noqa: E402
    CROP_FPS,
    HAND_FALLBACK,
    causal_glove_center,
    clamp_square_center,
    decode_view_segment,
    ffprobe,
    square_crop,
    view_crop,
)
from har.train import get_device  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def causal_window_samples(video, crop, update_times, duration, decode_horizon=None):
    """Return strictly trailing crops and their applied localization metadata."""

    update_times = np.asarray(update_times, dtype=np.float64)
    updates = len(update_times)
    samples = [[None, None] for _ in range(updates)]
    frame_slot_times = np.zeros((updates, 2), dtype=np.float64)
    frame_upper = np.zeros((updates, 2), dtype=np.float64)
    frame_indices = np.full((updates, 2), -1, dtype=np.int64)
    centers = np.zeros((updates, 2, 2), dtype=np.float32)
    center_deltas = np.zeros_like(centers)
    sources = np.zeros((updates, 2), dtype=np.uint8)
    available = np.zeros((updates, 2), dtype=bool)
    decode_unavailable = np.zeros(updates, dtype=bool)
    eof = update_times >= duration
    times = np.clip(update_times, 0.0, max(duration - 0.2, 0.0))
    times[eof] = np.inf
    last_center = None
    previous_center_norm = None
    view_width, view_height = int(crop[0]), int(crop[1])
    decode_horizon = duration if decode_horizon is None else min(decode_horizon, duration)
    for chunk_start in np.arange(0.0, decode_horizon, stageb.CHUNK_SEC):
        decode_start = max(0.0, chunk_start - stageb.OVERLAP_SEC)
        selected = np.nonzero(
            (times >= chunk_start) & (times < chunk_start + stageb.CHUNK_SEC)
        )[0]
        frames = decode_view_segment(
            video,
            crop,
            decode_start,
            min(chunk_start + stageb.CHUNK_SEC, decode_horizon),
        )
        if len(frames) == 0:
            decode_unavailable[selected] = True
            continue
        for update in selected:
            newest = stageb.causal_frame_index(
                times[update], decode_start, len(frames)
            )
            if newest is None:
                decode_unavailable[update] = True
                continue
            detected = causal_glove_center(frames[: newest + 1])
            if detected is not None:
                last_center = detected
                use_center = detected
                source = stageb.CROP_SOURCE_DETECTION
            elif last_center is not None:
                use_center = last_center
                source = stageb.CROP_SOURCE_REUSED
            else:
                use_center = HAND_FALLBACK
                source = stageb.CROP_SOURCE_FALLBACK
            applied = clamp_square_center(frames[newest], *use_center)
            center_norm = np.asarray(
                [applied[0] / view_width, applied[1] / view_height],
                dtype=np.float32,
            )
            delta = (
                np.zeros(2, dtype=np.float32)
                if previous_center_norm is None
                else center_norm - previous_center_norm
            )
            previous_center_norm = center_norm
            for slot, frame_index in enumerate((max(newest - 1, 0), newest)):
                slot_time = decode_start + frame_index / CROP_FPS
                upper_bound = decode_start + (frame_index + 1) / CROP_FPS
                if upper_bound > times[update] + 1e-9:
                    raise ValueError("causal frame upper bound exceeds update time")
                samples[update][slot] = square_crop(
                    frames[frame_index], *applied
                )
                frame_slot_times[update, slot] = slot_time
                frame_upper[update, slot] = upper_bound
                frame_indices[update, slot] = frame_index
                centers[update, slot] = center_norm
                center_deltas[update, slot] = delta
                sources[update, slot] = source
                available[update, slot] = True
    return {
        "samples": samples,
        "frame_slot_times": frame_slot_times,
        "frame_time_upper_bounds": frame_upper,
        "frame_indices": frame_indices,
        "crop_center_norm": centers,
        "crop_center_delta_norm": center_deltas,
        "crop_source": sources,
        "localization_valid": sources == stageb.CROP_SOURCE_DETECTION,
        "available": available,
        "eof": eof,
        "decode_unavailable": decode_unavailable,
    }


def encode_samples(samples, available, encode, batch_size=64):
    updates = len(samples)
    cls = np.zeros((updates, 2, 768), dtype=np.float16)
    grid = np.zeros((updates, 2, 3, 3, 768), dtype=np.float16)
    flat = [
        (update, slot, samples[update][slot])
        for update in range(updates)
        for slot in range(2)
        if available[update, slot]
    ]
    for start in range(0, len(flat), batch_size):
        batch = flat[start : start + batch_size]
        batch_cls, batch_grid = encode([row[2] for row in batch])
        if batch_cls.shape != (len(batch), 768) or batch_grid.shape != (
            len(batch), 3, 3, 768
        ):
            raise ValueError("spatial encoder returned an incompatible shape")
        if not np.isfinite(batch_cls).all() or not np.isfinite(batch_grid).all():
            raise ValueError("spatial encoder returned NaN or infinity")
        for offset, (update, slot, _) in enumerate(batch):
            cls[update, slot] = batch_cls[offset].astype(np.float16)
            grid[update, slot] = batch_grid[offset].astype(np.float16)
    return cls, grid


def expected_artifact_contract(
    entry,
    data,
    sequence_index_sha256,
    csv_sha256,
    encoder_provenance,
):
    stream_path = data / entry["stream"]
    with np.load(stream_path, allow_pickle=False) as values:
        ends = np.asarray(values["ends"], dtype=np.int64)
        frame_time = float(np.asarray(values["bvh_frame_time_seconds"]).item())
        decimation_step = int(np.asarray(values["bvh_decimation_step"]).item())
        split = str(np.asarray(values["split"]).item())
    if split != "train" or len(ends) != int(entry["stop"]) - int(entry["start"]):
        raise ValueError(f"{entry['recording']}: source stream violates development contract")
    return {
        "recording": entry["recording"],
        "role": entry["role"],
        "sequence_slice": [int(entry["start"]), int(entry["stop"])],
        "ends": ends,
        "update_rgb_times": stageb.rgb_times_for_ends(
            ends, decimation_step, frame_time
        ).astype(np.float64, copy=False),
        "encoder": encoder_provenance,
        "source": {
            "sequence_index_sha256": sequence_index_sha256,
            "inhard_csv_sha256": csv_sha256,
            "stream_sha256": sha256_file(stream_path),
            "bvh_frame_time_seconds": frame_time,
            "bvh_decimation_step": decimation_step,
        },
    }


def cosine_min(left, right):
    left = np.asarray(left, dtype=np.float32).reshape(-1, 768)
    right = np.asarray(right, dtype=np.float32).reshape(-1, 768)
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-8)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-8)
    return float(np.sum(left * right, axis=1).min())


def real_prefix_check(video, crop, update_times, duration, full, cls, grid, encode):
    prefix = causal_window_samples(
        video,
        crop,
        update_times[:1],
        duration,
        decode_horizon=min(duration, float(update_times[0]) + 1 / CROP_FPS),
    )
    metadata_equal = all(
        np.array_equal(prefix[name], full[name][:1])
        for name in (
            "frame_slot_times",
            "frame_time_upper_bounds",
            "frame_indices",
            "crop_center_norm",
            "crop_center_delta_norm",
            "crop_source",
            "localization_valid",
            "available",
            "eof",
            "decode_unavailable",
        )
    )
    crops_equal = all(
        np.array_equal(prefix["samples"][0][slot], full["samples"][0][slot])
        for slot in range(2)
    )
    prefix_cls, prefix_grid = encode_samples(
        prefix["samples"], prefix["available"], encode, batch_size=2
    )
    cls_cosine = cosine_min(prefix_cls, cls[:1])
    grid_cosine = cosine_min(prefix_grid, grid[:1])
    passed = metadata_equal and crops_equal and min(cls_cosine, grid_cosine) >= 0.99999
    result = {
        "update_index": 0,
        "decode_horizon_seconds": min(
            duration, float(update_times[0]) + 1 / CROP_FPS
        ),
        "metadata_equal": metadata_equal,
        "crop_pixels_equal": crops_equal,
        "cls_min_cosine": cls_cosine,
        "patch_grid_min_cosine": grid_cosine,
        "threshold": 0.99999,
        "passed": passed,
    }
    if not passed:
        raise ValueError(f"real truncated-prefix check failed: {result}")
    return result


def process_recording(
    entry,
    contract,
    rgb_dir,
    out,
    dataframe,
    encode,
    batch_size,
):
    recording = entry["recording"]
    video = rgb_dir / f"{recording}.mp4"
    ends = contract["ends"]
    update_times = contract["update_rgb_times"]
    rows = dataframe[dataframe["File"] == recording]
    alignment = stageb.alignment_qc(
        rows, contract["source"]["bvh_frame_time_seconds"]
    )
    info = ffprobe(video)
    crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
    started = time.perf_counter()
    sample_data = causal_window_samples(
        video, crop, update_times, float(info["duration"])
    )
    cls, grid = encode_samples(
        sample_data["samples"],
        sample_data["available"],
        encode,
        batch_size,
    )
    prefix_check = real_prefix_check(
        video,
        crop,
        update_times,
        float(info["duration"]),
        sample_data,
        cls,
        grid,
        encode,
    )
    sample_data.pop("samples")
    arrays = {
        "ends": ends.astype(np.int64, copy=False),
        "update_rgb_times": update_times.astype(np.float64, copy=False),
        "frame_cls": cls,
        "patch_grid": grid,
        **sample_data,
    }
    elapsed = time.perf_counter() - started
    available_updates = np.all(arrays["available"], axis=1)
    fresh_updates = np.all(arrays["localization_valid"], axis=1)
    fallback_or_reuse = available_updates & ~fresh_updates
    sidecar = {
        "artifact_version": ARTIFACT_VERSION,
        "recording": recording,
        "role": entry["role"],
        "sequence_slice": [int(entry["start"]), int(entry["stop"])],
        "source": contract["source"],
        "updates": len(ends),
        "causal": True,
        "frame_order": "oldest_then_newest",
        "crop": {
            "view": "overhead",
            "side_pixels": 176,
            "center": "past_only_dark_motion_then_reuse_then_fixed_fallback",
        },
        "alignment_qc": alignment,
        "prefix_check": prefix_check,
        "video": {
            "path": str(video),
            "bytes": video.stat().st_size,
            "sha256": sha256_file(video),
            "ffprobe": info,
        },
        "qc": {
            "available_updates": int(available_updates.sum()),
            "availability_rate": float(available_updates.mean()),
            "fresh_localization_updates": int(fresh_updates.sum()),
            "fresh_localization_rate": float(fresh_updates.mean()),
            "fallback_or_reuse_updates": int(fallback_or_reuse.sum()),
            "fallback_or_reuse_rate": float(fallback_or_reuse.mean()),
            "eof_updates": int(arrays["eof"].sum()),
            "decode_unavailable_updates": int(arrays["decode_unavailable"].sum()),
        },
        "processing_seconds": elapsed,
        "encoder": encode.provenance,
        "libraries": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    destination = out / f"{recording}.npz"
    sidecar = write_artifact(destination, arrays, sidecar)
    return destination, sidecar


def aggregate_qc(entries, arrays_by_recording, sidecars):
    updates = sum(len(arrays_by_recording[row["recording"]]["ends"]) for row in entries)
    available = sum(
        int(np.all(arrays_by_recording[row["recording"]]["available"], axis=1).sum())
        for row in entries
    )
    fresh = sum(
        int(
            np.all(
                arrays_by_recording[row["recording"]]["localization_valid"],
                axis=1,
            ).sum()
        )
        for row in entries
    )
    fallback = sum(
        int(
            (
                np.all(arrays_by_recording[row["recording"]]["available"], axis=1)
                & ~np.all(
                    arrays_by_recording[row["recording"]]["localization_valid"],
                    axis=1,
                )
            ).sum()
        )
        for row in entries
    )
    role_counts = {
        role: sum(row["role"] == role for row in entries)
        for role in ("fit", "calibration", "selection")
    }
    if len(entries) == 29 and updates == 23603:
        scope = "full_development"
    elif (
        role_counts["fit"] >= 2
        and role_counts["calibration"] >= 1
        and role_counts["selection"] >= 1
    ):
        scope = "cross_split_smoke"
    else:
        scope = "benchmark_only"
    rates = {
        "availability_rate": available / updates if updates else 0.0,
        "fresh_localization_rate": fresh / updates if updates else 0.0,
        "fallback_or_reuse_rate": fallback / updates if updates else 0.0,
    }
    thresholds = {
        "availability_rate_min": 0.98,
        "fresh_localization_rate_min": 0.95,
        "fallback_or_reuse_rate_max": 0.05,
        "all_real_prefix_checks_pass": True,
    }
    prefix_pass = all(
        bool(sidecars[row["recording"]].get("prefix_check", {}).get("passed"))
        for row in entries
    )
    evaluated = scope != "benchmark_only"
    passed = evaluated and (
        rates["availability_rate"] >= thresholds["availability_rate_min"]
        and rates["fresh_localization_rate"] >= thresholds["fresh_localization_rate_min"]
        and rates["fallback_or_reuse_rate"] <= thresholds["fallback_or_reuse_rate_max"]
        and prefix_pass
    )
    return {
        "scope": scope,
        "recordings": len(entries),
        "updates": updates,
        "role_counts": role_counts,
        "available_updates": available,
        "fresh_localization_updates": fresh,
        "fallback_or_reuse_updates": fallback,
        **rates,
        "all_real_prefix_checks_pass": prefix_pass,
        "gate": {"evaluated": evaluated, "passed": passed, "thresholds": thresholds},
    }


def coverage_counts(available, fresh, mask=None):
    if mask is None:
        mask = np.ones(len(available), dtype=bool)
    updates = int(mask.sum())
    available_updates = int((available & mask).sum())
    fresh_updates = int((fresh & mask).sum())
    fallback_updates = int((available & ~fresh & mask).sum())
    return {
        "updates": updates,
        "available_updates": available_updates,
        "availability_rate": available_updates / updates if updates else None,
        "fresh_localization_updates": fresh_updates,
        "fresh_localization_rate": fresh_updates / updates if updates else None,
        "fallback_or_reuse_updates": fallback_updates,
        "fallback_or_reuse_rate": fallback_updates / updates if updates else None,
    }


def coverage_breakdown(entries, arrays_by_recording, data):
    target_families = {
        "take_put_screwdriver": (2, 3),
        "picking_front_left": (4, 5),
        "take_put_component": (8, 9),
    }
    recording_rows = {}
    role_parts = {role: [] for role in ("fit", "calibration", "selection")}
    family_parts = {name: [] for name in target_families}
    family_role_parts = {
        name: {role: [] for role in role_parts} for name in target_families
    }
    for entry in entries:
        recording = entry["recording"]
        arrays = arrays_by_recording[recording]
        available = np.all(arrays["available"], axis=1)
        fresh = np.all(arrays["localization_valid"], axis=1)
        with np.load(data / entry["stream"], allow_pickle=False) as values:
            source_ends = np.asarray(values["ends"], dtype=np.int64)
            gt = np.asarray(values["gt"], dtype=np.int64)
        if not np.array_equal(source_ends, arrays["ends"]):
            raise ValueError(f"{recording}: source ends drifted during coverage audit")
        labels = gt[source_ends]
        recording_rows[recording] = {
            "role": entry["role"],
            **coverage_counts(available, fresh),
        }
        role_parts[entry["role"]].append((available, fresh))
        for name, classes in target_families.items():
            mask = np.isin(labels, classes)
            family_parts[name].append((available, fresh, mask))
            family_role_parts[name][entry["role"]].append((available, fresh, mask))

    def combine(parts):
        available = np.concatenate([part[0] for part in parts])
        fresh = np.concatenate([part[1] for part in parts])
        mask = None if len(parts[0]) == 2 else np.concatenate([part[2] for part in parts])
        return coverage_counts(available, fresh, mask)

    return {
        "by_recording": recording_rows,
        "by_role": {role: combine(parts) for role, parts in role_parts.items()},
        "by_target_family": {
            name: {
                "class_ids": list(target_families[name]),
                "all_roles": combine(parts),
                "by_role": {
                    role: combine(role_parts_for_family)
                    for role, role_parts_for_family in family_role_parts[name].items()
                },
            }
            for name, parts in family_parts.items()
        },
    }


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--data-root", default="data/InHARD")
    parser.add_argument("--out", default="data/phase21_local_rgb")
    parser.add_argument("--recordings", nargs="+")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    data, data_root, out = Path(args.data), Path(args.data_root), Path(args.out)
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    index_path = data / "sequence_index.json"
    sequence_index = json.loads(index_path.read_text())
    all_entries = development_entries(sequence_index)
    entries = select_entries(all_entries, args.recordings)
    csv_paths = sorted(data_root.glob("**/InHARD.csv"))
    rgb_dirs = sorted(path for path in data_root.glob("**/RGB") if path.is_dir())
    if len(csv_paths) != 1 or len(rgb_dirs) != 1:
        raise ValueError("expected exactly one InHARD CSV and RGB directory")
    dataframe = pd.read_csv(csv_paths[0])
    rgb_dir = rgb_dirs[0]
    stageb.RGB_DIR = rgb_dir
    out.mkdir(parents=True, exist_ok=True)

    index_sha256 = sha256_file(index_path)
    csv_sha256 = sha256_file(csv_paths[0])
    encoder_provenance = dinov2_spatial_provenance()
    contracts = {
        entry["recording"]: expected_artifact_contract(
            entry,
            data,
            index_sha256,
            csv_sha256,
            encoder_provenance,
        )
        for entry in all_entries
    }
    known = {entry["recording"] for entry in all_entries}
    unknown_artifacts = sorted(
        path.stem for path in out.glob("*.npz") if path.stem not in known
    )
    if unknown_artifacts:
        raise ValueError(f"localized RGB directory contains unknown artifacts: {unknown_artifacts}")

    for entry in all_entries:
        destination = out / f"{entry['recording']}.npz"
        if destination.exists():
            load_validated_artifact(destination, contracts[entry["recording"]])

    todo = []
    for entry in entries:
        destination = out / f"{entry['recording']}.npz"
        if destination.exists():
            load_validated_artifact(destination, contracts[entry["recording"]])
            print(f"{entry['recording']}: compatible cache exists")
        else:
            todo.append(entry)
    device = None
    if todo:
        device = get_device() if args.device == "auto" else torch.device(args.device)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        encode = load_dinov2_spatial_encoder(device)

        groups = {}
        for entry in todo:
            recording = entry["recording"]
            if (rgb_dir / f"{recording}.mp4").exists():
                groups.setdefault("local", []).append(entry)
            else:
                archive_start, _ = stageb.locate_target(f"Online/RGB/{recording}.mp4")
                groups.setdefault(archive_start, []).append(entry)

        for archive_start in sorted(groups, key=lambda value: (value == "local", str(value))):
            block = groups[archive_start]
            remote = archive_start != "local"
            recordings = [entry["recording"] for entry in block]
            if remote and shutil.disk_usage(".").free < 20_000_000_000:
                raise SystemExit("under 20 GB free; refusing development video fetch")
            try:
                if remote:
                    stageb.fetch_block(recordings)
                for entry in block:
                    destination, sidecar = process_recording(
                        entry,
                        contracts[entry["recording"]],
                        rgb_dir,
                        out,
                        dataframe,
                        encode,
                        args.batch_size,
                    )
                    print(
                        f"{entry['recording']}: {sidecar['updates']} updates, "
                        f"available={sidecar['qc']['availability_rate']:.3f}, "
                        f"fresh={sidecar['qc']['fresh_localization_rate']:.3f}, "
                        f"{sidecar['processing_seconds']:.1f}s -> {destination}",
                        flush=True,
                    )
            finally:
                if remote:
                    for recording in recordings:
                        (rgb_dir / f"{recording}.mp4").unlink(missing_ok=True)
                    stageb.reset_volumes()

    cached_entries = [
        entry for entry in all_entries if (out / f"{entry['recording']}.npz").exists()
    ]
    cached_arrays = {}
    sidecars = {}
    for entry in cached_entries:
        (
            cached_arrays[entry["recording"]],
            sidecars[entry["recording"]],
        ) = load_validated_artifact(
            out / f"{entry['recording']}.npz", contracts[entry["recording"]]
        )

    config = cache_config(
        sequence_index,
        index_sha256,
        encoder_provenance,
    )
    config.update(
        {
            "cached_recordings": [entry["recording"] for entry in cached_entries],
            "requested_recordings": [entry["recording"] for entry in entries],
            "device_loaded_this_run": None if device is None else str(device),
            "qc": aggregate_qc(cached_entries, cached_arrays, sidecars),
            "coverage": coverage_breakdown(cached_entries, cached_arrays, data),
        }
    )
    write_json_atomic(out / "cache_config.json", config)
    print(f"wrote {out / 'cache_config.json'}")


if __name__ == "__main__":
    main()
