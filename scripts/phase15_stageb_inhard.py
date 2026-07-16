"""Live per-window RGB features for InHARD streaming.

Removes the oracle-crop-timing asterisk: for every streaming update (window
end, stride frames at 30 Hz) it decodes the overhead view around that
timestamp, finds the hand with the same dark-blob x motion detector used by
the RGB crop pipeline — but STRICTLY CAUSALLY (motion only from past frames)
— embeds the crops with the same frozen encoder contract (normalized CLS,
mean-pooled, re-normalized), and writes per-recording {ends, feats} npz
files the stream harness consumes via --rgb-stream.

The update clock is the recording's exact BVH frame period times its global
decimation step. RGB sampling deliberately uses the prior 6 Hz decode slot;
the one-slot lag prevents FFmpeg's fps filter from selecting a native frame
after the update timestamp.

Videos are fetched per solid block with the existing ranged-HTTP machinery and
deleted afterwards (fetch -> features -> delete; nothing durable but the
features).

Usage:
  PYTHONPATH=src .venv/bin/python scripts/phase15_stageb_inhard.py \
      --out data/rgb_stream_features/inhard --model dinov2
  PYTHONPATH=src .venv/bin/python scripts/phase15_stageb_inhard.py --split train
  PYTHONPATH=src .venv/bin/python scripts/phase15_stageb_inhard.py --recordings P01_R01
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fetch_inhard_rgb import ARCHIVE_DIR, fetch_pack_range, locate_target, vol_name  # noqa: E402
from run_phase3_rgb import backup_header_tail, reset_volumes  # noqa: E402

from har import bvh  # noqa: E402
from har.embed import load_encoder  # noqa: E402
from har.rgb import (  # noqa: E402
    CROP_FPS,
    HAND_FALLBACK,
    decode_view_segment,
    ffprobe,
    glove_center,
    square_crop,
    view_crop,
)
from har.prepare_data import S_TRAIN, S_VAL, XSUBJECT_VAL  # noqa: E402
from har.stream_eval import (  # noqa: E402
    LIVE_ALIGNMENT_KIND,
    LIVE_ARTIFACT_VERSION,
    LIVE_SAMPLING_KIND,
    LIVE_SOURCE_KIND,
    load_live_features,
)
from har.train import get_device  # noqa: E402

RGB_DIR = Path("data/InHARD/Online/RGB")
CHUNK_SEC = 60.0
OVERLAP_SEC = 1.0  # past context so early windows in a chunk have motion frames
FEATURE_DIM = 768  # DINOv2-base CLS dimension; this lane is intentionally fixed
MAX_ALIGNMENT_RESIDUAL_SECONDS = 0.02
CROP_SOURCE_NONE = 0
CROP_SOURCE_DETECTION = 1
CROP_SOURCE_REUSED = 2
CROP_SOURCE_FALLBACK = 3
CROP_SOURCE_NAMES = {
    CROP_SOURCE_NONE: "none",
    CROP_SOURCE_DETECTION: "true_detection",
    CROP_SOURCE_REUSED: "reused_center",
    CROP_SOURCE_FALLBACK: "fixed_fallback",
}


def select_recordings(split="val", recordings=None):
    """Resolve the xsubject extraction set; explicit names are unrestricted."""
    if recordings is not None:
        if len(recordings) != len(set(recordings)):
            raise ValueError("--recordings contains duplicates")
        return list(recordings)
    all_recs = S_TRAIN + S_VAL
    train = [r for r in all_recs if r[:3] not in XSUBJECT_VAL]
    val = [r for r in all_recs if r[:3] in XSUBJECT_VAL]
    return {"train": train, "val": val, "all": train + val}[split]


def summarize_qc(crop_source, eof, zero_feature, decode_unavailable):
    return {
        "true_detection_windows": int(
            np.count_nonzero(crop_source == CROP_SOURCE_DETECTION)
        ),
        "reused_center_windows": int(
            np.count_nonzero(crop_source == CROP_SOURCE_REUSED)
        ),
        "fixed_fallback_windows": int(
            np.count_nonzero(crop_source == CROP_SOURCE_FALLBACK)
        ),
        "no_crop_windows": int(
            np.count_nonzero(
                (crop_source == CROP_SOURCE_NONE) & ~eof & ~decode_unavailable
            )
        ),
        "decode_unavailable_windows": int(np.count_nonzero(decode_unavailable)),
        "zero_feature_windows": int(np.count_nonzero(zero_feature)),
        "non_eof_zero_feature_windows": int(
            np.count_nonzero(zero_feature & ~eof)
        ),
        "eof_windows": int(np.count_nonzero(eof)),
    }


QC_KEYS = tuple(summarize_qc(
    np.array([], dtype=np.uint8),
    np.array([], dtype=bool),
    np.array([], dtype=bool),
    np.array([], dtype=bool),
))


def aggregate_sidecar_qc(out, recs):
    """Aggregate crop and alignment telemetry across cached and new artifacts."""
    out = Path(out)
    totals = {key: 0 for key in QC_KEYS}
    summarized = []
    missing = []
    windows = 0
    max_alignment_residual = 0.0
    for rec in recs:
        path = out / f"{rec.replace('/', '__')}.json"
        artifact_path = out / f"{rec.replace('/', '__')}.npz"
        if not path.exists() or not artifact_path.exists():
            missing.append(rec)
            continue
        with open(path) as handle:
            meta = json.load(handle)
        if meta.get("recording") != rec:
            raise ValueError(f"{path}: recording contract mismatch")
        qc = meta.get("qc", {})
        missing_qc = set(QC_KEYS) - set(qc)
        if missing_qc:
            raise ValueError(f"{path}: missing QC counters: {sorted(missing_qc)}")
        count = meta.get("windows")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{path}: windows must be a non-negative integer")
        for key in QC_KEYS:
            value = qc[key]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{path}: QC counter {key} is invalid")
            totals[key] += value
        classified = sum(qc[key] for key in (
            "true_detection_windows", "reused_center_windows",
            "fixed_fallback_windows", "no_crop_windows",
            "decode_unavailable_windows", "eof_windows",
        ))
        if classified != count:
            raise ValueError(
                f"{path}: window classifications total {classified}, expected {count}"
            )
        alignment = meta.get("alignment_qc", {})
        max_residual = alignment.get("max_abs_residual_seconds")
        if not isinstance(max_residual, (int, float)) or not np.isfinite(max_residual):
            raise ValueError(f"{path}: alignment QC is missing or invalid")
        max_alignment_residual = max(max_alignment_residual, float(max_residual))
        windows += count
        summarized.append(rec)
    return {
        "recordings_summarized": summarized,
        "missing_recordings": missing,
        "recording_count": len(summarized),
        "windows": windows,
        "totals": totals,
        "max_abs_alignment_residual_seconds": max_alignment_residual,
    }


def recording_timebase_30hz(data_root, rec):
    """Return the exact decimated grid length, raw-frame step, and BVH period."""
    path = next(Path(data_root).glob(f"**/Skeleton/{rec}.bvh"), None)
    if path is None:
        return None
    mocap = bvh.load(str(path), load_motion=True)
    step = max(1, round((1.0 / mocap.frame_time) / 30.0))
    n30 = -(-len(mocap.frames) // step)  # ceil: matches pos[::step] decimation
    return n30, step, float(mocap.frame_time)


def rgb_times_for_ends(ends, decimation_step, frame_time):
    """Map each decimated BVH update index onto the synchronized RGB clock."""
    return np.asarray(ends, dtype=np.float64) * decimation_step * frame_time


def causal_frame_index(rgb_time, decode_start, frame_count):
    """Select a decoded slot that is guaranteed to precede the update time.

    FFmpeg's fps filter may source a native frame slightly after a slot's
    nominal timestamp. Stepping back one full output slot keeps that possible
    source frame in the past without requiring source-PTS parsing.
    """
    index = int(np.floor((rgb_time - decode_start) * CROP_FPS)) - 1
    return index if 0 <= index < frame_count else None


def alignment_qc(rows, frame_time):
    """Check dataset-provided RGB/BVH timestamp pairs against the BVH clock."""
    pairs = (
        ("Action_start_rgb_sec", "Action_start_bvh_frame"),
        ("Action_end_rgb_sec", "Action_end_bvh_frame"),
    )
    missing = {column for pair in pairs for column in pair} - set(rows.columns)
    if missing:
        raise ValueError(f"annotations are missing clock columns: {sorted(missing)}")
    residuals = np.concatenate([
        rows[rgb_col].to_numpy(dtype=np.float64)
        - rows[bvh_col].to_numpy(dtype=np.float64) * frame_time
        for rgb_col, bvh_col in pairs
    ])
    if not len(residuals) or not np.isfinite(residuals).all():
        raise ValueError("clock-alignment residuals are empty or non-finite")
    qc = {
        "timestamp_pairs": int(len(residuals)),
        "median_residual_seconds": float(np.median(residuals)),
        "rmse_residual_seconds": float(np.sqrt(np.mean(residuals ** 2))),
        "max_abs_residual_seconds": float(np.max(np.abs(residuals))),
    }
    if qc["max_abs_residual_seconds"] > MAX_ALIGNMENT_RESIDUAL_SECONDS:
        raise ValueError(
            "BVH/RGB clocks disagree by "
            f"{qc['max_abs_residual_seconds']:.6f}s; limit is "
            f"{MAX_ALIGNMENT_RESIDUAL_SECONDS:.3f}s"
        )
    return qc


def window_crops(video, crop, rgb_times, duration):
    """Causal crops plus the source used for each update's crop center."""
    rgb_times = np.asarray(rgb_times, dtype=np.float64)
    crops = [[] for _ in rgb_times]
    sources = np.full(len(rgb_times), CROP_SOURCE_NONE, dtype=np.uint8)
    decode_unavailable = np.zeros(len(rgb_times), dtype=bool)
    last_center = None
    # windows past the RGB EOF stay empty (zero feature) rather than
    # recycling the last frame — an honest missing-RGB sentinel
    past_eof = rgb_times >= duration
    times = np.clip(rgb_times, 0.0, max(duration - 0.2, 0.0))
    times[past_eof] = np.inf
    chunk_starts = np.arange(0.0, duration, CHUNK_SEC)
    for c0 in chunk_starts:
        t0 = max(0.0, c0 - OVERLAP_SEC)
        sel = np.nonzero((times >= c0) & (times < c0 + CHUNK_SEC))[0]
        frames = decode_view_segment(video, crop, t0, min(c0 + CHUNK_SEC, duration))
        if len(frames) == 0:
            decode_unavailable[sel] = True
            continue
        for w in sel:
            i = causal_frame_index(times[w], t0, len(frames))
            if i is None:
                decode_unavailable[w] = True
                continue
            # frames[: i + 1] truncates the buffer at the update time, so
            # glove_center's motion difference only ever sees PAST frames
            center = glove_center(frames[: i + 1], i) if i >= 2 else None
            if center is not None:
                last_center = center
                use = center
                sources[w] = CROP_SOURCE_DETECTION
            elif last_center is not None:
                use = last_center
                sources[w] = CROP_SOURCE_REUSED
            else:
                use = HAND_FALLBACK
                sources[w] = CROP_SOURCE_FALLBACK
            for k in (i, max(i - 1, 0)):
                crops[w].append(square_crop(frames[k], *use))
    return crops, sources, past_eof, decode_unavailable


def embed_windows(crops, encode, batch_size=64):
    flat = [(w, tile) for w, tiles in enumerate(crops) for tile in tiles]
    feats = np.zeros((len(crops), FEATURE_DIM), dtype=np.float32)
    if not flat:
        return feats
    embs = []
    for i in range(0, len(flat), batch_size):
        embs.append(encode([t for _, t in flat[i : i + batch_size]]))
    embs = np.concatenate(embs)
    if embs.ndim != 2 or embs.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"DINOv2 encoder returned shape {embs.shape}; expected (*, {FEATURE_DIM})"
        )
    cursor = 0
    for w, tiles in enumerate(crops):
        if not tiles:
            continue
        v = embs[cursor : cursor + len(tiles)].mean(axis=0)
        feats[w] = v / max(np.linalg.norm(v), 1e-8)
        cursor += len(tiles)
    return feats


def fetch_block(recs):
    """Fetch one solid block and extract all its recordings' mp4s
    (sparse volumes + ranged HTTP + 7zz e)."""
    backup_header_tail()
    located = [locate_target(f"Online/RGB/{r}.mp4") for r in recs]
    start = located[0][0]
    need = max(n for _, n in located)  # members share a start but not a length
    print(f"  block @{start}: fetch {need / 1e9:.2f} GB for {recs}", flush=True)
    reset_volumes()
    fetch_pack_range(start, need)
    subprocess.run(
        ["7zz", "e", str(ARCHIVE_DIR / vol_name(1)), f"-o{RGB_DIR}", "-aoa",
         *[f"Online/RGB/{r}.mp4" for r in recs]],
        check=True, stdout=subprocess.DEVNULL,
    )
    return need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/InHARD")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default="data/rgb_stream_features/inhard")
    ap.add_argument("--model", choices=("dinov2",), default="dinov2")
    ap.add_argument("--stride", type=int, default=15)
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument(
        "--split", choices=("train", "val", "all"), default="val",
        help="xsubject recording set (default: val; train=29, val=9, all=38)",
    )
    selection.add_argument(
        "--recordings", nargs="+", default=None,
        help="explicit recording names; overrides the xsubject split selection",
    )
    ap.add_argument(
        "--projection-recordings", type=int, default=29,
        help="linear timing projection target written to stageb_summary.json",
    )
    args = ap.parse_args()
    if args.stride <= 0:
        raise SystemExit("--stride must be positive")
    if args.projection_recordings <= 0:
        raise SystemExit("--projection-recordings must be positive")

    run_started = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = args.csv or str(next(Path(args.data_root).glob("**/InHARD.csv")))
    df = pd.read_csv(csv)
    try:
        recs = select_recordings(args.split, args.recordings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    def artifact_path(rec, suffix):
        return out / f"{rec.replace('/', '__')}{suffix}"

    def validate_existing(rec):
        timebase = recording_timebase_30hz(args.data_root, rec)
        if timebase is None:
            raise ValueError("BVH not found, so the update grid cannot be checked")
        n30, decimation_step, frame_time = timebase
        ends = np.arange(args.stride, n30, args.stride)
        load_live_features(
            out, rec, ends, expected_dim=FEATURE_DIM, expected_stride=args.stride,
            expected_frame_time=frame_time,
            expected_decimation_step=decimation_step,
        )
        with np.load(artifact_path(rec, ".npz"), allow_pickle=False) as z:
            required_arrays = {
                "crop_source", "eof", "zero_feature", "decode_unavailable"
            }
            missing_arrays = required_arrays - set(z.files)
            if missing_arrays:
                raise ValueError(
                    f"NPZ is missing QC arrays: {sorted(missing_arrays)}"
                )
            crop_source = np.asarray(z["crop_source"])
            eof = np.asarray(z["eof"], dtype=bool)
            zero_feature = np.asarray(z["zero_feature"], dtype=bool)
            decode_unavailable = np.asarray(z["decode_unavailable"], dtype=bool)
            feats = np.asarray(z["feats"])
        if any(arr.shape != ends.shape for arr in (
            crop_source, eof, zero_feature, decode_unavailable
        )):
            raise ValueError("per-window QC arrays do not match the update grid")
        if not np.isin(crop_source, list(CROP_SOURCE_NAMES)).all():
            raise ValueError("crop_source contains an unknown status code")
        if not np.array_equal(zero_feature, ~np.any(feats != 0.0, axis=1)):
            raise ValueError("stored zero_feature telemetry disagrees with feats")
        meta_path = artifact_path(rec, ".json")
        if not meta_path.exists():
            raise ValueError(f"missing QC sidecar: {meta_path}")
        with open(meta_path) as handle:
            meta = json.load(handle)
        required = {
            "artifact_version", "source_kind", "alignment_kind", "sampling_kind",
            "recording", "model", "feature_dim", "stride", "bvh_frame_time_seconds",
            "bvh_decimation_step", "alignment_qc", "windows", "qc",
        }
        missing = required - set(meta)
        if missing:
            raise ValueError(f"QC sidecar is missing fields: {sorted(missing)}")
        expected = {
            "artifact_version": LIVE_ARTIFACT_VERSION,
            "source_kind": LIVE_SOURCE_KIND,
            "alignment_kind": LIVE_ALIGNMENT_KIND,
            "sampling_kind": LIVE_SAMPLING_KIND,
            "recording": rec,
            "model": args.model,
            "feature_dim": FEATURE_DIM,
            "stride": args.stride,
            "bvh_frame_time_seconds": frame_time,
            "bvh_decimation_step": decimation_step,
            "windows": len(ends),
        }
        mismatched = {k: (meta[k], value) for k, value in expected.items()
                      if meta[k] != value}
        if mismatched:
            raise ValueError(f"stored contract differs: {mismatched}")
        rows = df[df["File"] == rec]
        expected_alignment = alignment_qc(rows, frame_time)
        if meta["alignment_qc"] != expected_alignment:
            raise ValueError("stored alignment telemetry disagrees with annotations")
        expected_qc = summarize_qc(
            crop_source, eof, zero_feature, decode_unavailable
        )
        if meta["qc"] != expected_qc:
            raise ValueError("QC sidecar counts disagree with per-window telemetry")

    todo = []
    for r in recs:
        if not artifact_path(r, ".npz").exists():
            todo.append(r)
            continue
        try:
            validate_existing(r)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(
                f"{r}: incompatible existing Stage B artifact ({exc}); "
                "use a fresh --out or remove that recording's NPZ/JSON pair"
            ) from exc
        print(f"{r}: already extracted (contract verified)")

    encoder_seconds = 0.0
    encode = None
    if todo:
        encoder_started = time.perf_counter()
        encode = load_encoder(args.model, get_device())
        encoder_seconds = time.perf_counter() - encoder_started

    # group by solid block so shared blocks are fetched once
    groups = {}
    for rec in todo:
        if (RGB_DIR / f"{rec}.mp4").exists():
            groups.setdefault("local", []).append(rec)
        else:
            start, _ = locate_target(f"Online/RGB/{rec}.mp4")
            groups.setdefault(start, []).append(rec)

    import shutil as _shutil

    completed = []
    skipped = []
    recording_seconds = {}
    fetched_bytes = 0
    fetch_seconds = 0.0
    remote_blocks = 0

    def process_recording(rec, remote):
        rec_started = time.perf_counter()
        timebase = recording_timebase_30hz(args.data_root, rec)
        rows = df[df["File"] == rec]
        video = RGB_DIR / f"{rec}.mp4"
        if timebase is None or not len(rows) or not video.exists():
            print(f"{rec}: missing BVH/annotations/video, skipping")
            skipped.append(rec)
            return
        n30, decimation_step, frame_time = timebase
        clock_qc = alignment_qc(rows, frame_time)
        info = ffprobe(video)
        crop = view_crop(int(info["width"]), int(info["height"]), "overhead")
        ends = np.arange(args.stride, n30, args.stride)
        rgb_times = rgb_times_for_ends(ends, decimation_step, frame_time)
        crops, crop_source, eof, decode_unavailable = window_crops(
            video, crop, rgb_times, float(info["duration"])
        )
        feats = embed_windows(crops, encode)
        if not np.isfinite(feats).all():
            raise ValueError(f"{rec}: encoder produced NaN or infinite features")
        zero_feature = ~np.any(feats != 0.0, axis=1)
        np.savez_compressed(
            artifact_path(rec, ".npz"),
            artifact_version=np.int64(LIVE_ARTIFACT_VERSION),
            source_kind=LIVE_SOURCE_KIND,
            alignment_kind=LIVE_ALIGNMENT_KIND,
            sampling_kind=LIVE_SAMPLING_KIND,
            model=args.model,
            recording=rec,
            stride=np.int64(args.stride),
            ends=ends,
            rgb_times=rgb_times,
            bvh_frame_time_seconds=np.float64(frame_time),
            bvh_decimation_step=np.int64(decimation_step),
            feats=feats,
            crop_source=crop_source,
            eof=eof,
            decode_unavailable=decode_unavailable,
            zero_feature=zero_feature,
        )
        elapsed = time.perf_counter() - rec_started
        recording_seconds[rec] = elapsed
        qc = summarize_qc(crop_source, eof, zero_feature, decode_unavailable)
        json.dump(
            {
                "artifact_version": LIVE_ARTIFACT_VERSION,
                "source_kind": LIVE_SOURCE_KIND,
                "alignment_kind": LIVE_ALIGNMENT_KIND,
                "sampling_kind": LIVE_SAMPLING_KIND,
                "recording": rec,
                "model": args.model,
                "feature_dim": int(feats.shape[1]),
                "stride": args.stride,
                "causal": True,
                "alignment_formula": (
                    "rgb_time_seconds = decimated_end * bvh_decimation_step "
                    "* bvh_frame_time_seconds"
                ),
                "causal_sampling_note": (
                    "The selected 6 Hz decode slot is one full slot before the "
                    "nominal update slot so FFmpeg's fps filter cannot select a "
                    "future native frame."
                ),
                "nominal_causal_safety_lag_seconds": 1.0 / CROP_FPS,
                "bvh_frame_time_seconds": frame_time,
                "bvh_decimation_step": decimation_step,
                "alignment_qc": clock_qc,
                "crops_per_window": 2,
                "windows": len(ends),
                "windows_with_crops": int(np.count_nonzero(crop_source)),
                "qc": qc,
                "crop_source_codes": {
                    str(code): name for code, name in CROP_SOURCE_NAMES.items()
                },
                "processing_seconds": elapsed,
                "video_deleted": remote,
            },
            open(artifact_path(rec, ".json"), "w"), indent=2,
        )
        completed.append(rec)
        print(
            f"{rec}: {len(ends)} windows, "
            f"{qc['true_detection_windows']} detections, "
            f"{qc['reused_center_windows']} reused, "
            f"{qc['fixed_fallback_windows']} fallback, "
            f"{qc['decode_unavailable_windows']} decode-unavailable, "
            f"{qc['zero_feature_windows']} zero ({qc['eof_windows']} EOF), "
            f"{elapsed / 60:.1f} min",
            flush=True,
        )

    for start in sorted(groups, key=lambda s: (s == "local", s)):
        block = groups[start]
        remote = start != "local"
        try:
            if remote:
                if _shutil.disk_usage(".").free / 1e9 < 20:
                    raise SystemExit("under 20 GB free — aborting before block fetch")
                fetch_started = time.perf_counter()
                fetched_bytes += fetch_block(block)
                fetch_seconds += time.perf_counter() - fetch_started
                remote_blocks += 1
            for rec in block:
                process_recording(rec, remote)
        finally:
            if remote:
                for rec in block:
                    (RGB_DIR / f"{rec}.mp4").unlink(missing_ok=True)
                reset_volumes()

    elapsed_seconds = time.perf_counter() - run_started
    projected_seconds = None
    if completed:
        # Includes encoder initialization, downloads, decoding, and embedding.
        # Linear projection is intentionally simple and records its basis.
        projected_seconds = (
            encoder_seconds
            + max(elapsed_seconds - encoder_seconds, 0.0)
            * args.projection_recordings / len(completed)
        )
    summary = {
        "selection": "explicit" if args.recordings is not None else f"xsubject_{args.split}",
        "selected_recordings": recs,
        "already_present": [r for r in recs if r not in todo],
        "completed_recordings": completed,
        "skipped_recordings": skipped,
        "model": args.model,
        "stride": args.stride,
        "encoder_load_seconds": encoder_seconds,
        "run_wall_seconds": elapsed_seconds,
        "recording_processing_seconds": recording_seconds,
        "remote_blocks_fetched": remote_blocks,
        "fetched_bytes": fetched_bytes,
        "fetch_seconds": fetch_seconds,
        "projection_recordings": args.projection_recordings,
        "projection_basis_recordings": len(completed),
        "projected_wall_seconds": projected_seconds,
        "projected_wall_hours": (
            projected_seconds / 3600.0 if projected_seconds is not None else None
        ),
        "projection_note": (
            "Linear projection from this invocation's uncached completed recordings; "
            "includes encoder load, fetch, decode, and embed wall time."
        ),
    }
    summary["aggregate_qc"] = {
        "selection": summary["selection"],
        "selected_recordings": recs,
        **aggregate_sidecar_qc(out, recs),
    }
    summary_path = out / "stageb_summary.json"
    if completed or not summary_path.exists():
        summary_to_write = summary
    else:
        with open(summary_path) as handle:
            summary_to_write = json.load(handle)
        summary_to_write["aggregate_qc"] = summary["aggregate_qc"]
        summary_to_write["last_validation"] = {
            "selection": summary["selection"],
            "selected_recordings": recs,
            "run_wall_seconds": elapsed_seconds,
        }
        print(f"preserved prior timing fields at {summary_path}")
    with open(summary_path, "w") as handle:
        json.dump(summary_to_write, handle, indent=2)
    if projected_seconds is not None:
        print(
            f"projected {args.projection_recordings}-recording wall time: "
            f"{projected_seconds / 3600.0:.2f} h"
        )
    else:
        print("timing projection unavailable: no uncached recording completed")
    print("wrote", summary_path)
    if skipped:
        raise SystemExit(f"incomplete extraction; skipped recordings: {skipped}")
    print("done", out)


if __name__ == "__main__":
    main()
