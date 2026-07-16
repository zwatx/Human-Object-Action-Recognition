"""Phase 15 T1: window-sampled streaming training data with a background class.

Builds sliding-window clips (same window contract as the streaming harness)
from full recordings; a window is labeled with the action class covering
>= --min-overlap of its span, else background (new last class). Streaming-
variant training data only — the trimmed datasets are untouched.

IKEA (default): pose-cache windows, W=72 resampled to 64, 24 fps.
  Optional --rgb-source adds oracle per-window features (max-overlap GT
  segment feature from the trimmed cache, else most recent past, else
  zeros) for T1-fusion training.
InHARD (--dataset inhard): BVH 30 Hz windows, W=60 raw frames, first-frame
  root translation — exactly what the streaming harness feeds at eval.
  --rgb-stream consumes exact per-recording Stage B grids for live-trained
  T1-fusion; it never substitutes oracle or zero features for missing files.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/phase15_t1_prepare.py \
      --out data/ikea_asm/processed_t1
  PYTHONPATH=src .venv/bin/python scripts/phase15_t1_prepare.py --dataset inhard \
      --out data/processed_xsubject_t1
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from har.ikea_prepare import normalize_clip, sample_clip
from har.prepare_data import S_TRAIN, S_VAL, XSUBJECT_VAL
from har.stream_eval import (
    LIVE_ALIGNMENT_KIND,
    LIVE_ARTIFACT_VERSION,
    LIVE_MODEL,
    LIVE_SAMPLING_KIND,
    ikea_pose_path,
    ikea_timeline,
    inhard_timeline,
    load_live_features,
    load_recording_positions,
    oracle_window_features,
)

BG_LABEL = "background"


def window_label(gt, start, end, min_overlap):
    span = gt[start : end + 1]
    ids, counts = np.unique(span[span >= 0], return_counts=True)
    if len(ids) and counts.max() >= min_overlap * len(span):
        return int(ids[counts.argmax()])
    return None  # background


def meta_row(rec, start, end, label, fps):
    return {"file": rec, "row": -1, "subject": "", "expert": False,
            "action": BG_LABEL if label is None else "",
            "start_frame": int(start), "end_frame": int(end),
            "duration": float((end - start + 1) / fps)}


def build_ikea_split(database, scans, cache, label_to_id, args, bg_id, rgb_lookup):
    X, y, meta, feats = [], [], [], []
    for scan in scans:
        pose_p = ikea_pose_path(cache, scan)
        if not pose_p.exists():
            print(f"  {scan}: pose cache missing, skipping")
            continue
        pose = np.load(pose_p, mmap_mode="r")
        if len(pose) == 0:
            continue
        gt, _ = ikea_timeline(database[scan]["annotation"], len(pose), label_to_id)
        ends = np.arange(args.stride, len(pose), args.stride)
        for end in ends:
            start = max(0, end - args.window + 1)
            label = window_label(gt, start, end, args.min_overlap)
            X.append(normalize_clip(sample_clip(pose, start, end, 64)))
            y.append(bg_id if label is None else label)
            meta.append(meta_row(scan, start, end, label, 24.0))
        if rgb_lookup is not None:
            spans, feat_arr = rgb_lookup(scan)
            feats.append(oracle_window_features(spans, feat_arr, ends, args.window))
    rgb = np.concatenate(feats) if feats else None
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), meta, rgb


def build_inhard_split(df, recs, keep_indices, class_map, args, bg_id, rgb_lookup):
    X, y, meta, feats = [], [], [], []
    for rec in recs:
        bvh_path = next(Path(args.data_root).glob(f"**/Skeleton/{rec}.bvh"), None)
        if bvh_path is None:
            if rgb_lookup is not None:
                raise FileNotFoundError(
                    f"{rec}: BVH not found; refusing a partially aligned RGB split"
                )
            print(f"  {rec}: BVH not found, skipping")
            continue
        pos, _, step, frame_time = load_recording_positions(bvh_path, keep_indices)
        if len(pos) == 0:
            if rgb_lookup is not None:
                raise ValueError(
                    f"{rec}: empty BVH timeline; refusing a partially aligned RGB split"
                )
            continue
        gt, _ = inhard_timeline(df[df["File"] == rec], len(pos), step, class_map)
        ends = np.arange(args.stride, len(pos), args.stride)
        for end in ends:
            start = max(0, end - args.window + 1)
            clip = pos[start : end + 1].copy()
            if start == 0 and len(clip) < args.window:  # recording head: pad like harness
                clip = np.concatenate([np.repeat(clip[:1], args.window - len(clip), 0), clip])
            clip -= clip[0:1, 0:1, :]
            label = window_label(gt, start, end, args.min_overlap)
            X.append(clip.transpose(2, 0, 1))
            y.append(bg_id if label is None else label)
            meta.append(meta_row(rec, start, end, label, 30.0))
        if rgb_lookup is not None:
            feats.append(rgb_lookup(rec, ends, args.window, frame_time, step))
        print(f"  {rec}: done")
    rgb = np.concatenate(feats) if feats else None
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), meta, rgb


def make_inhard_rgb_lookup(source_dir, rgb_source, df):
    """rec -> (spans, features) from the trimmed meta; InHARD meta keys
    features by CSV row, frame spans come from the CSV at 30 Hz (step 4)."""
    feats = np.load(rgb_source)
    by_rec = {"train": {}, "val": {}}
    feature_dim = None
    for part in ("train", "val"):
        meta = json.load(open(Path(source_dir) / f"{part}_meta.json"))
        if any(m.get("row", -1) < 0 for m in meta):
            raise ValueError(
                f"{source_dir} contains window-level {part} metadata; "
                "--rgb-source requires the trimmed segment-level directory"
            )
        if part not in feats or feats[part].ndim != 2 or len(feats[part]) != len(meta):
            raise ValueError(
                f"{rgb_source}: {part} features are not aligned with {part}_meta.json"
            )
        if feature_dim is None:
            feature_dim = feats[part].shape[1]
        elif feats[part].shape[1] != feature_dim:
            raise ValueError(f"{rgb_source}: train/val feature dimensions differ")
        for i, m in enumerate(meta):
            row = df.loc[m["row"]]
            start = int(np.floor(int(row["Action_start_bvh_frame"]) / 4))
            end = int(np.ceil(int(row["Action_end_bvh_frame"]) / 4)) - 1
            by_rec[part].setdefault(m["file"], []).append((start, max(end, start), i))

    def lookup(rec, ends, window, _frame_time, _step):
        for part in ("train", "val"):
            if rec in by_rec[part]:
                return oracle_window_features(
                    sorted(by_rec[part][rec]), feats[part], ends, window
                )
        raise ValueError(
            f"{rec}: no segment-level oracle feature mapping; refusing zero fallback"
        )

    return lookup


def make_inhard_live_rgb_lookup(rgb_stream, stride):
    """Build a strict per-recording live-feature loader with one shared dim."""
    feature_dim = None

    def lookup(rec, ends, _window, frame_time, step):
        nonlocal feature_dim
        arr = load_live_features(
            rgb_stream, rec, ends, expected_dim=feature_dim,
            expected_stride=stride,
            expected_frame_time=frame_time,
            expected_decimation_step=step,
        )
        if feature_dim is None:
            feature_dim = arr.shape[1]
        return arr

    return lookup


def make_ikea_rgb_lookup(source_dir, rgb_source):
    """scan -> (spans, feature array) using the TRIMMED meta/features caches,
    mirroring the harness oracle assignment."""
    feats = np.load(rgb_source)
    by_scan = {"train": {}, "val": {}}
    for part in ("train", "val"):
        for i, m in enumerate(json.load(open(Path(source_dir) / f"{part}_meta.json"))):
            by_scan[part].setdefault(m["file"], []).append(
                (int(m["start_frame"]), int(m["end_frame"]), i)
            )

    def lookup(scan):
        for part in ("train", "val"):
            if scan in by_scan[part]:
                return sorted(by_scan[part][scan]), feats[part]
        return [], feats["train"]

    return lookup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ikea", "inhard"], default="ikea")
    ap.add_argument("--segments", default="data/ikea_asm/action_annotations/gt_segments.json")
    ap.add_argument("--source", default=None,
                    help="trimmed processed dir (default per dataset)")
    ap.add_argument("--cache", default="data/ikea_asm/pose_dev3")
    ap.add_argument("--data-root", default="data/InHARD")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=None, help="default 72 ikea / 60 inhard")
    ap.add_argument("--stride", type=int, default=None, help="default 24 ikea / 30 inhard")
    ap.add_argument("--min-overlap", type=float, default=0.5)
    rgb_group = ap.add_mutually_exclusive_group()
    rgb_group.add_argument(
        "--rgb-source", default=None,
        help="trimmed features npz -> oracle per-window features npz "
             "(rgb_dinov3.npz ikea / rgb_dinov2.npz inhard) for "
             "T1-fusion training",
    )
    rgb_group.add_argument(
        "--rgb-stream", default=None,
        help="InHARD only: directory of per-recording live Stage B NPZs; "
             "requires exact stride-15 end grids and writes rgb_dinov2_live.npz",
    )
    args = ap.parse_args()

    ikea = args.dataset == "ikea"
    src = Path(args.source or ("data/ikea_asm/processed" if ikea else "data/processed_xsubject"))
    args.window = args.window or (72 if ikea else 60)
    args.stride = args.stride or (24 if ikea else 30)
    if args.rgb_stream and ikea:
        raise SystemExit("--rgb-stream currently supports InHARD only")
    if args.rgb_stream and args.stride != 15:
        raise SystemExit("--rgb-stream requires --stride 15 for matched S1 training")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.load(open(src / "classes.json"))
    bg_id = len(classes)

    rgb_out = {}
    if ikea:
        label_to_id = {c["label"]: int(c["id"]) for c in classes}
        database = json.load(open(args.segments))["database"]
        rgb_lookup = make_ikea_rgb_lookup(src, args.rgb_source) if args.rgb_source else None
        for split, subset in (("train", "training"), ("val", "testing")):
            scans = sorted(k for k, v in database.items() if v["subset"] == subset)
            X, y, meta, rgb = build_ikea_split(
                database, scans, args.cache, label_to_id, args, bg_id, rgb_lookup)
            np.savez_compressed(out / f"{split}.npz", X=X, y=y)
            json.dump(meta, open(out / f"{split}_meta.json", "w"))
            if rgb is not None:
                if len(rgb) != len(y):
                    raise ValueError(
                        f"{split}: RGB/window row mismatch: {len(rgb)} != {len(y)}"
                    )
                rgb_out[split] = rgb
            print(f"{split}: X={X.shape} bg fraction {(y == bg_id).mean():.3f}")
        if rgb_out:
            np.savez_compressed(out / "rgb_dinov3.npz", **rgb_out)
            print("wrote oracle rgb features", out / "rgb_dinov3.npz")
    else:
        class_map = {int(c["meta_num"]): int(c["id"]) for c in classes}
        parents = json.load(open(src / "parents.json"))
        df = pd.read_csv(next(Path(args.data_root).glob("**/InHARD.csv")))
        if args.rgb_stream:
            rgb_lookup = make_inhard_live_rgb_lookup(args.rgb_stream, args.stride)
        elif args.rgb_source:
            rgb_lookup = make_inhard_rgb_lookup(src, args.rgb_source, df)
        else:
            rgb_lookup = None
        all_recs = S_TRAIN + S_VAL
        splits = {
            "train": [r for r in all_recs if r[:3] not in XSUBJECT_VAL],
            "val": [r for r in all_recs if r[:3] in XSUBJECT_VAL],
        }
        for split, recs in splits.items():
            X, y, meta, rgb = build_inhard_split(
                df, recs, parents["keep_indices"], class_map, args, bg_id, rgb_lookup)
            np.savez_compressed(out / f"{split}.npz", X=X, y=y)
            json.dump(meta, open(out / f"{split}_meta.json", "w"))
            if rgb is not None:
                if len(rgb) != len(y):
                    raise ValueError(
                        f"{split}: RGB/window row mismatch: {len(rgb)} != {len(y)}"
                    )
                rgb_out[split] = rgb
            print(f"{split}: X={X.shape} bg fraction {(y == bg_id).mean():.3f}")
        if rgb_out:
            rgb_name = "rgb_dinov2_live.npz" if args.rgb_stream else "rgb_dinov2.npz"
            np.savez_compressed(
                out / rgb_name, **rgb_out,
                source_kind="live" if args.rgb_stream else "oracle",
                stride=np.int64(args.stride),
                **({
                    "source_artifact_version": np.int64(LIVE_ARTIFACT_VERSION),
                    "alignment_kind": LIVE_ALIGNMENT_KIND,
                    "sampling_kind": LIVE_SAMPLING_KIND,
                    "model": LIVE_MODEL,
                } if args.rgb_stream else {}),
            )
            print(
                f"wrote {'live' if args.rgb_stream else 'oracle'} rgb features",
                out / rgb_name,
            )

    json.dump(classes + [{"id": bg_id, "label": BG_LABEL,
                          **({"meta_num": -1} if not ikea else {})}],
              open(out / "classes.json", "w"), indent=2)
    for name in ("parents.json", "verb_groups.json"):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    json.dump({k: v for k, v in vars(args).items()}, open(out / "t1_config.json", "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
