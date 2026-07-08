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

Usage:
  PYTHONPATH=src python scripts/phase15_t1_prepare.py --out data/ikea_asm/processed_t1
  PYTHONPATH=src python scripts/phase15_t1_prepare.py --dataset inhard \
      --out data/processed_xsubject_t1
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from har import bvh
from har.ikea_prepare import normalize_clip, sample_clip
from har.prepare_data import S_TRAIN, S_VAL, XSUBJECT_VAL
from har.stream_eval import (
    ikea_pose_path,
    ikea_timeline,
    inhard_timeline,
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


def build_inhard_split(df, recs, keep_indices, class_map, args, bg_id):
    X, y, meta = [], [], []
    for rec in recs:
        bvh_path = next(Path(args.data_root).glob(f"**/Skeleton/{rec}.bvh"), None)
        if bvh_path is None:
            print(f"  {rec}: BVH not found, skipping")
            continue
        pos, _, step = load_recording_positions(bvh_path, keep_indices)
        if len(pos) == 0:
            continue
        gt, _ = inhard_timeline(df[df["File"] == rec], len(pos), step, class_map)
        for end in range(args.stride, len(pos), args.stride):
            start = max(0, end - args.window + 1)
            clip = pos[start : end + 1].copy()
            if start == 0 and len(clip) < args.window:  # recording head: pad like harness
                clip = np.concatenate([np.repeat(clip[:1], args.window - len(clip), 0), clip])
            clip -= clip[0:1, 0:1, :]
            label = window_label(gt, start, end, args.min_overlap)
            X.append(clip.transpose(2, 0, 1))
            y.append(bg_id if label is None else label)
            meta.append(meta_row(rec, start, end, label, 30.0))
        print(f"  {rec}: done")
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), meta, None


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
    ap.add_argument("--rgb-source", default=None,
                    help="IKEA only: trimmed features npz -> oracle per-window "
                         "rgb_dinov3.npz for T1-fusion training")
    args = ap.parse_args()

    ikea = args.dataset == "ikea"
    src = Path(args.source or ("data/ikea_asm/processed" if ikea else "data/processed_xsubject"))
    args.window = args.window or (72 if ikea else 60)
    args.stride = args.stride or (24 if ikea else 30)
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
                assert len(rgb) == len(y)
                rgb_out[split] = rgb
            print(f"{split}: X={X.shape} bg fraction {(y == bg_id).mean():.3f}")
        if rgb_out:
            np.savez_compressed(out / "rgb_dinov3.npz", **rgb_out)
            print("wrote oracle rgb features", out / "rgb_dinov3.npz")
    else:
        if args.rgb_source:
            raise SystemExit("--rgb-source is IKEA-only")
        class_map = {int(c["meta_num"]): int(c["id"]) for c in classes}
        parents = json.load(open(src / "parents.json"))
        df = pd.read_csv(next(Path(args.data_root).glob("**/InHARD.csv")))
        all_recs = S_TRAIN + S_VAL
        splits = {
            "train": [r for r in all_recs if r[:3] not in XSUBJECT_VAL],
            "val": [r for r in all_recs if r[:3] in XSUBJECT_VAL],
        }
        for split, recs in splits.items():
            X, y, meta, _ = build_inhard_split(
                df, recs, parents["keep_indices"], class_map, args, bg_id)
            np.savez_compressed(out / f"{split}.npz", X=X, y=y)
            json.dump(meta, open(out / f"{split}_meta.json", "w"))
            print(f"{split}: X={X.shape} bg fraction {(y == bg_id).mean():.3f}")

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
