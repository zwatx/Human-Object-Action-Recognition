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

from har.ikea_prepare import normalize_clip, sample_clip
from har.stream_eval import ikea_pose_path, ikea_timeline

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


def build_split(database, scans, cache, label_to_id, window, stride, min_overlap, bg_id):
    X, y, meta = [], [], []
    for scan in scans:
        pose_p = ikea_pose_path(cache, scan)
        if not pose_p.exists():
            print(f"  {scan}: pose cache missing, skipping")
            continue
        pose = np.load(pose_p, mmap_mode="r")
        if len(pose) == 0:
            continue
        gt, _ = ikea_timeline(database[scan]["annotation"], len(pose), label_to_id)
        for end in range(stride, len(pose), stride):
            start = max(0, end - window + 1)
            label = window_label(gt, start, end, min_overlap)
            X.append(normalize_clip(sample_clip(pose, start, end, 64)))
            y.append(bg_id if label is None else label)
            meta.append(meta_row(scan, start, end, label, 24.0))
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="data/ikea_asm/action_annotations/gt_segments.json")
    ap.add_argument("--source", default="data/ikea_asm/processed")
    ap.add_argument("--cache", default="data/ikea_asm/pose_dev3")
    ap.add_argument("--out", default="data/ikea_asm/processed_t1")
    ap.add_argument("--window", type=int, default=72)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--min-overlap", type=float, default=0.5)
    args = ap.parse_args()

    src = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.load(open(src / "classes.json"))
    label_to_id = {c["label"]: int(c["id"]) for c in classes}
    bg_id = len(classes)
    database = json.load(open(args.segments))["database"]

    for split, subset in (("train", "training"), ("val", "testing")):
        scans = sorted(k for k, v in database.items() if v["subset"] == subset)
        X, y, meta = build_split(
            database, scans, args.cache, label_to_id,
            args.window, args.stride, args.min_overlap, bg_id,
        )
        np.savez_compressed(out / f"{split}.npz", X=X, y=y)
        json.dump(meta, open(out / f"{split}_meta.json", "w"))
        bg_frac = float((y == bg_id).mean())
        print(f"{split}: X={X.shape} bg fraction {bg_frac:.3f}")

    json.dump(classes + [{"id": bg_id, "label": BG_LABEL}],
              open(out / "classes.json", "w"), indent=2)
    for name in ("parents.json", "verb_groups.json"):
        shutil.copy(src / name, out / name)
    json.dump(vars(args), open(out / "t1_config.json", "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
