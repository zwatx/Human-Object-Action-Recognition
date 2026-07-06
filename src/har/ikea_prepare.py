"""Prepare IKEA ASM trimmed pose clips for the existing HAR training contract.

Usage:
  python -m har.ikea_prepare
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

POSE_MARKER = "/dev3/predictions/pose2d/keypoint_rcnn/"
FRAME_PREFIX = "scan_video_"
FRAME_SUFFIX = "_keypoints.json"
VIDEO_WIDTH = 1920.0
VIDEO_HEIGHT = 1080.0
EXPECTED_TRAIN = 3903
EXPECTED_VAL = 1832

COCO_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
COCO_PARENTS = [-1, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 5, 6, 11, 12, 13, 14]

VERB_GROUPS = {
    "pick up": [
        "pick up leg",
        "pick up table top",
        "pick up shelf",
        "pick up side panel",
        "pick up front panel",
        "pick up back panel",
        "pick up bottom panel",
        "pick up pin",
    ],
    "lay down": [
        "lay down leg",
        "lay down table top",
        "lay down shelf",
        "lay down side panel",
        "lay down front panel",
        "lay down back panel",
        "lay down bottom panel",
    ],
    "push": ["push table top", "push table"],
    "flip": ["flip table top", "flip table", "flip shelf"],
    "attach": [
        "attach shelf to table",
        "attach drawer side panel",
        "attach drawer back panel",
    ],
    "align": [
        "align leg screw with table thread",
        "align side panel holes with front panel dowels",
    ],
}


def parse_pose_name(name):
    if POSE_MARKER not in name or not name.endswith(FRAME_SUFFIX):
        return None
    scan_key, file_name = name.split(POSE_MARKER, 1)
    if not file_name.startswith(FRAME_PREFIX):
        return None
    frame_text = file_name[len(FRAME_PREFIX):-len(FRAME_SUFFIX)]
    if not frame_text.isdigit():
        return None
    return scan_key, int(frame_text)


def cache_path(cache_dir, scan_key):
    return cache_dir / f"{scan_key.replace('/', '__')}.npy"


def stats_path(cache_dir, scan_key):
    return cache_dir / f"{scan_key.replace('/', '__')}.stats.json"


def read_actions(path):
    labels = [line.strip() for line in open(path) if line.strip()]
    if labels[-1] != "other":
        raise ValueError(f"expected final action label to be 'other', got {labels[-1]!r}")
    labels = labels[:-1]
    if len(labels) != 31:
        raise ValueError(f"expected 31 IKEA action classes after dropping other, got {len(labels)}")
    if "NA" in labels or "other" in labels:
        raise ValueError("action labels must not include NA or other")
    return labels


def read_segments(path):
    data = json.load(open(path))
    return data["database"]


def group_pose_files(zf, scan_keys):
    wanted = set(scan_keys)
    grouped = defaultdict(list)
    for info in zf.infolist():
        parsed = parse_pose_name(info.filename)
        if parsed is None:
            continue
        scan_key, frame = parsed
        if scan_key in wanted:
            grouped[scan_key].append((frame, info.filename))
    for files in grouped.values():
        files.sort()
    return grouped


def selected_person_frame(data):
    people = data.get("people", [])
    if not people:
        return np.zeros((17, 3), dtype=np.float32), 1, 0
    person = max(people, key=lambda p: p.get("score", 0.0))
    keypoints = np.array(person["pose_keypoints_2d"], dtype=np.float32).reshape(17, 3)
    return keypoints, 0, int(len(people) > 1)


def build_scan_cache(zf, cache_dir, scan_key, files):
    out_path = cache_path(cache_dir, scan_key)
    sidecar_path = stats_path(cache_dir, scan_key)
    if out_path.exists():
        if sidecar_path.exists():
            return json.load(open(sidecar_path))
        return {"frames": 0, "empty": 0, "multi": 0}

    if files:
        pose = np.zeros((files[-1][0] + 1, 17, 3), dtype=np.float32)
    else:
        pose = np.zeros((0, 17, 3), dtype=np.float32)

    stats = {"frames": len(files), "empty": 0, "multi": 0}
    for frame, name in files:
        with zf.open(name) as f:
            data = json.load(f)
        keypoints, empty, multi = selected_person_frame(data)
        pose[frame] = keypoints
        stats["empty"] += empty
        stats["multi"] += multi

    np.save(out_path, pose)
    json.dump(stats, open(sidecar_path, "w"), indent=2)
    return stats


def build_pose_caches(zf, cache_dir, scan_keys, grouped):
    cache_dir.mkdir(parents=True, exist_ok=True)
    total = Counter()
    for i, scan_key in enumerate(scan_keys, start=1):
        stats = build_scan_cache(zf, cache_dir, scan_key, grouped.get(scan_key, []))
        total.update(stats)
        if i == 1 or i % 25 == 0 or i == len(scan_keys):
            print(f"pose cache {i}/{len(scan_keys)}: {scan_key}")
    return total


def sample_clip(pose, start, end, frames):
    idx = np.rint(np.linspace(start, end, num=frames)).astype(np.int64)
    clip = np.zeros((frames, 17, 3), dtype=np.float32)
    valid = (idx >= 0) & (idx < len(pose))
    if valid.any():
        clip[valid] = pose[idx[valid]]
    return clip


def normalize_clip(clip):
    out = np.zeros((3, clip.shape[0], clip.shape[1]), dtype=np.float32)
    present = clip[:, :, 2] > 0
    out[0][present] = (clip[:, :, 0][present] - VIDEO_WIDTH / 2.0) / (VIDEO_WIDTH / 2.0)
    out[1][present] = (clip[:, :, 1][present] - VIDEO_HEIGHT / 2.0) / (VIDEO_HEIGHT / 2.0)
    out[2] = np.clip(clip[:, :, 2] / 20.0, 0.0, 1.0)
    return out


def make_meta(scan_key, row_index, label, start, end):
    return {
        "file": scan_key,
        "row": int(row_index),
        "subject": "",
        "expert": False,
        "action": label,
        "start_frame": int(start),
        "end_frame": int(end),
        "duration": float((end - start + 1) / 24.0),
    }


def write_split(out_dir, split, clips, labels, meta, frames):
    if clips:
        X = np.stack(clips).astype(np.float32)
    else:
        X = np.zeros((0, 3, frames, 17), dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    np.savez_compressed(out_dir / f"{split}.npz", X=X, y=y)
    json.dump(meta, open(out_dir / f"{split}_meta.json", "w"))
    print(f"{split}: X={X.shape} y={y.shape}")


def write_metadata(out_dir, action_labels):
    classes = [{"id": i, "label": label} for i, label in enumerate(action_labels)]
    parents = {"names": COCO_NAMES, "parents": COCO_PARENTS, "center": 0}
    json.dump(classes, open(out_dir / "classes.json", "w"), indent=2)
    json.dump(parents, open(out_dir / "parents.json", "w"), indent=2)
    json.dump(VERB_GROUPS, open(out_dir / "verb_groups.json", "w"), indent=2)


def validate_verb_groups(action_labels):
    labels = set(action_labels)
    missing = sorted({label for group in VERB_GROUPS.values() for label in group} - labels)
    if missing:
        raise ValueError(f"verb_groups labels missing from classes: {missing}")


def prepare_clips(database, scan_keys, cache_dir, action_labels, frames):
    label_to_id = {label: i for i, label in enumerate(action_labels)}
    splits = {"train": [], "val": []}
    ys = {"train": [], "val": []}
    metas = {"train": [], "val": []}
    counts = {"train": Counter(), "val": Counter()}
    row_index = 0

    for scan_key in sorted(database):
        entry = database[scan_key]
        use_scan = scan_key in scan_keys
        pose = None
        if use_scan:
            pose = np.load(cache_path(cache_dir, scan_key), mmap_mode="r")
        for ann in entry["annotation"]:
            label = ann["label"]
            start, end = ann["segment"]
            if use_scan and label not in {"NA", "other"}:
                if label not in label_to_id:
                    raise ValueError(f"unknown IKEA action label {label!r}")
                split = "train" if entry["subset"] == "training" else "val"
                clip = normalize_clip(sample_clip(pose, int(start), int(end), frames))
                splits[split].append(clip)
                ys[split].append(label_to_id[label])
                metas[split].append(make_meta(scan_key, row_index, label, int(start), int(end)))
                counts[split][label] += 1
            row_index += 1

    return splits, ys, metas, counts


def print_counts(counts, action_labels):
    print(f"clip counts: train {sum(counts['train'].values())}, val {sum(counts['val'].values())}")
    print("per-class counts:")
    for label in action_labels:
        train_n = counts["train"][label]
        val_n = counts["val"][label]
        print(f"  {label}: train {train_n} val {val_n} total {train_n + val_n}")


def print_pose_stats(stats):
    frames = stats["frames"]
    empty_pct = 100.0 * stats["empty"] / frames if frames else 0.0
    multi_pct = 100.0 * stats["multi"] / frames if frames else 0.0
    print(f"pose frames with empty people: {empty_pct:.2f}% ({stats['empty']}/{frames})")
    print(f"pose frames with >1 person: {multi_pct:.2f}% ({stats['multi']}/{frames})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/ikea_asm/_zips/pose_annotations.zip")
    ap.add_argument("--segments", default="data/ikea_asm/action_annotations/gt_segments.json")
    ap.add_argument(
        "--actions",
        default="data/ikea_asm/utility/ANU_ikea_dataset/indexing_files/atomic_action_list.txt",
    )
    ap.add_argument("--out", default="data/ikea_asm/processed")
    ap.add_argument("--cache", default="data/ikea_asm/pose_dev3")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    action_labels = read_actions(args.actions)
    validate_verb_groups(action_labels)
    database = read_segments(args.segments)
    scan_keys = sorted(database)
    if args.limit is not None:
        scan_keys = scan_keys[:args.limit]

    print(f"{len(scan_keys)} scans selected")
    if all(cache_path(Path(args.cache), key).exists() for key in scan_keys):
        # every per-scan cache is already built (e.g. Phase 12's ViTPose
        # caches) — the raw pose zip is not needed and may be absent
        print("all pose caches present; skipping pose zip")
        stats = Counter()
    else:
        with ZipFile(args.zip) as zf:
            grouped = group_pose_files(zf, scan_keys)
            print(f"grouped dev3 pose files for {len(grouped)}/{len(scan_keys)} selected scans")
            stats = build_pose_caches(zf, Path(args.cache), scan_keys, grouped)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, ys, metas, counts = prepare_clips(database, set(scan_keys), Path(args.cache), action_labels, args.frames)
    if args.limit is None:
        assert len(ys["train"]) == EXPECTED_TRAIN, f"expected train {EXPECTED_TRAIN}, got {len(ys['train'])}"
        assert len(ys["val"]) == EXPECTED_VAL, f"expected val {EXPECTED_VAL}, got {len(ys['val'])}"
    assert len(action_labels) == 31, f"expected 31 classes, got {len(action_labels)}"

    write_split(out_dir, "train", splits["train"], ys["train"], metas["train"], args.frames)
    write_split(out_dir, "val", splits["val"], ys["val"], metas["val"], args.frames)
    write_metadata(out_dir, action_labels)

    print_counts(counts, action_labels)
    print_pose_stats(stats)


if __name__ == "__main__":
    main()
