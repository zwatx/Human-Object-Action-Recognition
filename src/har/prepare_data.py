"""Convert InHARD BVH recordings + InHARD.csv annotations into training tensors.

Output: data/processed/{train,val}.npz with
  X: (N, 3, T, V) float32 world-space joint positions, first-frame-root-centered
  y: (N,) int64 meta-action class ids
  meta: per-sample record info (file, subject, action label, duration)

Usage: python -m har.prepare_data --data-root data/InHARD
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bvh

# Official split from https://github.com/vhavard/InHARD (S_train / S_val)
S_TRAIN = [
    "P01_R01", "P01_R03", "P03_R01", "P03_R03", "P03_R04", "P04_R02", "P05_R03",
    "P05_R04", "P06_R01", "P07_R01", "P07_R02", "P08_R02", "P08_R04", "P09_R01",
    "P09_R03", "P10_R01", "P10_R02", "P10_R03", "P11_R02", "P12_R01", "P12_R02",
    "P13_R02", "P14_R01", "P15_R01", "P15_R02", "P16_R02",
]
S_VAL = [
    "P01_R02", "P02_R01", "P02_R02", "P04_R01", "P05_R01", "P05_R02", "P08_R01",
    "P08_R03", "P09_R02", "P11_R01", "P14_R02", "P16_R01",
]

# Strict cross-subject val: all classes on both sides, expert recordings on both
# sides, val ~=25%, and P02 remains unseen as in the official split.
XSUBJECT_VAL = {"P02", "P05", "P06", "P07"}

EXPERTS = {
    "P03_R03", "P07_R01", "P07_R02", "P08_R04", "P09_R01", "P10_R03", "P14_R01",
    "P15_R01", "P15_R02", "P02_R02", "P08_R03", "P09_R02", "P14_R02",
}

OUT_FPS = 30.0  # BVH is 120 Hz; downsample
T_OUT = 120  # 4 s window at 30 Hz; shorter actions are edge-padded, longer center-cropped

# 21 major body joints (drop 38 Perception-Neuron finger joints for the baseline).
BODY_JOINTS = [
    "Hips", "RightUpLeg", "RightLeg", "RightFoot", "LeftUpLeg", "LeftLeg", "LeftFoot",
    "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
]


def select_body_joints(names, parents):
    """Return (keep_indices, remapped_parents) for the BODY_JOINTS subset.

    Each kept joint's parent is remapped to its nearest kept ancestor.
    """
    keep = [names.index(n) for n in BODY_JOINTS]
    old_to_new = {old: new for new, old in enumerate(keep)}
    new_parents = []
    for old in keep:
        p = parents[old]
        while p >= 0 and p not in old_to_new:
            p = parents[p]
        new_parents.append(old_to_new.get(p, -1))
    return keep, new_parents


def segment_to_tensor(pos, t_out=T_OUT):
    """pos: (T, V, 3) -> ((3, t_out, V), (t_out,), (t_out,))."""
    pos = pos - pos[0:1, 0:1, :]  # translate so root of first frame is origin
    T = pos.shape[0]
    if T == 1:
        prog = np.zeros(1, dtype=np.float32)
    else:
        prog = np.linspace(0.0, 1.0, T, dtype=np.float32)
    mask = np.ones(T, dtype=np.float32)
    if T >= t_out:
        s = (T - t_out) // 2
        pos = pos[s : s + t_out]
        prog = prog[s : s + t_out]
        mask = mask[s : s + t_out]
    else:
        pad = np.repeat(pos[-1:], t_out - T, axis=0)  # repeat last frame
        pos = np.concatenate([pos, pad], axis=0)
        prog = np.concatenate([prog, np.repeat(prog[-1:], t_out - T, axis=0)], axis=0)
        mask = np.concatenate([mask, np.zeros(t_out - T, dtype=np.float32)], axis=0)
    return pos.transpose(2, 0, 1).astype(np.float32), prog, mask  # (3, T, V), (T,), (T,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/InHARD")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", choices=["official", "xsubject"], default="official")
    args = ap.parse_args()
    root = Path(args.data_root)
    if args.out is None:
        args.out = "data/processed" if args.split == "official" else "data/processed_xsubject"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(next(root.glob("**/InHARD.csv")))
    print(f"{len(df)} annotation rows, columns: {list(df.columns)}")

    splits = {"train": [], "val": []}
    progs = {"train": [], "val": []}
    prog_masks = {"train": [], "val": []}
    metas = {"train": [], "val": []}
    skipped = 0
    hierarchy = None

    for file_name, group in df.groupby("File"):
        if args.split == "official":
            split = "train" if file_name in S_TRAIN else "val" if file_name in S_VAL else None
        else:
            if file_name in S_TRAIN + S_VAL:
                split = "val" if file_name[:3] in XSUBJECT_VAL else "train"
            else:
                split = None
        if split is None:
            print(f"  {file_name}: not in {args.split} split, skipping")
            continue
        bvh_path = next(root.glob(f"**/Skeleton/{file_name}.bvh"), None)
        if bvh_path is None:
            print(f"  {file_name}: BVH not found, skipping {len(group)} rows")
            skipped += len(group)
            continue
        mocap = bvh.load(str(bvh_path))
        if hierarchy is None:
            keep, new_parents = select_body_joints(mocap.joint_names, mocap.parents)
            hierarchy = {
                "names": [mocap.joint_names[i] for i in keep],
                "parents": new_parents,
                "center": 0,
                "keep_indices": keep,
            }
            with open(out / "parents.json", "w") as f:
                json.dump(hierarchy, f, indent=2)
        step = max(1, round((1.0 / mocap.frame_time) / OUT_FPS))
        pos_all = mocap.world_positions()[:, hierarchy["keep_indices"], :]  # (T, 21, 3)
        for csv_row, row in group.iterrows():
            s, e = int(row["Action_start_bvh_frame"]), int(row["Action_end_bvh_frame"])
            if e <= s or e > pos_all.shape[0]:
                skipped += 1
                continue
            seg = pos_all[s:e:step]
            if seg.shape[0] < 4:
                skipped += 1
                continue
            clip, prog, prog_mask = segment_to_tensor(seg)
            splits[split].append(clip)
            progs[split].append(prog)
            prog_masks[split].append(prog_mask)
            metas[split].append(
                {
                    "file": file_name,
                    "row": int(csv_row),  # CSV data-row index: key into RGB features
                    "subject": row["Subject"],
                    "expert": file_name in EXPERTS,
                    "action": row["Action_label"],
                    "meta_num": int(row["Meta_action_class_number"]),
                    "meta_label": row["Meta_action_label"],
                    "duration": float(row["Duration_sec"]),
                }
            )
        print(f"  {file_name} -> {split}: {len(group)} rows (total kept {sum(len(v) for v in splits.values())})")

    # class ids: contiguous, shared across splits, ordered by meta_action_number
    all_meta = metas["train"] + metas["val"]
    classes = sorted({(m["meta_num"], m["meta_label"]) for m in all_meta})
    cls_id = {num: i for i, (num, _) in enumerate(classes)}
    for split in ("train", "val"):
        X = np.stack(splits[split])
        y = np.array([cls_id[m["meta_num"]] for m in metas[split]], dtype=np.int64)
        prog = np.stack(progs[split]).astype(np.float32)
        prog_mask = np.stack(prog_masks[split]).astype(np.float32)
        np.savez_compressed(out / f"{split}.npz", X=X, y=y, prog=prog, prog_mask=prog_mask)
        with open(out / f"{split}_meta.json", "w") as f:
            json.dump(metas[split], f)
        print(f"{split}: X={X.shape} y={y.shape} prog={prog.shape} prog_mask={prog_mask.shape}")
    with open(out / "classes.json", "w") as f:
        json.dump([{"id": i, "meta_num": num, "label": lbl} for i, (num, lbl) in enumerate(classes)], f, indent=2)
    print(f"{len(classes)} classes, skipped {skipped} segments")


if __name__ == "__main__":
    main()
