"""Frame-level causal temporal action segmentation (TAS) on InHARD skeletons.

First-principles rebuild (docs/first_principles_rethink.md, Step 0/1): instead of
average-pooled 1.5 s ST-GCN windows feeding a frozen 6 s TCN, run one end-to-end
causal model over every frame at 15 Hz with a ~2 min receptive field.

Subcommands
  prepare  BVH + InHARD.csv -> data/tas_cache/<rec>.npz (all 59 joints, 30 Hz, gt).
           Protected-final (P02/P05/P06/P07) recordings are never reconstructed or
           scored (the shared annotation CSV and window archive are loaded whole and
           filtered). Selection (P15/P16) recordings are reconstructed only with
           --open-selection, into data/tas_cache_selection with a hash manifest.
  audit    Step 0 data checks on the cache (finger-joint motion, heading spread).
  cv       Subject-grouped cross-validation over the 10 dev subjects; fold "calib"
           (train on fit subjects, test on P13/P14) is the like-for-like comparison
           with the true-S3 calibration reference. Fold "selection" (P15/P16) is the
           one-shot confirmation of a frozen recipe: it needs --open-selection, must match
           docs/tas_results/selection_freeze.json (args, code and data hashes), writes to
           outputs/tas/selection_s<seed>, and leaves a write-once claim and receipt per seed
           in outputs/tas/selection_claims.

Run with PYTHONPATH=src.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from har.protocol import CALIBRATION_SUBJECTS, FINAL_SUBJECTS, FIT_SUBJECTS, SELECTION_SUBJECTS
from har.prepare_data import BODY_JOINTS, OUT_FPS, S_TRAIN, S_VAL

ROOT = Path(__file__).resolve().parents[1]
CLASSES_JSON = ROOT / "docs/model_recovery/true_s3/source_artifacts/prepared/source_data/classes.json"
NUM_CLASSES = 13
BG = NUM_CLASSES  # background index inside the model
TARGET_CLASS_IDS = (2, 3, 8, 9)
DEV_SUBJECTS = sorted(FIT_SUBJECTS | CALIBRATION_SUBJECTS)
# Two held-out subjects per fold; the last fold is the true-S3 calibration split.
FOLDS = {
    "f1": ("P01", "P03"),
    "f2": ("P04", "P08"),
    "f3": ("P09", "P10"),
    "f4": ("P11", "P12"),
    "calib": ("P13", "P14"),
}
# The 14 recordings true-S3 trained on (its other 8 fit recordings selected checkpoints).
TRUE_S3_TRAIN = [
    "P01_R01", "P01_R02", "P03_R01", "P03_R03", "P04_R01", "P08_R01", "P08_R02",
    "P08_R03", "P09_R01", "P09_R02", "P10_R01", "P10_R02", "P11_R01", "P12_R01",
]
# One-shot selection evaluation: fixed locations so a seed cannot be re-run elsewhere unnoticed.
SELECTION_FREEZE = ROOT / "docs/tas_results/selection_freeze.json"
SELECTION_CACHE = ROOT / "data/tas_cache_selection"
SELECTION_CLAIMS = ROOT / "outputs/tas/selection_claims"
WINDOW_FILES = ("train.npz", "train_meta.json", "t1_config.json", "parents.json")
# One-shot final evaluation (protected subjects P02/P05/P06/P07), same write-once pattern.
FINAL_FREEZE = ROOT / "docs/tas_results/final_freeze.json"
FINAL_CACHE = ROOT / "data/tas_cache_final"
FINAL_CLAIMS = ROOT / "outputs/tas/final_claims"
FINAL_WINDOW_FILES = ("val.npz", "val_meta.json", "t1_config.json", "parents.json")
# fit8: the 22 fit recordings (the recipe compared with B40); all12: + P13/P14 + spent P15/P16.
FINAL_VARIANTS = ("fit8", "all12")
FINAL_CODE = ("scripts/tas_causal.py", "scripts/tas_decode.py", "scripts/tas_final.py", "src/har/online_decoding.py",
              "src/har/stream_eval.py", "src/har/protocol.py", "src/har/prepare_data.py")
FINAL_CV_KEYS = ("cache", "extra_cache", "train_set", "fingers", "holdout_calib", "drop_subjects", "pretrain_epochs",
                 "open_selection", "open_final", "decim", "hidden", "stages", "layers", "dropout", "epochs",
                 "steps_per_epoch", "batch", "crop", "lr", "weight_decay", "smooth", "boundary_weight",
                 "boundary_radius", "class_weight_power", "yaw_aug", "abs_root", "jitter", "folds")
FINAL_MAX_TAIL = 29  # 30 Hz frames: window-rebuilt streams end at most one 1 s window early
FINAL_FREEZE_KEYS = ("cv_args", "variants", "seeds", "training_recordings", "evaluation_recordings",
                     "windows_sha256", "label_sources_sha256", "dev_cache_sha256", "selection_cache_sha256",
                     "gt_streams", "decoder", "secondary_decoder", "reproduction_check", "code_sha256")
FINGER_HINTS = ("Thumb", "Index", "Middle", "Ring", "Pinky", "InHand")


def dev_recordings():
    recs = sorted(set(S_TRAIN + S_VAL))
    return [r for r in recs if r[:3] in DEV_SUBJECTS]


def selection_out(seed):
    return ROOT / f"outputs/tas/selection_s{seed}"


def selection_recordings():
    return sorted(r for r in set(S_TRAIN + S_VAL) if r[:3] in SELECTION_SUBJECTS)


def final_out(variant, seed):
    return ROOT / f"outputs/tas/final_{variant}_s{seed}"


def final_recordings():
    return sorted(r for r in set(S_TRAIN + S_VAL) if r[:3] in FINAL_SUBJECTS)


def load_final_freeze(expected_sha256):
    """The final freeze, checked against the digest of the pushed freeze, its required structure and
    the current code. Returns (freeze, its sha256).

    Read once per process; claims, receipts and the manifest carry this digest, so a freeze edited
    mid-run cannot be picked up silently."""
    raw = FINAL_FREEZE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise SystemExit(f"{FINAL_FREEZE.relative_to(ROOT)} has sha256 {digest}, not the pushed freeze "
                         f"{expected_sha256}; nothing was opened")
    freeze = json.loads(raw)
    problems = []
    if missing := [k for k in FINAL_FREEZE_KEYS if k not in freeze]:
        problems.append(f"missing {missing}")
    else:
        recs = final_recordings()
        expect = {
            "code files": (sorted(freeze["code_sha256"]), sorted(FINAL_CODE)),
            "variants": (freeze["variants"], list(FINAL_VARIANTS)),
            "seeds": (freeze["seeds"], [0, 1, 2]),
            "cv_args keys": (sorted(freeze["cv_args"]), sorted(FINAL_CV_KEYS)),
            "folds/open_final": ((freeze["cv_args"].get("folds"), freeze["cv_args"].get("open_final")), ("final", True)),
            "evaluation recordings": (freeze["evaluation_recordings"], recs),
            "ground-truth streams": (sorted(freeze["gt_streams"].get("sha256", {})), recs),
            "dev cache": (sorted(freeze["dev_cache_sha256"]), dev_recordings()),
            "selection cache": (sorted(freeze["selection_cache_sha256"]), selection_recordings()),
            "training lists": (sorted(freeze["training_recordings"]), sorted(FINAL_VARIANTS)),
            "window files": (sorted(freeze["windows_sha256"]), sorted(FINAL_WINDOW_FILES)),
            "label sources": (sorted(freeze["label_sources_sha256"]), ["InHARD.csv", "classes.json"]),
            "reproduction seeds": (sorted(freeze["reproduction_check"]), ["0", "1", "2"]),
        }
        problems += [name for name, (got, want) in expect.items() if got != want]
        if not {"method", "params"} <= set(freeze["decoder"]) or not {"method", "params"} <= set(freeze["secondary_decoder"]):
            problems.append("decoders")
    if problems:
        raise SystemExit(f"final freeze is malformed ({problems}); nothing was opened")
    for rel, digest_ in freeze["code_sha256"].items():
        if sha256_file(ROOT / rel) != digest_:
            raise SystemExit(f"{rel} changed since the final freeze")
    return freeze, digest


def label_sources(data_root):
    return {"InHARD.csv": next(Path(data_root).glob("**/InHARD.csv")), "classes.json": CLASSES_JSON}


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def reconstruct_from_windows(clips, ends, window, stride):
    """Invert the phase-15 T1 window contract back into one continuous stream.

    Each clip is pos[end-window+1 : end+1] minus the root of its first frame (head
    windows are front-padded with frame 0). Consecutive clips overlap, so the
    per-clip offsets chain exactly. Returns (T, V, 3) positions relative to the
    recording's first-frame root, T = ends[-1] + 1.
    """
    x = clips.transpose(0, 2, 3, 1)  # (n, window, V, 3)
    order = np.argsort(ends)
    x, ends = x[order], ends[order]
    if not np.array_equal(ends, stride * np.arange(1, len(ends) + 1)):
        raise ValueError("window ends are not a contiguous stride grid")
    offsets = np.zeros((len(ends), 3), dtype=np.float64)
    overlap = window - stride
    for k in range(1, len(ends)):
        # frames end_{k-1}-overlap+1 .. end_{k-1} appear in both clips
        prev = x[k - 1, window - overlap :]
        cur = x[k, :overlap]
        offsets[k] = offsets[k - 1] + (prev - cur).reshape(-1, 3).mean(0)
    T = int(ends[-1]) + 1
    pos = np.zeros((T, x.shape[2], 3), dtype=np.float64)
    for k, end in enumerate(ends):
        lo = max(0, end - window + 1)
        pos[lo : end + 1] = x[k, window - (end + 1 - lo) :] + offsets[k]
    return pos.astype(np.float32)


DT_LONG_GAP_S = 3.0  # InHARD-DT gaps longer than this are unlabeled, not background


def prepare_dt(args, class_map):
    """InHARD-DT 'gradient' recordings -> same cache format (21 body joints, 30 Hz).

    Only the registration's gradient role is read; checkpoint/held stay untouched.
    Labels: annotated spans -> class, gaps <= 3 s -> background (-1), longer
    gaps -> -2 (ignored by the loss).
    """
    import pandas as pd

    from har import bvh

    src = Path(args.dt_dir)
    reg = json.loads((src / "registration.json").read_text())["records"]
    label_id = {c["label"]: c["id"] for c in json.loads(CLASSES_JSON.read_text()) if c["meta_num"] >= 0}
    out = Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    for rec, info in sorted(reg.items()):
        if info["role"] != "gradient":
            continue
        dst = out / f"{rec}.npz"
        if dst.exists() and not args.force:
            print(f"{rec}: cached")
            continue
        mocap = bvh.load(str(src / "skeletons" / f"{rec}.bvh"))
        step = max(1, round((1.0 / mocap.frame_time) / OUT_FPS))
        names = mocap.joint_names
        keep = [names.index(n) for n in BODY_JOINTS]
        pos = mocap.world_positions()[::step][:, keep].astype(np.float32)
        pos = pos - pos[0:1, 0:1]  # same convention as the window-reconstructed cache
        fps = 1.0 / (mocap.frame_time * step)
        ann = pd.read_csv(src / "annotations" / f"{rec}.csv").sort_values("Action_start")
        gt = np.full(len(pos), -2, dtype=np.int64)
        # Frame t (time t/fps) is inside [start, end) -> half-open frame range [ceil(start*fps), ceil(end*fps)).
        starts = np.ceil(ann["Action_start"].to_numpy() * fps).astype(int)
        ends = np.ceil(ann["Action_end"].to_numpy() * fps).astype(int)
        for a, b in zip(ends[:-1], starts[1:]):  # short gaps between actions are background
            if 0 < b - a <= DT_LONG_GAP_S * fps:
                gt[a:b] = -1
        conflict = np.zeros(len(gt), dtype=bool)
        for lab, a, b in zip(ann["Action"], starts, ends):
            span = slice(max(a, 0), min(b, len(gt)))
            prev = gt[span]
            conflict[span] |= (prev >= 0) & (prev != label_id[lab])
            gt[span] = label_id[lab]
        gt[conflict] = -2  # overlapping annotations with different labels: unknown
        np.savez_compressed(dst, pos=pos, gt=gt, names=np.array(BODY_JOINTS),
                            parents=np.array([0] * len(BODY_JOINTS)), step=np.int64(step),
                            frame_time=np.float64(mocap.frame_time))
        print(f"{rec}: T={len(pos)} fps={fps:.2f} labeled={np.mean(gt >= 0):.2f} bg={np.mean(gt == -1):.2f} "
              f"ignored={np.mean(gt == -2):.2f}", flush=True)


def cmd_prepare(args):
    import pandas as pd

    from har import bvh
    from har.stream_eval import inhard_timeline

    if args.open_selection and (args.source != "windows" or Path(args.cache).resolve() != SELECTION_CACHE):
        raise SystemExit(f"--open-selection needs --source windows and --cache {SELECTION_CACHE.relative_to(ROOT)}")
    if args.open_selection:
        frozen = json.loads(SELECTION_FREEZE.read_text())["windows_sha256"]
        actual = {n: sha256_file(Path(args.windows) / n) for n in WINDOW_FILES}
        if actual != frozen:
            raise SystemExit("window archive differs from the freeze; selection cache not built")
        args.force = True  # never reuse earlier selection files
    if args.open_final and (args.open_selection or args.source != "windows" or Path(args.cache).resolve() != FINAL_CACHE):
        raise SystemExit(f"--open-final needs --source windows and --cache {FINAL_CACHE.relative_to(ROOT)}")
    if args.open_final:
        freeze, freeze_sha = load_final_freeze(args.freeze_sha256)
        labels = {n: sha256_file(path) for n, path in label_sources(args.data_root).items()}
        if labels != freeze["label_sources_sha256"]:
            raise SystemExit("label sources differ from the final freeze; final cache not built")
        actual = {n: sha256_file(Path(args.windows) / n) for n in FINAL_WINDOW_FILES}
        if actual != freeze["windows_sha256"]:
            raise SystemExit("window archive differs from the final freeze; final cache not built")
        gt_paths = {r: ROOT / freeze["gt_streams"]["dir"] / f"{r}.npz" for r in final_recordings()}
        if any(sha256_file(p) != freeze["gt_streams"]["sha256"][r] for r, p in gt_paths.items()):
            raise SystemExit("ground-truth streams differ from the final freeze; final cache not built")
        try:  # exclusive reservation: an interrupted or concurrent preparation never opens the archive twice
            FINAL_CACHE.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit(f"{FINAL_CACHE} already exists: the final cache is prepared exactly once")
        label_check = {}
        args.force = True
    if args.source == "dt":
        classes = json.loads(CLASSES_JSON.read_text())
        return prepare_dt(args, {c["meta_num"]: c["id"] for c in classes})

    classes = json.loads(CLASSES_JSON.read_text())
    class_map = {c["meta_num"]: c["id"] for c in classes if c["meta_num"] >= 0}
    root = Path(args.data_root)
    df = pd.read_csv(next(root.glob("**/InHARD.csv")))
    out = Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "windows":
        src = Path(args.windows)
        meta = json.loads((src / ("val_meta.json" if args.open_final else "train_meta.json")).read_text())
        cfg = json.loads((src / "t1_config.json").read_text())
        hier = json.loads((src / "parents.json").read_text())
        clips = np.load(src / ("val.npz" if args.open_final else "train.npz"))["X"]
    recs = selection_recordings() if args.open_selection else final_recordings() if args.open_final else dev_recordings()
    for rec in recs:
        assert args.open_final == (rec[:3] in FINAL_SUBJECTS)
        assert args.open_selection == (rec[:3] in SELECTION_SUBJECTS)
        dst = out / f"{rec}.npz"
        if dst.exists() and not args.force:
            print(f"{rec}: cached")
            continue
        if args.source == "windows":
            idx = [i for i, m in enumerate(meta) if m["file"] == rec]
            ends = np.array([meta[i]["end_frame"] for i in idx])
            pos = reconstruct_from_windows(clips[idx], ends, cfg["window"], cfg["stride"])
            names, parents, step, frame_time = hier["names"], hier["parents"], 4, 1 / 120
        else:
            path = next(root.glob(f"**/Skeleton/{rec}.bvh"), None)
            if path is None:
                if args.skip_missing:
                    print(f"{rec}: no BVH, skipped")
                    continue
                raise FileNotFoundError(f"missing BVH for {rec}")
            mocap = bvh.load(str(path))
            step = max(1, round((1.0 / mocap.frame_time) / OUT_FPS))
            pos = mocap.world_positions()[::step].astype(np.float32)  # (T, 59, 3) at 30 Hz
            names, parents, frame_time = mocap.joint_names, mocap.parents, mocap.frame_time
        gt, _ = inhard_timeline(df[df["File"] == rec], len(pos), step, class_map)
        if args.open_final:
            # Final labels are the verified full-length scoring stream's prefix, so the scorer's prefix
            # check holds by construction; the tail bound is enforced before any run is claimed.
            full = np.load(gt_paths[rec])["gt"]
            tail = len(full) - len(pos)
            if not 0 <= tail <= FINAL_MAX_TAIL:
                raise SystemExit(f"{rec}: rebuilt stream is {tail} frames shorter than the scoring stream; no manifest written")
            label_check[rec] = {"tail": tail, "timeline_vs_stream_mismatch": int((gt != full[: len(pos)]).sum())}
            gt = full[: len(pos)]
        np.savez_compressed(
            dst, pos=pos, gt=gt, names=np.array(names), parents=np.array(parents),
            step=np.int64(step), frame_time=np.float64(frame_time),
        )
        print(f"{rec}: T={len(pos)} joints={pos.shape[1]} step={step}", flush=True)
    if args.open_selection:
        manifest = {"windows_sha256": actual,
                    "recordings_sha256": {r: sha256_file(out / f"{r}.npz") for r in recs}}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.open_final:
        manifest = {"freeze_sha256": freeze_sha, "windows_sha256": actual, "label_sources_sha256": labels,
                    "label_check": label_check,
                    "recordings_sha256": {r: sha256_file(out / f"{r}.npz") for r in recs}}
        with open(out / "manifest.json", "x") as handle:
            json.dump(manifest, handle, indent=2)


def cmd_verify(args):
    """Check window-reconstructed streams against raw BVH where both exist."""
    if FINAL_CACHE in (Path(args.cache).resolve(), Path(args.bvh_cache).resolve()):
        raise SystemExit("final-subject data is only read by a claimed final run")
    rows = {}
    for path in sorted(Path(args.bvh_cache).glob("*.npz")):
        a, b = np.load(path), np.load(Path(args.cache) / path.name)
        names = list(a["names"])
        keep = [names.index(n) for n in BODY_JOINTS]
        raw = a["pos"][:, keep]
        raw = raw - raw[0:1, 0:1]
        T = len(b["pos"])
        err = np.abs(raw[:T] - b["pos"]).max()
        rows[path.stem] = {"max_abs_err": float(err), "frames": T, "raw_frames": len(raw),
                           "gt_equal": bool(np.array_equal(a["gt"][:T], b["gt"]))}
        print(path.stem, rows[path.stem])
    Path(args.out).write_text(json.dumps(rows, indent=2))


def load_cache(cache, recs, allow_final=False):
    if not allow_final and (Path(cache).resolve() == FINAL_CACHE or any(r[:3] in FINAL_SUBJECTS for r in recs)):
        raise SystemExit("final-subject data is only read by a claimed final run")
    data = {}
    for rec in recs:
        if not (Path(cache) / f"{rec}.npz").exists():
            continue
        z = np.load(Path(cache) / f"{rec}.npz")
        data[rec] = {k: z[k] for k in ("pos", "gt", "names", "parents")}
    return data


# ---------------------------------------------------------------------------
# audit (Step 0)
# ---------------------------------------------------------------------------

def cmd_audit(args):
    data = load_cache(args.cache, dev_recordings())
    names = list(next(iter(data.values()))["names"])
    parents = list(next(iter(data.values()))["parents"])
    hips = names.index("Hips")
    report = {"joints": names, "up_axis_guess": None, "fingers": {}, "heading": {}}
    # Up axis: the coordinate along which head is consistently above hips.
    d = np.concatenate([v["pos"][:, names.index("Head")] - v["pos"][:, hips] for v in data.values()])
    up = int(np.argmax(np.abs(d.mean(0))))
    report["up_axis_guess"] = "xyz"[up]
    # Finger motion relative to the parent hand, in cm-ish BVH units.
    for side in ("Right", "Left"):
        hand = names.index(f"{side}Hand")
        fingers = [i for i, n in enumerate(names) if n.startswith(side) and any(h in n for h in FINGER_HINTS)]
        local_std = []
        for v in data.values():
            rel = v["pos"][:, fingers] - v["pos"][:, hand : hand + 1]
            local_std.append(rel.std(0).mean(-1))  # per-finger-joint motion around the hand
        local_std = np.mean(local_std, 0)
        report["fingers"][side] = {
            "count": len(fingers),
            "mean_local_std": float(local_std.mean()),
            "max_local_std": float(local_std.max()),
            "per_joint": {names[i]: float(s) for i, s in zip(fingers, local_std)},
        }
    # Per-recording heading/position of the hips: does the world frame stay fixed per rig?
    horiz = [a for a in range(3) if a != up]
    for rec, v in data.items():
        p = v["pos"]
        sh = p[:, names.index("RightShoulder")] - p[:, names.index("LeftShoulder")]
        ang = np.degrees(np.arctan2(sh[:, horiz[1]], sh[:, horiz[0]]))
        report["heading"][rec] = {
            "hips_mean": p[:, hips].mean(0).round(1).tolist(),
            "hips_std": p[:, hips].std(0).round(1).tolist(),
            "shoulder_heading_median_deg": float(np.median(ang)),
            "shoulder_heading_iqr_deg": float(np.subtract(*np.percentile(ang, [75, 25]))),
        }
    # Label stats on the 30 Hz timeline.
    report["parents_ok"] = len(parents) == len(names)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("up_axis_guess", "fingers")}, indent=1)[:3000])
    for rec, h in report["heading"].items():
        print(rec, h)


# ---------------------------------------------------------------------------
# features + model
# ---------------------------------------------------------------------------

def joint_indices(names, use_fingers):
    names = list(names)
    keep = [names.index(n) for n in BODY_JOINTS]
    if use_fingers:
        keep += [i for i, n in enumerate(names) if any(h in n for h in FINGER_HINTS)]
    return keep


def rotation_about(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    a, b = [i for i in range(3) if i != axis]
    m = np.eye(3, dtype=np.float32)
    m[a, a], m[a, b], m[b, a], m[b, b] = c, -s, s, c
    return m


def frame_features(pos, up, hips_idx, bone_parents, decim, abs_root=False):
    """pos (T30, V, 3) world -> (T15, F) causal per-frame features.

    Uses only frame t and t-1, so it is valid in a live stream.
    """
    p = pos[::decim]
    hips = p[:, hips_idx : hips_idx + 1]
    rel = p - hips  # body-relative joints
    bones = p - p[:, bone_parents]
    vel = np.diff(rel, axis=0, prepend=rel[:1])
    root_vel = np.diff(hips[:, 0], axis=0, prepend=hips[:1, 0])
    height = hips[:, 0, up : up + 1]
    T = len(p)
    parts = [rel.reshape(T, -1), bones.reshape(T, -1), vel.reshape(T, -1), root_vel, height]
    if abs_root:  # Step 0: the mocap world frame is not anchored to the workstation
        parts.append(hips[:, 0])
    return np.concatenate(parts, axis=1).astype(np.float32)


def scale_bones(pos, parents, scale):
    """Rebuild joint positions with every bone vector scaled (a parent precedes its children)."""
    out = pos.copy()
    for j, p in enumerate(parents):
        if p != j:
            out[:, j] = out[:, p] + scale[j] * (pos[:, j] - pos[:, p])
    return out


def anchor_features(p, up, hips_idx, hand_idx, shoulder_idx):
    """Oracle workstation anchor (Round 5 screen): hips and wrists relative to the recording's median
    standing point, rotated into its mean shoulder heading, plus heading relative to it.

    Uses the whole recording, so it is NOT causal: an upper bound for a running estimate."""
    h = [i for i in range(3) if i != up]
    hips = p[:, hips_idx]
    sh = p[:, shoulder_idx[1]] - p[:, shoulder_idx[0]]
    yaw = np.arctan2(sh[:, h[1]], sh[:, h[0]])
    ref = np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())
    local = np.concatenate([hips[:, None], p[:, hand_idx]], 1) @ rotation_about(up, -math.degrees(ref)).T
    local = local - np.median(local[:, 0], 0)  # median in the heading frame, so yaw-equivariant
    rel = yaw - ref
    return np.concatenate([local.reshape(len(p), -1), np.sin(rel)[:, None], np.cos(rel)[:, None]], 1).astype(np.float32)


def palm_frames(pos, names):
    """(T, V, 3) positions with hand joints -> (T, 2, 3, 3) right/left palm frames in world axes.

    InHARD's finger joints are rigid in the hand frame (Round 5), so Hand, InHandIndex and InHandPinky
    give the hand rotation the suit measures; columns are the palm axes."""
    names = [str(n) for n in names]
    out = []
    for side in ("Right", "Left"):
        h = pos[:, names.index(f"{side}Hand")]
        u = pos[:, names.index(f"{side}InHandIndex")] - h
        u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
        n = np.cross(u, pos[:, names.index(f"{side}InHandPinky")] - h)
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        out.append(np.stack([u, np.cross(n, u), n], 2))
    return np.stack(out, 1).astype(np.float32)


HAND_DIM = 19  # --hand-orient appends 18 palm-axis values + an availability flag
ALIGN_TOL_CM = 1.0  # dev: window cache == BVH + one translation to < 0.01 cm; a 1-frame shift gives >= 15 cm


def aligned_prefix(pos, names, raw, raw_names):
    """Max residual (cm) between `pos` and the first len(pos) frames of `raw` (same joints by name) after
    removing one constant translation; inf when the streams cannot correspond."""
    names, raw_names = [str(n) for n in names], [str(n) for n in raw_names]
    if len(raw) < len(pos):
        return float("inf")
    off = pos - raw[: len(pos)][:, [raw_names.index(n) for n in names]]
    worst = float(np.linalg.norm(off - np.median(off.reshape(-1, 3), 0), axis=2).max())
    return worst if np.isfinite(worst) else float("inf")


def causal_standardise(x, mu0, sd0, prior=450, cap=2700):
    """Per-recording running standardisation, causal: mean/variance are a recursive average whose weight
    1/min(prior + t, cap) starts from the training statistics (worth `prior` frames) and settles into an
    exponential window of ~`cap` frames. Computed in closed form (weights do not depend on the data)."""
    T = len(x)
    w = 1.0 / np.minimum(prior + np.arange(1, T + 1), cap)
    keep = np.cumprod(1 - w)  # product of (1 - w_s) for s <= t
    def run(v, init):
        return keep[:, None] * (init + np.cumsum(w[:, None] * v / keep[:, None], 0))
    m = run(x, mu0)
    var = run((x - m) ** 2, sd0**2)
    return ((x - m) / np.sqrt(var + 1e-6)).astype(np.float32)


def transcript_align(prob, actions, prior_power=0.0):
    """Viterbi alignment of frame posteriors (T, C) to an ordered action list (no times).

    Background is optional before, between and after actions (as the blank in CTC), and two equal consecutive
    actions must be separated by background. Returns per-frame labels (BG for background).
    """
    logp = np.log(np.maximum(prob, 1e-9))
    if prior_power:
        logp = logp - prior_power * np.log(np.maximum(prob.mean(0), 1e-9))
    states = np.full(2 * len(actions) + 1, BG)
    states[1::2] = actions
    S, T = len(states), len(logp)
    skip = np.zeros(S, bool)  # entering an action directly from the previous action (no background between)
    skip[3::2] = states[3::2] != states[1:-2:2]
    score = np.full(S, -np.inf)
    score[:2] = logp[0, states[:2]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        cand = np.stack([score, np.r_[-np.inf, score[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t, states]
    s = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return states[path]


def build_model(in_dim, hidden, stages, layers, dropout, boundary_head=False, heads=(NUM_CLASSES + 1,), tally=False):
    """`heads`: sizes of the label sets predicted side by side (one softmax each); outputs are concatenated.
    `tally`: refinement stages also see how much of each class the previous stage has predicted since the
    start of the stream (log seconds at 15 Hz), a causal summary of progress with unbounded memory."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n_out = sum(heads)

    class CausalResidual(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.pad = 2 * dilation
            self.conv = nn.Conv1d(hidden, hidden, 3, dilation=dilation)
            self.out = nn.Conv1d(hidden, hidden, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            h = F.relu(self.conv(F.pad(x, (self.pad, 0))))
            return x + self.drop(self.out(h))

    class Stage(nn.Module):
        def __init__(self, dim_in, dim_out=n_out):
            super().__init__()
            self.inp = nn.Conv1d(dim_in, hidden, 1)
            self.layers = nn.ModuleList(CausalResidual(2**i) for i in range(layers))
            self.cls = nn.Conv1d(hidden, dim_out, 1)

        def forward(self, x):
            h = self.inp(x)
            for layer in self.layers:
                h = layer(h)
            return self.cls(h)

    class CausalMSTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(  # per-frame pose encoder (no temporal mixing)
                nn.Conv1d(in_dim, hidden, 1), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(hidden, hidden, 1), nn.GELU(),
            )
            self.stages = nn.ModuleList([Stage(hidden)] + [Stage(n_out * (2 if tally else 1)) for _ in range(stages - 1)])
            # Action-start head: "a label change happened within the last few frames" (causal).
            self.boundary = Stage(hidden, 1) if boundary_head else None

        def forward(self, x):  # x (B, F, T) -> (list of (B, C, T), (B, T) boundary logits or None)
            h = self.encoder(x)
            outs = [self.stages[0](h)]
            for stage in self.stages[1:]:
                prob = torch.cat([F.softmax(o, dim=1) for o in torch.split(outs[-1], heads, dim=1)], 1)
                if tally:
                    prob = torch.cat([prob, torch.log1p(torch.cumsum(prob, dim=2) / 15.0)], 1)
                outs.append(stage(prob))
            return outs, (self.boundary(h)[:, 0] if self.boundary is not None else None)

    return CausalMSTCN()


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def stream_metrics(gts, preds):
    """gts/preds: dict rec -> 30 Hz arrays with background = -1."""
    from sklearn.metrics import f1_score

    from har.stream_eval import edit_score, f1_overlap_counts, timeline_to_segments

    g = np.concatenate(list(gts.values()))
    p = np.concatenate(list(preds.values()))
    yt, yp = np.where(g < 0, BG, g), np.where(p < 0, BG, p)
    out = {
        "frame_accuracy": float((yt == yp).mean()),
        "frame_macro_f1": float(f1_score(yt, yp, labels=np.arange(NUM_CLASSES + 1), average="macro", zero_division=0)),
        "background_false_positive_rate": float((p[g < 0] >= 0).mean()) if (g < 0).any() else 0.0,
    }
    per_class = f1_score(yt, yp, labels=np.arange(NUM_CLASSES + 1), average=None, zero_division=0)
    out["per_class_f1"] = {str(c): float(per_class[c]) for c in range(NUM_CLASSES)}
    out["target_macro_f1"] = float(np.mean([per_class[c] for c in TARGET_CLASS_IDS]))
    counts = {k: [0, 0, 0] for k in (10, 25, 50)}
    edits, short_hit, short_n = [], 0, 0
    for rec in gts:
        gs, ps = timeline_to_segments(gts[rec]), timeline_to_segments(preds[rec])
        edits.append(edit_score(gs, ps))
        for k in counts:
            tp, fp, fn = f1_overlap_counts(gs, ps, k / 100)
            counts[k][0] += tp; counts[k][1] += fp; counts[k][2] += fn
        for label, s, e in gs:  # <1 s action detected = majority of its frames correct
            if e - s + 1 < 30:
                short_n += 1
                short_hit += int((preds[rec][s : e + 1] == label).mean() >= 0.5)
    for k, (tp, fp, fn) in counts.items():
        prec, rec_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"f1_{k}"] = 2 * prec * rec_ / max(prec + rec_, 1e-12)
    out["edit_score"] = float(np.mean(edits))
    out["short_action_recall_majority"] = short_hit / max(short_n, 1)
    out["short_actions"] = short_n
    # Onset latency: time from a GT action's start to the first frame predicted with its label.
    lat, n_seg = [], 0
    for rec in gts:
        for label, s, e in timeline_to_segments(gts[rec]):
            n_seg += 1
            hit = np.nonzero(preds[rec][s : e + 1] == label)[0]
            if len(hit):
                lat.append(hit[0] / 30.0)
    out["segment_detection_rate"] = len(lat) / max(n_seg, 1)
    out["onset_latency_median_s"] = float(np.median(lat)) if lat else None
    return out


# ---------------------------------------------------------------------------
# cv
# ---------------------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_selection(args, dev_data):
    """Deliberate one-time access to the selection subjects for the frozen recipe."""
    if not args.open_selection:
        raise SystemExit("fold 'selection' needs --open-selection")
    freeze = json.loads(SELECTION_FREEZE.read_text())
    drift = {k: (getattr(args, k), v) for k, v in freeze["cv_args"].items() if getattr(args, k) != v}
    if drift or args.seed not in freeze["seeds"]:
        raise SystemExit(f"run does not match the freeze: {drift or {'seed': args.seed}}")
    if Path(args.out).resolve() != selection_out(args.seed):
        raise SystemExit(f"--out must be {selection_out(args.seed).relative_to(ROOT)}")
    if any(selection_out(args.seed).glob("*")):
        raise SystemExit(f"{selection_out(args.seed)} is not empty; a selection run never overwrites")
    for rel, digest in freeze["code_sha256"].items():
        if sha256_file(ROOT / rel) != digest:
            raise SystemExit(f"{rel} changed since the freeze")
    # Validate every input before the claim, so a missing or changed file cannot burn a seed.
    if Path(args.cache).resolve() != (ROOT / freeze["cv_args"]["cache"]).resolve():
        raise SystemExit(f"--cache must resolve to {ROOT / freeze['cv_args']['cache']}")
    needed = [r for r in dev_recordings() if r[:3] in FIT_SUBJECTS | CALIBRATION_SUBJECTS]
    if sorted(r for r in dev_data if r in needed) != sorted(needed) or sorted(freeze["dev_cache_sha256"]) != sorted(needed):
        raise SystemExit("development cache incomplete")
    for rec in needed:
        if sha256_file(ROOT / freeze["cv_args"]["cache"] / f"{rec}.npz") != freeze["dev_cache_sha256"][rec]:
            raise SystemExit(f"development recording {rec} differs from the cache the control runs used")
    manifest = json.loads((SELECTION_CACHE / "manifest.json").read_text())
    if manifest["windows_sha256"] != freeze["windows_sha256"]:
        raise SystemExit("selection cache was not built from the frozen window archive")
    recs = selection_recordings()
    if recs != freeze["evaluation_recordings"] or sorted(manifest["recordings_sha256"]) != recs:
        raise SystemExit("selection recordings differ from the freeze")
    for rec in recs:
        if sha256_file(SELECTION_CACHE / f"{rec}.npz") != manifest["recordings_sha256"][rec]:
            raise SystemExit(f"{rec} does not match the selection cache manifest")
    return load_cache(SELECTION_CACHE, recs)


def spent_selection():
    """P15/P16 after their one-shot evaluation (spent): training data, checked against the cache manifest."""
    manifest = json.loads((SELECTION_CACHE / "manifest.json").read_text())
    recs = selection_recordings()
    if sorted(manifest["recordings_sha256"]) != recs or any(
            sha256_file(SELECTION_CACHE / f"{r}.npz") != manifest["recordings_sha256"][r] for r in recs):
        raise SystemExit("selection cache differs from its manifest")
    return load_cache(SELECTION_CACHE, recs)


def claim_selection(args):
    """Write-once claim, taken only after every input and the device have been validated."""
    claim = SELECTION_CLAIMS / f"seed{args.seed}.json"
    claim.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(claim, "x") as handle:  # a second opening for this seed fails here
            json.dump({"seed": args.seed, "freeze_sha256": sha256_file(SELECTION_FREEZE),
                       "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, handle, indent=2)
    except FileExistsError:
        raise SystemExit(f"{claim} exists: selection already opened for seed {args.seed}; do not rerun")


def write_selection_receipt(args, device):
    out = selection_out(args.seed)
    receipt = {"seed": args.seed, "freeze_sha256": sha256_file(SELECTION_FREEZE), "device": str(device),
               "artifacts_sha256": {n: sha256_file(out / n) for n in ("pred_selection.npz", "results.json")},
               "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(SELECTION_CLAIMS / f"seed{args.seed}.receipt.json", "x") as handle:
        json.dump(receipt, handle, indent=2)


def open_final(args, dev_data):
    """Validate everything a final run needs, without reading any final-subject array.

    Returns the run context (freeze and manifest digests) and the spent P15/P16 recordings that all12
    trains on. The claim is taken afterwards, and only then are the final arrays loaded
    (`load_final_arrays`), so a refused or failing launch never reads them.
    """
    if not args.open_final:
        raise SystemExit("fold 'final' needs --open-final")
    freeze, freeze_sha = load_final_freeze(args.freeze_sha256)
    drift = {k: (getattr(args, k), v) for k, v in freeze["cv_args"].items() if getattr(args, k) != v}
    if drift or args.seed not in freeze["seeds"] or args.variant not in freeze["variants"]:
        raise SystemExit(f"run does not match the final freeze: {drift or {'seed': args.seed, 'variant': args.variant}}")
    out = final_out(args.variant, args.seed)
    if Path(args.out).resolve() != out:
        raise SystemExit(f"--out must be {out.relative_to(ROOT)}")
    claim = FINAL_CLAIMS / f"{args.variant}_seed{args.seed}.json"
    for path in (claim, claim.with_suffix(".receipt.json")):
        if path.exists():
            raise SystemExit(f"{path} exists: final already opened for {args.variant} seed {args.seed}; do not rerun")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; a final run never overwrites")
    if Path(args.cache).resolve() != (ROOT / freeze["cv_args"]["cache"]).resolve():
        raise SystemExit(f"--cache must resolve to {ROOT / freeze['cv_args']['cache']}")
    needed = dev_recordings()
    if sorted(r for r in dev_data if r in needed) != sorted(needed) or sorted(freeze["dev_cache_sha256"]) != sorted(needed):
        raise SystemExit("development cache incomplete")
    for rec in needed:
        if sha256_file(ROOT / freeze["cv_args"]["cache"] / f"{rec}.npz") != freeze["dev_cache_sha256"][rec]:
            raise SystemExit(f"development recording {rec} differs from the frozen cache")
    selection = {}
    if args.variant == "all12":
        sel = selection_recordings()
        if sorted(freeze["selection_cache_sha256"]) != sel:
            raise SystemExit("selection recordings differ from the final freeze")
        for rec in sel:
            if sha256_file(SELECTION_CACHE / f"{rec}.npz") != freeze["selection_cache_sha256"][rec]:
                raise SystemExit(f"{rec} differs from the frozen selection cache")
        selection = load_cache(SELECTION_CACHE, sel)
    expected_train = (sorted(r for r in needed if r[:3] in FIT_SUBJECTS) if args.variant == "fit8"
                      else sorted(needed + selection_recordings()))
    if sorted(freeze["training_recordings"][args.variant]) != expected_train:
        raise SystemExit(f"{args.variant} training recordings differ from the final freeze")
    manifest_path = FINAL_CACHE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["freeze_sha256"] != freeze_sha or manifest["windows_sha256"] != freeze["windows_sha256"]:
        raise SystemExit("final cache was not prepared under this freeze")
    recs = final_recordings()
    if recs != freeze["evaluation_recordings"] or sorted(manifest["recordings_sha256"]) != recs:
        raise SystemExit("final recordings differ from the freeze")
    for rec in recs:
        if sha256_file(FINAL_CACHE / f"{rec}.npz") != manifest["recordings_sha256"][rec]:
            raise SystemExit(f"{rec} does not match the final cache manifest")
        gt_path = ROOT / freeze["gt_streams"]["dir"] / f"{rec}.npz"
        if sha256_file(gt_path) != freeze["gt_streams"]["sha256"][rec]:
            raise SystemExit(f"scoring stream {gt_path} differs from the freeze")
    # Everything that could fail after the claim is exercised now: output dir, metric imports.
    out.mkdir(parents=True, exist_ok=True)
    probe = out / ".write_probe"
    probe.write_text("ok")
    probe.unlink()
    import sklearn.metrics  # noqa: F401
    import har.stream_eval  # noqa: F401
    ctx = {"freeze_sha256": freeze_sha, "manifest_sha256": sha256_file(manifest_path)}
    return ctx, selection


def load_final_arrays(ctx):
    if sha256_file(FINAL_CACHE / "manifest.json") != ctx["manifest_sha256"]:
        raise SystemExit("final cache manifest changed after validation")
    return load_cache(FINAL_CACHE, final_recordings(), allow_final=True)


def claim_final(args, ctx):
    """Write-once claim per (variant, seed), taken after validation and before any final array is read."""
    claim = FINAL_CLAIMS / f"{args.variant}_seed{args.seed}.json"
    claim.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(claim, "x") as handle:
            json.dump({"variant": args.variant, "seed": args.seed, **ctx,
                       "opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, handle, indent=2)
    except FileExistsError:
        raise SystemExit(f"{claim} exists: final already opened for {args.variant} seed {args.seed}; do not rerun")


def write_final_receipt(args, device, ctx):
    out = final_out(args.variant, args.seed)
    receipt = {"variant": args.variant, "seed": args.seed, **ctx, "device": str(device),
               "artifacts_sha256": {n: sha256_file(out / n) for n in ("pred_final.npz", "results.json")},
               "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(FINAL_CLAIMS / f"{args.variant}_seed{args.seed}.receipt.json", "x") as handle:
        json.dump(receipt, handle, indent=2)


def cmd_cv(args):
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
    recs = dev_recordings()
    data = load_cache(args.cache, recs)
    if missing := [r for r in recs if r not in data]:  # e.g. the 15-recording raw-BVH cache
        print(f"cache {args.cache} lacks {len(missing)} recordings; CV runs on the rest: {missing}", flush=True)
        recs = [r for r in recs if r in data]
    extra = sorted(p.stem for p in Path(args.extra_cache).glob("*.npz")) if args.extra_cache else []
    # External data must never shadow or add InHARD recordings (any subject role).
    bad = [r for r in extra if r[:1] == "P" or r in data]
    if bad:
        raise SystemExit(f"--extra-cache contains InHARD-named or colliding recordings: {bad}")
    if args.pretrain_epochs and not extra:
        raise SystemExit("--pretrain-epochs needs a non-empty --extra-cache")
    data.update(load_cache(args.extra_cache, extra) if extra else {})
    folds = [f for f in args.folds.split(",")]
    if (args.enrol or args.pseudo or "within" in folds) and set(folds) & {"selection", "final", "all12"}:
        raise SystemExit("--enrol, --pseudo and fold 'within' are development-fold screens only")
    if "selection" in folds:
        if folds != ["selection"]:
            raise SystemExit("fold 'selection' must run alone (never pooled with development folds)")
        data.update(open_selection(args, data))
    if "all12" in folds:  # train-only: dev + spent P15/P16, model saved for a later frozen evaluation
        if folds != ["all12"] or not args.save_model:
            raise SystemExit("fold 'all12' runs alone and needs --save-model (it has no test recordings)")
        if recs != dev_recordings():
            raise SystemExit("fold 'all12' needs every development recording in --cache")
        data.update(spent_selection())
    if (args.open_final or args.variant) and folds != ["final"]:
        raise SystemExit("--open-final and --variant are only valid with --folds final")
    if "final" in folds:
        if folds != ["final"] or args.open_selection:
            raise SystemExit("fold 'final' must run alone (never pooled with other folds)")
        final_ctx, selection = open_final(args, data)
        data.update(selection)
        torch.zeros(8, device=device).sum().item()  # fail on a bad device before the claim
        claim_final(args, final_ctx)
        data.update(load_final_arrays(final_ctx))
    names = list(next(iter(data.values()))["names"])
    parents = list(next(iter(data.values()))["parents"])
    keep = joint_indices(names, args.fingers)
    kept_parent = []
    for j in keep:
        p = parents[j]
        while p >= 0 and p not in keep:
            p = parents[p]
        kept_parent.append(keep.index(p) if p >= 0 else keep.index(j))
    up = 1  # BVH is y-up (Step 0 audit); fixed so no evaluation recording influences preprocessing
    # Select joints by name per recording so caches with different joint layouts can be mixed.
    kept_names = [names[j] for j in keep]
    keep_of = {rec: [list(v["names"]).index(n) for n in kept_names] for rec, v in data.items()}
    hips_k = keep.index(names.index("Hips"))
    hands_k = [kept_names.index(n) for n in ("RightHand", "LeftHand")]
    hand_recs = []
    if args.hand_orient:  # palm rotation where a finger-joint cache has the recording (frame-aligned prefix)
        hand_src = load_cache(args.hand_orient, list(data))
        for rec, v in hand_src.items():
            T = len(data[rec]["gt"])
            if not np.array_equal(v["gt"][:T], data[rec]["gt"]):
                raise SystemExit(f"--hand-orient cache labels are not a prefix of {rec}")
            if aligned_prefix(data[rec]["pos"], data[rec]["names"], v["pos"], v["names"]) > ALIGN_TOL_CM:
                raise SystemExit(f"--hand-orient cache positions are not frame-aligned with {rec}")
            data[rec]["hand"] = palm_frames(v["pos"][:T], v["names"])
            if not np.isfinite(data[rec]["hand"]).all():
                raise SystemExit(f"non-finite palm frames for {rec}")
        hand_recs = sorted(hand_src)
        print(f"hand orientation for {len(hand_src)} of {len(data)} recordings", flush=True)
    shoulders_k = [kept_names.index(n) for n in ("RightArm", "LeftArm")]
    bone_key_of = [n.removeprefix("Left").removeprefix("Right") for n in kept_names]
    bone_keys = sorted(set(bone_key_of))
    if any(p > j for j, p in enumerate(kept_parent)):
        raise SystemExit("joint order: a parent must precede its children")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if folds == ["selection"]:
        torch.zeros(8, device=device).sum().item()  # fail on a bad device before the claim
        claim_selection(args)
    results = {"args": vars(args), "device": str(device), "up_axis": "xyz"[up], "folds": {}}
    all_gt, all_pred = {}, {}

    for fold in folds:
        test_subj = (tuple(sorted(SELECTION_SUBJECTS)) if fold == "selection"
                     else tuple(sorted(FINAL_SUBJECTS)) if fold == "final"
                     else () if fold in ("all12", "within") else FOLDS[fold])
        # Diagnostic fold "within": hold out the first recording of every subject that has several, so each
        # test subject is seen in training through their other recordings (seen-worker upper bound).
        within = [v[0] for s in sorted({r[:3] for r in recs}) if len(v := [r for r in recs if r[:3] == s]) > 1]
        within = within if fold == "within" else []
        train_recs = [r for r in recs if r[:3] not in test_subj and r not in within]
        if fold == "selection":
            # Same 22 fit recordings as the calib fold; P13/P14 are re-scored as a reproduction check.
            train_recs = [r for r in recs if r[:3] in FIT_SUBJECTS]
        if fold == "final":
            # fit8 trains exactly like the calib fold (so P13/P14 re-scoring reproduces the controls);
            # all12 adds P13/P14 and the spent P15/P16.
            train_recs = ([r for r in recs if r[:3] in FIT_SUBJECTS] if args.variant == "fit8"
                          else recs + selection_recordings())
        if fold == "all12":
            train_recs = recs + selection_recordings()
        if args.train_set == "true_s3" and fold == "calib":
            train_recs = list(TRUE_S3_TRAIN)
        if args.holdout_calib and fold != "calib":
            # Selection folds never see P13/P14, so settings chosen on f1-f4 stay independent of calib.
            train_recs = [r for r in train_recs if r[:3] not in CALIBRATION_SUBJECTS]
        if args.drop_subjects:  # learning-curve runs: train on fewer subjects
            train_recs = [r for r in train_recs if r[:3] not in args.drop_subjects.split(",")]
        # External recordings are only ever trained on: mixed in (co-training) or, with
        # --pretrain-epochs, used alone first and then dropped for InHARD fine-tuning.
        pretrain_recs = extra if args.pretrain_epochs else []
        train_recs = train_recs if args.pretrain_epochs else train_recs + extra
        test_recs = [r for r in recs if r[:3] in test_subj] + within
        if fold == "selection":
            test_recs = [r for r in recs if r[:3] in CALIBRATION_SUBJECTS] + selection_recordings()
        if fold == "final":
            check = [r for r in recs if r[:3] in CALIBRATION_SUBJECTS] if args.variant == "fit8" else []
            test_recs = check + final_recordings()
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        # Screens on the gap to a seen worker. Statistics and class weights use the labelled training
        # recordings only; pseudo-labels come from the mean of earlier out-of-fold probabilities (runs that
        # never trained on these subjects), with frames below --pseudo-conf ignored.
        def pseudo_labels(rec, transcript=False):
            runs = args.pseudo.split("+")
            ps = [z[f"prob15_{rec}"].astype(np.float32) for run in runs
                  for path in sorted(Path(run).glob("pred_*.npz")) + sorted(Path(run).glob("enrol_*.npz"))
                  if f"prob15_{rec}" in (z := np.load(path)).files]
            if len(ps) != len(runs):
                raise SystemExit(f"--pseudo: need exactly one saved probability stream per run for {rec}")
            pm = np.mean(ps, 0)
            T = len(data[rec]["gt"])
            if transcript:  # only the order of the recording's actions is taken from its labels, no times
                g = data[rec]["gt"][:: args.decim]
                order = [int(c) for i, c in enumerate(g) if c >= 0 and (i == 0 or g[i - 1] != c)]
                lab = transcript_align(pm.astype(np.float64), order)
                lab = np.where(lab == BG, -1, lab)
            else:
                lab = np.where(pm.argmax(1) == BG, -1, pm.argmax(1))
                lab[pm.max(1) < args.pseudo_conf] = -2
            lab30 = np.repeat(lab, args.decim)[:T]
            return np.r_[lab30, np.full(T - len(lab30), -2)]

        pseudo_recs = []
        if args.enrol:
            # Worker enrolment: the last recording of every test subject that has several becomes an
            # enrolment session (its first K minutes, with true labels "gt", pseudo-labels "pl", or "tr":
            # pseudo-labels aligned to the session's action order; or "shot:K": the whole session with true
            # labels for K segments per action) that joins training; the subject is scored on their other
            # recordings only.
            mode, minutes = args.enrol.split(":")
            for subj in sorted({r[:3] for r in test_recs}):
                own = [r for r in test_recs if r[:3] == subj]
                if len(own) < 2:
                    continue
                rec = own[-1]
                test_recs.remove(rec)
                if args.enrol_subjects and subj not in args.enrol_subjects.split(","):
                    continue  # control: same scored recordings, but this subject's session is not used
                n = len(data[rec]["gt"]) if minutes == "all" or "shot" in mode else int(float(minutes) * 60 * 30)
                gt = data[rec]["gt"] if mode in ("gt", "shot", "trshot") else pseudo_labels(rec, transcript=mode == "tr")
                if "shot" in mode:
                    # Demonstration budget: true labels only for the first K segments of each action, with
                    # 1 s of the surrounding labels; the rest of the session is unlabelled input.
                    cut = np.flatnonzero(np.diff(gt)) + 1
                    seen, keep_lab = {}, np.zeros(len(gt), bool)
                    for a, b in zip(np.r_[0, cut], np.r_[cut, len(gt)]):
                        c = int(gt[a])
                        if c >= 0 and seen.get(c, 0) < int(minutes):
                            seen[c] = seen.get(c, 0) + 1
                            keep_lab[max(a - 30, 0) : b + 30] = True
                    # trshot: the unlabelled rest follows the session's action order, aligned with the
                    # posteriors of models that were enrolled with the demonstrations (--pseudo).
                    gt = np.where(keep_lab, gt, pseudo_labels(rec, transcript=True) if mode == "trshot" else -2)
                    print(f"[{fold}] {rec}: {keep_lab.sum() / 30:.0f} s labelled, {sum(seen.values())} segments "
                          f"of {len(seen)} classes", flush=True)
                clip = {**data[rec], "pos": data[rec]["pos"][:n], "gt": gt[:n]}
                if "hand" in clip:
                    clip["hand"] = clip["hand"][:n]
                data["en:" + rec] = clip
                keep_of["en:" + rec] = keep_of[rec]
                pseudo_recs += ["en:" + rec] * args.enrol_rep
            print(f"[{fold}] enrolment {args.enrol}: {sorted(set(pseudo_recs))}; scored on {test_recs}", flush=True)
        elif args.pseudo:  # transductive self-training: the test recordings themselves, pseudo-labelled
            for rec in test_recs:
                data["pl:" + rec] = {**data[rec], "gt": pseudo_labels(rec)}
                keep_of["pl:" + rec] = keep_of[rec]
                pseudo_recs.append("pl:" + rec)
            kept = np.mean([np.mean(data[r]["gt"] != -2) for r in pseudo_recs])
            print(f"[{fold}] {len(pseudo_recs)} pseudo-labelled recordings, {kept:.2f} of frames kept", flush=True)

        rn_prior = {}

        def feats(rec, aug):
            pos = data[rec]["pos"][:, keep_of[rec]]
            gt = data[rec]["gt"]
            hand = data[rec].get("hand")
            if hand is not None and aug and rng.random() < args.hand_drop:
                hand = None  # modality dropout: the model must also work without hand rotation
            if aug:
                center = pos[:, hips_k].mean(0, keepdims=True)[:, None]
                rot = rotation_about(up, rng.uniform(-args.yaw_aug, args.yaw_aug))
                pos = (pos - center) @ rot.T * rng.uniform(0.9, 1.1) + center
                if hand is not None:
                    hand = np.einsum("ij,tsjk->tsik", rot, hand)
                if args.bone_aug:  # synthetic body proportions: one factor per bone, shared left/right
                    f = {n: float(np.exp(rng.normal(0, args.bone_aug))) for n in bone_keys}
                    pos = scale_bones(pos, kept_parent, [f[n] for n in bone_key_of])
                pos = pos + rng.normal(0, args.jitter, size=(1, 1, 3)).astype(np.float32)  # rig offset
                pos = pos + rng.normal(0, args.jitter * 0.1, size=pos.shape).astype(np.float32)
                speed = rng.uniform(0.85, 1.15)
                idx = np.clip(np.round(np.arange(0, len(pos) - 1, speed)).astype(int), 0, len(pos) - 1)
                pos, gt = pos[idx], gt[idx]
                if hand is not None:
                    hand = hand[idx]
            x = frame_features(pos.astype(np.float32), up, hips_k, kept_parent, args.decim, args.abs_root)
            if args.anchor == "oracle":
                x = np.concatenate([x, anchor_features(pos[:: args.decim], up, hips_k, hands_k, shoulders_k)], 1)
            if args.rec_norm == "oracle":  # whole-recording standardisation (not causal; Round 5 screen)
                x = (x - x.mean(0)) / (x.std(0) + 1e-3)
            if args.rec_norm == "causal" and rn_prior:
                x = causal_standardise(x, rn_prior["mu"], rn_prior["sd"])
            if args.hand_orient:  # 18 palm-axis values + availability flag; zeros when absent
                h = hand[:: args.decim].reshape(len(x), HAND_DIM - 1) if hand is not None else np.zeros((len(x), HAND_DIM - 1), np.float32)
                x = np.concatenate([x, h, np.full((len(x), 1), float(hand is not None), np.float32)], 1)
            y = gt[:: args.decim]
            if aug and args.label_lead:  # anticipatory targets: train on the label `label_lead` frames ahead
                y = np.r_[y[args.label_lead:], np.full(args.label_lead, -2)]
            return x, np.where(y == -2, -100, np.where(y < 0, BG, y))  # -2: unlabeled (ignored)

        if args.rec_norm == "causal":  # running-standardisation start values from training recordings
            raw = np.concatenate([feats(r, False)[0] for r in train_recs])
            if args.hand_orient:  # only the body block is standardised; the 19 hand values are appended after
                raw = raw[:, :-HAND_DIM]
            rn_prior.update(mu=raw.mean(0), sd=raw.std(0) + 1e-4)
        # Normalisation from (InHARD, when pretraining) training recordings only.
        stack = np.concatenate([feats(r, False)[0] for r in train_recs])
        mu, sd = stack.mean(0), stack.std(0) + 1e-4

        def class_weights(recs_):
            labels = np.concatenate([feats(r, False)[1] for r in recs_])
            counts = np.bincount(labels[labels >= 0], minlength=NUM_CLASSES + 1)
            w = (counts.sum() / np.maximum(counts, 1)) ** args.class_weight_power
            return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

        # The exact input files of every training recording (hashed before training), so a frozen check
        # can verify the recipe of a saved model.
        inputs = {} if not args.save_model else {
            "body": {r: sha256_file((SELECTION_CACHE if r[:3] in SELECTION_SUBJECTS else Path(args.cache)) / f"{r}.npz")
                     for r in train_recs if r[:1] == "P"},
            "hand": {r: sha256_file(Path(args.hand_orient) / f"{r}.npz") for r in hand_recs if r in train_recs}}
        model = build_model(stack.shape[1], args.hidden, args.stages, args.layers, args.dropout,
                            boundary_head=args.boundary_weight > 0).to(device)
        t0 = time.time()

        def train_phase(phase, phase_recs, epochs, weights):
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            total_steps = epochs * args.steps_per_epoch
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
            for epoch in range(epochs):
                model.train()
                losses = []
                for _ in range(args.steps_per_epoch):
                    xs, ys = [], []
                    for _ in range(args.batch):
                        rec = phase_recs[rng.integers(len(phase_recs))]
                        x, y = feats(rec, True)
                        L = min(args.crop, len(x))
                        s = rng.integers(0, len(x) - L + 1)
                        xs.append(np.pad((x[s : s + L] - mu) / sd, ((0, args.crop - L), (0, 0))))
                        ys.append(np.pad(y[s : s + L], (0, args.crop - L), constant_values=-100))
                    xb = torch.tensor(np.stack(xs), device=device).transpose(1, 2)
                    yb = torch.tensor(np.stack(ys), device=device, dtype=torch.long)
                    outs, bnd = model(xb)
                    mask = (yb != -100).float()
                    if mask[:, 1:].sum() == 0:  # every crop landed in unlabeled external spans
                        continue
                    loss = 0.0
                    for o in outs:
                        loss = loss + F.cross_entropy(o, yb, weight=weights, ignore_index=-100)
                        lp = F.log_softmax(o, dim=1)
                        tmse = torch.clamp((lp[:, :, 1:] - lp.detach()[:, :, :-1]) ** 2, max=16).mean(1)
                        pair = mask[:, 1:] * mask[:, :-1]
                        loss = loss + args.smooth * (tmse * pair).sum() / pair.sum().clamp(min=1)
                    if bnd is not None:
                        # Target 1 on the change frame and the next `boundary_radius` frames: a causal
                        # detector can only confirm a start after it begins.
                        change = torch.zeros_like(mask)
                        change[:, 1:] = (yb[:, 1:] != yb[:, :-1]).float() * mask[:, 1:] * mask[:, :-1]
                        r = args.boundary_radius
                        target = F.max_pool1d(F.pad(change[:, None], (r, 0)), r + 1, stride=1)[:, 0]
                        valid = mask.clone()
                        valid[:, 1:] *= mask[:, :-1]
                        pos = (target * valid).sum().clamp(min=1)
                        pw = ((valid.sum() - pos) / pos).clamp(min=1, max=50)
                        bce = F.binary_cross_entropy_with_logits(bnd, target, pos_weight=pw, reduction="none")
                        loss = loss + args.boundary_weight * (bce * valid).sum() / valid.sum().clamp(min=1)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    losses.append(loss.item())
                if (epoch + 1) % max(1, epochs // 10) == 0:
                    print(f"[{fold}{'/' + phase if phase != 'train' else ''}] epoch {epoch + 1}/{epochs} loss {np.mean(losses):.4f} ({time.time() - t0:.0f}s)", flush=True)

        phases = [("pretrain", pretrain_recs, args.pretrain_epochs)] if pretrain_recs else []
        for phase, phase_recs, epochs in phases + [("train", train_recs, args.epochs)]:
            weights = class_weights(phase_recs)
            train_phase(phase, phase_recs + (pseudo_recs if phase == "train" else []), epochs, weights)

        if args.save_model:
            torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "rn_prior": dict(rn_prior),
                        "in_dim": int(stack.shape[1]), "kept_names": kept_names, "kept_parent": kept_parent,
                        "args": vars(args), "train_recordings": train_recs, "input_sha256": inputs},
                       out_dir / f"model_{fold}.pt")
        if fold == "all12":
            results["folds"][fold] = {"train_recordings": train_recs, "input_sha256": inputs,
                                      "train_seconds": time.time() - t0}
            (out_dir / "results.json").write_text(json.dumps(results, indent=2))
            continue
        # Causal evaluation: whole recording through the causal model == streaming.
        model.eval()
        gts, preds, probs, bnds = {}, {}, {}, {}
        with torch.no_grad():
            for rec in test_recs:
                x, _ = feats(rec, False)
                xb = torch.tensor((x - mu) / sd, device=device).T[None]
                outs, bnd = model(xb)
                prob15 = torch.softmax(outs[-1][0], 0).T.cpu().numpy()
                if bnd is not None:
                    bnds[rec] = torch.sigmoid(bnd[0]).cpu().numpy().astype(np.float16)
                probs[rec] = prob15.astype(np.float16)  # kept for post-hoc causal decoders (Step 2)
                p15 = prob15.argmax(1)
                gt30 = data[rec]["gt"]
                p30 = p15[np.minimum(np.arange(len(gt30)) // args.decim, len(p15) - 1)]  # hold latest
                gts[rec], preds[rec] = gt30, np.where(p30 == BG, -1, p30)
        if enrolled := sorted({r[3:] for r in pseudo_recs if r.startswith("en:")}):
            # Posteriors on the enrolment sessions, for a second labelling pass (trshot).
            with torch.no_grad():
                ep = {f"prob15_{r}": torch.softmax(model(torch.tensor((feats(r, False)[0] - mu) / sd, device=device).T[None])[0][-1][0], 0)
                      .T.cpu().numpy().astype(np.float16) for r in enrolled}
            np.savez_compressed(out_dir / f"enrol_{fold}.npz", **ep)
        scored = [r for r in gts if r[:3] in test_subj or r in within]
        # Final-subject metrics are computed only by scripts/tas_final.py, after all six runs exist.
        m = {} if fold == "final" else stream_metrics({r: gts[r] for r in scored}, {r: preds[r] for r in scored})
        if fold in ("selection", "final") and any(r[:3] in CALIBRATION_SUBJECTS for r in gts):
            check = [r for r in gts if r[:3] in CALIBRATION_SUBJECTS]
            m["calib_check"] = stream_metrics({r: gts[r] for r in check}, {r: preds[r] for r in check})
        m["by_subject"] = {} if fold == "final" else {
            s: stream_metrics({r: gts[r] for r in gts if r[:3] == s}, {r: preds[r] for r in gts if r[:3] == s})["target_macro_f1"]
            for s in test_subj if any(r[:3] == s for r in gts)
        }
        m["train_recordings"], m["test_recordings"] = train_recs, test_recs
        m["train_seconds"] = time.time() - t0
        results["folds"][fold] = m
        all_gt.update(gts); all_pred.update(preds)
        np.savez_compressed(out_dir / f"pred_{fold}.npz", **{f"gt_{r}": gts[r] for r in gts}, **{f"pred_{r}": preds[r] for r in preds},
                            **{f"prob15_{r}": probs[r] for r in probs}, **{f"bnd15_{r}": bnds[r] for r in bnds})
        if fold == "final":
            print(f"[final] saved predictions for {len(scored)} recordings; metrics come only from tas_final.py", flush=True)
        else:
            print(f"[{fold}] acc {m['frame_accuracy']:.4f} mF1 {m['frame_macro_f1']:.4f} F1@50 {m['f1_50']:.4f} "
                  f"edit {m['edit_score']:.1f} target {m['target_macro_f1']:.4f} "
                  f"bgFP {m['background_false_positive_rate']:.3f} short {m['short_action_recall_majority']:.3f}", flush=True)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        if fold == "selection":
            write_selection_receipt(args, device)
        if fold == "final":
            write_final_receipt(args, device, final_ctx)
    if len(folds) > 1:
        results["pooled"] = stream_metrics(all_gt, all_pred)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        print("POOLED", {k: round(v, 4) for k, v in results["pooled"].items() if isinstance(v, float)})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-root", default="data/InHARD")
    p.add_argument("--cache", default="data/tas_cache")
    p.add_argument("--force", action="store_true")
    p.add_argument("--source", choices=["bvh", "windows", "dt"], default="bvh")
    p.add_argument("--dt-dir", default="data/inhard_dt_20261201")
    p.add_argument("--windows", default="data/processed_xsubject_t1")
    p.add_argument("--skip-missing", action="store_true")
    p.add_argument("--open-selection", action="store_true", help="read P15/P16 (selection) into a separate cache")
    p.add_argument("--open-final", action="store_true", help="read P02/P05/P06/P07 (final) into a separate cache")
    p.add_argument("--freeze-sha256", default=None, help="sha256 of the pushed final freeze (required with --open-final)")
    v = sub.add_parser("verify")
    v.add_argument("--cache", default="data/tas_cache")
    v.add_argument("--bvh-cache", default="data/tas_cache_bvh")
    v.add_argument("--out", default="outputs/tas/window_reconstruction_check.json")
    a = sub.add_parser("audit")
    a.add_argument("--cache", default="data/tas_cache_bvh")
    a.add_argument("--out", default="outputs/tas/step0_audit.json")
    c = sub.add_parser("cv")
    c.add_argument("--cache", default="data/tas_cache")
    c.add_argument("--extra-cache", default=None, help="external training-only recordings (e.g. InHARD-DT)")
    c.add_argument("--pretrain-epochs", type=int, default=0,
                   help=">0: train on --extra-cache alone first, then fine-tune on InHARD only (no co-training)")
    c.add_argument("--holdout-calib", action="store_true", help="exclude P13/P14 from training in folds f1-f4")
    c.add_argument("--out", required=True)
    c.add_argument("--open-selection", action="store_true", help="allow fold 'selection' (P15/P16, one shot)")
    c.add_argument("--open-final", action="store_true", help="allow fold 'final' (P02/P05/P06/P07, one shot)")
    c.add_argument("--variant", choices=FINAL_VARIANTS, default=None, help="training set for fold 'final'")
    c.add_argument("--freeze-sha256", default=None, help="sha256 of the pushed final freeze (required with --open-final)")
    c.add_argument("--folds", default="calib")
    c.add_argument("--train-set", choices=["all_fit", "true_s3"], default="all_fit")
    c.add_argument("--drop-subjects", default=None, help="comma-separated subjects removed from training")
    c.add_argument("--bone-aug", type=float, default=0.0, help="log-std of random bone-length factors (training)")
    c.add_argument("--label-lead", type=int, default=0, help="train on the label this many model frames ahead")
    c.add_argument("--pseudo", default=None, help="runs joined by + whose out-of-fold probabilities pseudo-label "
                   "the test recordings for self-training (transductive screen)")
    c.add_argument("--pseudo-conf", type=float, default=0.5, help="ignore pseudo-labels below this probability")
    c.add_argument("--enrol", default=None, help="MODE:MINUTES, MODE gt|pl|tr (pl and tr need --pseudo), MINUTES a number "
                   "or 'all'; shot:K (K labelled segments per action); trshot:K (shot:K plus the rest aligned to the "
                   "action order, needs --pseudo from shot:K runs): worker-enrolment screen")
    c.add_argument("--enrol-subjects", default=None, help="comma-separated subjects whose session is enrolled "
                   "(default: every test subject with several recordings); the scored recordings do not change")
    c.add_argument("--enrol-rep", type=int, default=1, help="times each enrolment clip enters the sampling list")
    c.add_argument("--fingers", action="store_true")
    c.add_argument("--decim", type=int, default=2)  # 30 Hz -> 15 Hz
    c.add_argument("--hidden", type=int, default=96)
    c.add_argument("--stages", type=int, default=3)
    c.add_argument("--layers", type=int, default=11)  # dilations 1..1024 -> ~273 s receptive field
    c.add_argument("--dropout", type=float, default=0.3)
    c.add_argument("--epochs", type=int, default=40)
    c.add_argument("--steps-per-epoch", type=int, default=25)
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--crop", type=int, default=1800)  # 2 min at 15 Hz
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--weight-decay", type=float, default=1e-2)
    c.add_argument("--smooth", type=float, default=0.15)
    c.add_argument("--boundary-weight", type=float, default=0.0, help=">0 adds the action-start head")
    c.add_argument("--boundary-radius", type=int, default=2, help="15 Hz frames after a change labelled positive")
    c.add_argument("--class-weight-power", type=float, default=0.5)
    c.add_argument("--yaw-aug", type=float, default=25.0)
    c.add_argument("--abs-root", action="store_true")
    c.add_argument("--jitter", type=float, default=2.0)
    c.add_argument("--anchor", choices=["none", "oracle"], default="none",
                   help="oracle: append whole-recording workstation-anchor features (upper-bound screen)")
    c.add_argument("--rec-norm", choices=["none", "oracle", "causal"], default="none",
                   help="oracle: standardise per whole recording (upper-bound screen); causal: running statistics")
    c.add_argument("--hand-orient", default=None,
                   help="finger-joint cache (e.g. data/tas_cache_bvh): add palm rotation where available")
    c.add_argument("--hand-drop", type=float, default=0.25, help="training probability of hiding hand rotation")
    c.add_argument("--save-model", action="store_true", help="save weights and normalisation per fold")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="auto")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "verify": cmd_verify, "audit": cmd_audit, "cv": cmd_cv}[args.cmd](args)


if __name__ == "__main__":
    main()
