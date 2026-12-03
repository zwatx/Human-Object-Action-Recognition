"""Continuous-stream evaluation for InHARD recordings and IKEA ASM scans.

Phase 15 harness (docs/phase15_execution_plan.md). Sliding windows over full
recordings, background = frames with no action annotation (plus IKEA NA/other
segments). Metrics per confidence threshold tau: frame accuracy/macro-F1
(background included), segmental edit score and F1@{10,25,50} (background
excluded), background false-positive rate, detection rate + onset latency,
and an error decomposition (bg FP / missed / boundary smear / interior
same-family vs cross-family).

Usage:
  python -m har.stream_eval --run outputs/phase0/xsubject_s0
  python -m har.stream_eval --dataset ikea --data data/ikea_asm/processed \
      --run outputs/phase15/ikea_skel_s3_s0
  python -m har.stream_eval --dataset ikea --data data/ikea_asm/processed \
      --run outputs/phase9/ikea_dinov3_s3_s0 --rgb-oracle
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from . import bvh
from .evaluate import load_model
from .ikea_prepare import normalize_clip, sample_clip
from .prepare_data import OUT_FPS, S_TRAIN, S_VAL, T_OUT, XSUBJECT_VAL, segment_to_tensor
from .train import get_device

IKEA_FPS = 24.0
IKEA_FRAMES = 64  # trimmed contract: whole segment resampled to 64 samples
F1_OVERLAPS = (0.10, 0.25, 0.50)
TRAIN_SUBSET_INHARD = 4
TRAIN_SUBSET_IKEA = 16
LIVE_ARTIFACT_VERSION = 3
LIVE_SOURCE_KIND = "live"
LIVE_ALIGNMENT_KIND = "bvh_frame_time_v1"
LIVE_SAMPLING_KIND = "ffmpeg_fps6_prior_slot_v1"
LIVE_MODEL = "dinov2"


# ---------------------------------------------------------------------------
# InHARD dataset
# ---------------------------------------------------------------------------

def inhard_recording_list(split):
    if split == "official":
        return list(S_VAL)
    if split == "train_subset":
        return [f for f in S_TRAIN if f[:3] not in XSUBJECT_VAL][:TRAIN_SUBSET_INHARD]
    return [f for f in S_TRAIN + S_VAL if f[:3] in XSUBJECT_VAL]


def live_feature_path(stream_dir, recording):
    return Path(stream_dir) / f"{recording.replace('/', '__')}.npz"


def load_live_features(stream_dir, recording, expected_ends, expected_dim=None,
                       expected_stride=None, expected_frame_time=None,
                       expected_decimation_step=None):
    """Load one recording's versioned, clock-aligned live RGB features."""
    path = live_feature_path(stream_dir, recording)
    if not path.exists():
        raise FileNotFoundError(f"{recording}: live feature file not found: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = {
            "artifact_version",
            "source_kind",
            "alignment_kind",
            "sampling_kind",
            "model",
            "recording",
            "stride",
            "ends",
            "rgb_times",
            "bvh_frame_time_seconds",
            "bvh_decimation_step",
            "feats",
        }
        missing = required - set(z.files)
        if missing:
            raise ValueError(
                f"{recording}: {path} is missing required arrays: {sorted(missing)}"
            )
        artifact_version = int(np.asarray(z["artifact_version"]).item())
        source_kind = str(np.asarray(z["source_kind"]).item())
        alignment_kind = str(np.asarray(z["alignment_kind"]).item())
        sampling_kind = str(np.asarray(z["sampling_kind"]).item())
        model = str(np.asarray(z["model"]).item())
        stored_recording = str(np.asarray(z["recording"]).item())
        stored_stride = int(np.asarray(z["stride"]).item())
        frame_time = float(np.asarray(z["bvh_frame_time_seconds"]).item())
        decimation_step = int(np.asarray(z["bvh_decimation_step"]).item())
        ends = np.asarray(z["ends"])
        rgb_times = np.asarray(z["rgb_times"], dtype=np.float64)
        feats = np.asarray(z["feats"])

    contract = {
        "artifact_version": (artifact_version, LIVE_ARTIFACT_VERSION),
        "source_kind": (source_kind, LIVE_SOURCE_KIND),
        "alignment_kind": (alignment_kind, LIVE_ALIGNMENT_KIND),
        "sampling_kind": (sampling_kind, LIVE_SAMPLING_KIND),
        "model": (model, LIVE_MODEL),
        "recording": (stored_recording, recording),
    }
    mismatched = {key: values for key, values in contract.items()
                  if values[0] != values[1]}
    if mismatched:
        raise ValueError(f"{recording}: incompatible live feature contract: {mismatched}")
    if stored_stride <= 0:
        raise ValueError(f"{recording}: live feature stride must be positive")
    if expected_stride is not None and stored_stride != expected_stride:
        raise ValueError(
            f"{recording}: live feature stride {stored_stride} != {expected_stride}"
        )
    if not np.isfinite(frame_time) or frame_time <= 0:
        raise ValueError(f"{recording}: invalid BVH frame time {frame_time}")
    if decimation_step <= 0:
        raise ValueError(f"{recording}: BVH decimation step must be positive")
    if expected_frame_time is not None and not np.isclose(
        frame_time, expected_frame_time, rtol=0.0, atol=1e-12
    ):
        raise ValueError(
            f"{recording}: stored BVH frame time {frame_time} != {expected_frame_time}"
        )
    if (expected_decimation_step is not None
            and decimation_step != expected_decimation_step):
        raise ValueError(
            f"{recording}: stored BVH decimation step {decimation_step} "
            f"!= {expected_decimation_step}"
        )

    expected_ends = np.asarray(expected_ends)
    if ends.ndim != 1 or not np.array_equal(ends, expected_ends):
        raise ValueError(
            f"{recording}: live feature update grid does not exactly match "
            f"the {len(expected_ends)} expected window ends"
        )
    if feats.ndim != 2 or len(feats) != len(expected_ends):
        raise ValueError(
            f"{recording}: live features must have shape "
            f"({len(expected_ends)}, D), got {feats.shape}"
        )
    expected_rgb_times = ends.astype(np.float64) * decimation_step * frame_time
    if (rgb_times.shape != ends.shape
            or not np.isfinite(rgb_times).all()
            or not np.allclose(rgb_times, expected_rgb_times, rtol=0.0, atol=1e-9)):
        raise ValueError(
            f"{recording}: RGB timestamps do not match "
            "ends * bvh_decimation_step * bvh_frame_time_seconds"
        )
    if len(rgb_times) > 1 and not np.all(np.diff(rgb_times) > 0):
        raise ValueError(f"{recording}: RGB timestamps must be strictly increasing")
    if expected_dim is not None and feats.shape[1] != expected_dim:
        raise ValueError(
            f"{recording}: live feature dimension {feats.shape[1]} != {expected_dim}"
        )
    if not np.isfinite(feats).all():
        raise ValueError(f"{recording}: live features contain NaN or infinity")
    return feats.astype(np.float32, copy=False)


def load_recording_positions(path, keep_indices):
    """Returns (pos30, pos_raw, step, frame_time): globally decimated ~30 Hz positions for
    the streaming timeline, plus raw 120 Hz positions so segment-aligned mode
    can reproduce the exact per-segment sampling phase training used
    (pos_all[s:e:step]); global decimation phase-shifts most segments by up to
    step-1 raw frames (~25 ms)."""
    mocap = bvh.load(str(path))
    step = max(1, round((1.0 / mocap.frame_time) / OUT_FPS))
    pos_raw = mocap.world_positions()[:, keep_indices, :].astype(np.float32)
    return pos_raw[::step], pos_raw, step, float(mocap.frame_time)


def inhard_timeline(rows, length, step, class_map):
    gt = np.full(length, -1, dtype=np.int64)
    segments = []
    unmapped = 0
    for csv_row, row in rows.iterrows():
        cls = class_map.get(int(row["Meta_action_class_number"]))
        if cls is None:
            unmapped += 1
            continue
        start = int(np.floor(int(row["Action_start_bvh_frame"]) / step))
        end = int(np.ceil(int(row["Action_end_bvh_frame"]) / step)) - 1
        start = min(max(start, 0), length - 1)
        end = min(max(end, start), length - 1)
        gt[start : end + 1] = cls
        segments.append(
            {
                "class_id": cls,
                "start": start,
                "end": end,
                "duration_frames": end - start + 1,
                "label": row["Meta_action_label"],
                "csv_row": int(csv_row),
                "bvh_start": int(row["Action_start_bvh_frame"]),
                "bvh_end": int(row["Action_end_bvh_frame"]),
            }
        )
    if unmapped:
        raise SystemExit(
            f"{unmapped} annotation rows have Meta_action_class_number absent from "
            "classes.json — classes drifted from the CSV; refusing to silently drop them"
        )
    return gt, segments


def inhard_windows(pos, window, stride):
    T = len(pos)
    ends = np.arange(stride, T, stride, dtype=int)
    windows = []
    for end in ends:
        start = end - window + 1
        if start >= 0:
            clip = pos[start : end + 1].copy()
        else:
            pad = np.repeat(pos[:1], -start, axis=0)
            clip = np.concatenate([pad, pos[: end + 1]], axis=0)
        clip -= clip[0:1, 0:1, :]
        windows.append(clip.transpose(2, 0, 1))
    if not windows:
        shape = (0, pos.shape[2], window, pos.shape[1])
        return np.empty(shape, dtype=np.float32), ends
    return np.stack(windows).astype(np.float32), ends


def inhard_segment_clip(pos_raw, seg, step):
    """Exact training contract: per-segment raw slice pos_all[s:e:step]
    (prepare_data), then segment_to_tensor. Returns None for segments
    training itself skipped (<4 samples)."""
    s, e = seg["bvh_start"], seg["bvh_end"]
    if e <= s or e > len(pos_raw):
        return None
    raw = pos_raw[s:e:step]
    if raw.shape[0] < 4:
        return None
    clip, _, _ = segment_to_tensor(raw.copy(), t_out=T_OUT)
    return clip


# ---------------------------------------------------------------------------
# IKEA ASM dataset
# ---------------------------------------------------------------------------

def ikea_scan_list(database, split):
    subset = "training" if split == "train_subset" else "testing"
    scans = sorted(k for k, v in database.items() if v["subset"] == subset)
    if split == "train_subset":
        scans = scans[:TRAIN_SUBSET_IKEA]
    return scans


def ikea_pose_path(cache_dir, scan_key):
    return Path(cache_dir) / f"{scan_key.replace('/', '__')}.npy"


def ikea_timeline(annotations, length, label_to_id):
    gt = np.full(length, -1, dtype=np.int64)
    segments = []
    for ann in annotations:
        label = ann["label"]
        start, end = int(ann["segment"][0]), int(ann["segment"][1])
        start = min(max(start, 0), length - 1)
        end = min(max(end, start), length - 1)
        if label in ("NA", "other"):
            continue  # background; gt stays -1
        cls = label_to_id[label]
        gt[start : end + 1] = cls
        segments.append(
            {
                "class_id": cls,
                "start": start,
                "end": end,
                "duration_frames": end - start + 1,
                "label": label,
            }
        )
    return gt, segments


def ikea_windows(pose, window, stride):
    T = len(pose)
    ends = np.arange(stride, T, stride, dtype=int)
    windows = []
    for end in ends:
        start = max(0, end - window + 1)
        windows.append(normalize_clip(sample_clip(pose, start, end, IKEA_FRAMES)))
    if not windows:
        return np.empty((0, 3, IKEA_FRAMES, pose.shape[1]), dtype=np.float32), ends
    return np.stack(windows).astype(np.float32), ends


def ikea_segment_clip(pose, seg):
    return normalize_clip(sample_clip(pose, seg["start"], seg["end"], IKEA_FRAMES))


# ---------------------------------------------------------------------------
# Oracle RGB features (upper bound: crop timing from ground-truth segments)
# ---------------------------------------------------------------------------

def load_oracle_features(feats_path, meta_dir, split):
    part = "train" if split == "train_subset" else "val"
    with np.load(feats_path, allow_pickle=False) as feats:
        if "source_kind" in feats.files:
            source_kind = str(np.asarray(feats["source_kind"]).item())
            if source_kind != "oracle":
                raise SystemExit(
                    f"{feats_path} contains {source_kind!r} features; "
                    "--rgb-oracle requires segment-level oracle features"
                )
        feat_arr = np.asarray(feats[part])
    with open(Path(meta_dir) / f"{part}_meta.json") as f:
        meta = json.load(f)
    if meta and all(m.get("row", -1) < 0 for m in meta):
        raise SystemExit(
            f"{meta_dir} holds WINDOW-level meta (T1 data), not segment-level meta — "
            "oracle assignment would silently produce all-zero RGB. Pass --oracle-data "
            "(trimmed processed dir) and --oracle-features."
        )
    if feat_arr.ndim != 2 or len(feat_arr) != len(meta):
        raise SystemExit(
            f"{feats_path}:{part} has shape {feat_arr.shape}, but "
            f"{meta_dir}/{part}_meta.json has {len(meta)} rows; refusing "
            "misaligned oracle assignment"
        )
    return feat_arr, meta


def oracle_segment_features(rec_segments, meta, rec_id, dataset):
    """Map each GT segment of a recording to its cached feature row.

    Returns list of (start, end, feature_index) in timeline frames. InHARD
    meta rows key features by CSV row; IKEA meta rows carry start/end frames.
    """
    out = []
    if dataset == "inhard":
        row_to_idx = {m["row"]: i for i, m in enumerate(meta) if m["file"] == rec_id}
        for seg in rec_segments:
            idx = row_to_idx.get(seg["csv_row"])
            if idx is not None:
                out.append((seg["start"], seg["end"], idx))
    else:
        span_to_idx = {
            (m["start_frame"], m["end_frame"]): i
            for i, m in enumerate(meta)
            if m["file"] == rec_id
        }
        for seg in rec_segments:
            idx = span_to_idx.get((seg["start"], seg["end"]))
            if idx is not None:
                out.append((seg["start"], seg["end"], idx))
    return sorted(out)


def oracle_window_features(spans, feat_arr, ends, window):
    """Per-window feature: max-overlap GT segment, else most recent past
    segment, else zeros (scan start before any action)."""
    dim = feat_arr.shape[1]
    out = np.zeros((len(ends), dim), dtype=np.float32)
    for i, end in enumerate(ends):
        w_start = max(0, end - window + 1)
        best, best_ov = None, 0
        recent = None
        for s, e, idx in spans:
            ov = min(e, end) - max(s, w_start) + 1
            if ov > best_ov:
                best, best_ov = idx, ov
            if e <= end:
                recent = idx
        pick = best if best is not None else recent
        if pick is not None:
            out[i] = feat_arr[pick]
    return out


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_windows(model, X, device, rgb=None, batch_size=64):
    """Full per-window class probabilities (N, C) so post-processing
    (voting, smoothing, decoding) can compose."""
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device)
            if rgb is not None:
                rb = torch.from_numpy(rgb[i : i + batch_size]).to(device)
                logits = model(xb, rgb=rb)
            else:
                logits = model(xb)
            out.append(logits.softmax(dim=1).cpu().numpy())
    if not out:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Post-processing candidates (phase15 plan, Step 3 — all strictly causal)
# ---------------------------------------------------------------------------

def smooth_probs(probs, mode, param):
    """C3: causal probability smoothing over the update axis."""
    if mode == "ema":
        out = probs.copy()
        for i in range(1, len(out)):
            out[i] = param * out[i] + (1.0 - param) * out[i - 1]
        return out
    if mode == "median":
        k = int(param)
        if k < 1:
            raise SystemExit("--smooth median needs --smooth-param >= 1 (window length)")
        out = probs.copy()
        for i in range(len(out)):
            out[i] = np.median(probs[max(0, i - k + 1) : i + 1], axis=0)
        return out
    return probs


def fit_transitions(sequences, num_classes, alpha=1.0):
    """C5: bigram transition counts over stride-level label sequences
    (background = state num_classes), add-alpha smoothed, row-normalized."""
    n = num_classes + 1
    counts = np.full((n, n), alpha, dtype=np.float64)
    for seq in sequences:
        s = np.where(seq < 0, num_classes, seq)
        for a, b in zip(s[:-1], s[1:]):
            counts[a, b] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def forward_decode(probs, trans, has_bg_output=False):
    """C5: causal forward filtering over classes + background.

    Emissions: if the model has a trained background output (T1 variants,
    last column), probs are used directly; otherwise background emission is
    the confidence gap 1 - max(p) (declared heuristic, docs/phase15_results).
    Returns posterior (N, C+1); no future frames are used.
    """
    if has_bg_output:
        n_cls = probs.shape[1] - 1
        emit = probs.astype(np.float64)
    else:
        n_cls = probs.shape[1]
        emit = np.concatenate([probs, (1.0 - probs.max(axis=1, keepdims=True))], axis=1)
    emit = emit / emit.sum(axis=1, keepdims=True)
    post = np.zeros_like(emit)
    alpha = np.full(n_cls + 1, 1.0 / (n_cls + 1))
    for i in range(len(emit)):
        alpha = (alpha @ trans) * emit[i]
        s = alpha.sum()
        if s <= 0:
            alpha = np.full(n_cls + 1, 1.0 / (n_cls + 1))
        else:
            alpha /= s
        post[i] = alpha
    return post


def decoded_predictions(probs, trans, has_bg_output=False):
    """Map causal-decoder states to action ids, preserving background as -1."""
    post = forward_decode(probs, trans, has_bg_output=has_bg_output)
    state = post.argmax(axis=1)
    conf = post[np.arange(len(post)), state]
    num_actions = probs.shape[1] - int(has_bg_output)
    pred = np.where(state >= num_actions, -1, state)
    return conf, pred


def threshold_predictions(conf, pred, tau, tau_lo=None):
    """Plain threshold, or C4 hysteresis: enter a class at tau, keep the
    SAME class down to tau_lo, drop to background otherwise."""
    out = pred.copy()
    if tau_lo is None:
        out[conf < tau] = -1
        return out
    cur = -1
    for i in range(len(pred)):
        if conf[i] >= tau:
            cur = pred[i]
        elif cur >= 0 and pred[i] == cur and conf[i] >= tau_lo:
            pass  # sustain current class in the hysteresis band
        else:
            cur = -1
        out[i] = cur
    return out


def prediction_timeline(length, ends, pred):
    out = np.full(length, -1, dtype=np.int64)
    if len(ends) == 0:
        return out
    for i, end in enumerate(ends):
        nxt = ends[i + 1] if i + 1 < len(ends) else length
        out[end:nxt] = pred[i]
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def onset_stats(segments, ends, pred_updates, stride, sustain, fps):
    """Count confirmation only when enough on-grid observations fit the segment."""
    if stride < 1 or sustain < 1 or fps <= 0:
        raise ValueError("stride, sustain and fps must be positive")
    ends = np.asarray(ends)
    pred_updates = np.asarray(pred_updates)
    if ends.ndim != 1 or pred_updates.shape != ends.shape or np.any(np.diff(ends) <= 0):
        raise ValueError("onset predictions must align to a strictly increasing update grid")
    detected = 0
    skipped_short = 0
    latencies = []
    latency_fracs = []
    for seg in segments:
        first = np.searchsorted(ends, seg["start"], side="left")
        stop = np.searchsorted(ends, seg["end"], side="right")
        if stop - first < sustain:
            skipped_short += 1
            continue
        for i in range(first, stop - sustain + 1):
            j = i + sustain - 1
            if np.all(pred_updates[i : j + 1] == seg["class_id"]):
                detected += 1
                latency = ends[j] - seg["start"]
                latencies.append(latency / fps)
                latency_fracs.append(latency / max(seg["duration_frames"], 1))
                break
    return {
        "segments": len(segments),
        "detected": detected,
        "skipped_short_segments": skipped_short,
        "latencies_sec": latencies,
        "latency_fracs": latency_fracs,
    }


def timeline_to_segments(timeline):
    """Merge consecutive equal labels; drop background (-1)."""
    segs = []
    start = 0
    for t in range(1, len(timeline) + 1):
        if t == len(timeline) or timeline[t] != timeline[start]:
            if timeline[start] >= 0:
                segs.append((int(timeline[start]), start, t - 1))
            start = t
    return segs


def edit_score(gt_segs, pred_segs):
    """Normalized Levenshtein on label order (background excluded), in [0,100]."""
    a = [s[0] for s in gt_segs]
    b = [s[0] for s in pred_segs]
    if not a and not b:
        return 100.0
    m, n = len(a), len(b)
    dist = np.arange(n + 1, dtype=np.int64)
    for i in range(1, m + 1):
        prev_diag = dist[0]
        dist[0] = i
        for j in range(1, n + 1):
            cur = dist[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dist[j] = min(dist[j] + 1, dist[j - 1] + 1, prev_diag + cost)
            prev_diag = cur
    return 100.0 * (1.0 - dist[n] / max(m, n))


def f1_overlap_counts(gt_segs, pred_segs, iou_thresh):
    """Segmental F1@k counts (MS-TCN convention, background excluded)."""
    tp, fp = 0, 0
    hit = [False] * len(gt_segs)
    for label, ps, pe in pred_segs:
        best_iou, best_i = 0.0, -1
        for i, (gl, gs, ge) in enumerate(gt_segs):
            if gl != label:
                continue
            inter = min(pe, ge) - max(ps, gs) + 1
            if inter <= 0:
                continue
            union = max(pe, ge) - min(ps, gs) + 1
            iou = inter / union
            if iou > best_iou:
                best_iou, best_i = iou, i
        if best_i >= 0 and best_iou >= iou_thresh and not hit[best_i]:
            tp += 1
            hit[best_i] = True
        else:
            fp += 1
    fn = len(gt_segs) - sum(hit)
    return tp, fp, fn


def boundary_mask(gt, tol_frames):
    """Frames within tol of any GT label change (incl. action<->background)."""
    mask = np.zeros(len(gt), dtype=bool)
    change = np.nonzero(np.diff(gt) != 0)[0]
    for c in change:
        mask[max(0, c - tol_frames + 1) : min(len(gt), c + tol_frames + 1)] = True
    return mask


def decompose_errors(gt, pred, bmask, family_of):
    """Counts of wrong frames by registered category (phase15 plan)."""
    wrong = gt != pred
    d = {
        "frames": int(len(gt)),
        "wrong": int(wrong.sum()),
        "bg_fp": int((wrong & (gt < 0)).sum()),
        "missed": int((wrong & (gt >= 0) & (pred < 0)).sum()),
        "boundary": 0,
        "interior_same_family": 0,
        "interior_cross_family": 0,
        "interior_ungrouped": 0,
    }
    both = wrong & (gt >= 0) & (pred >= 0)
    d["boundary"] = int((both & bmask).sum())
    interior = both & ~bmask
    for g, p in zip(gt[interior], pred[interior]):
        fg, fp_ = family_of.get(int(g)), family_of.get(int(p))
        if fg is None or fp_ is None:
            d["interior_ungrouped"] += 1
        elif fg == fp_:
            d["interior_same_family"] += 1
        else:
            d["interior_cross_family"] += 1
    return d


def aggregate_frame_metrics(gt_all, pred_all, num_classes):
    bg = num_classes
    y_true = np.where(gt_all < 0, bg, gt_all)
    y_pred = np.where(pred_all < 0, bg, pred_all)
    gt_bg = gt_all < 0
    return {
        "frame_accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "frame_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.arange(num_classes + 1),
                average="macro",
                zero_division=0,
            )
        )
        if len(y_true)
        else 0.0,
        "bg_fp_rate": float((pred_all[gt_bg] >= 0).mean()) if gt_bg.any() else 0.0,
    }


def load_family_map(data_dir, classes):
    vg_path = Path(data_dir) / "verb_groups.json"
    if not vg_path.exists():
        return {}
    groups = json.load(open(vg_path))
    label_to_id = {c["label"]: int(c["id"]) for c in classes}
    family_of = {}
    for family, labels in groups.items():
        for label in labels:
            if label in label_to_id:
                family_of[label_to_id[label]] = family
    return family_of


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_timeline(path, gt, pred, labels):
    n = len(labels) + 1
    colors = ["#bdbdbd"] + list(plt.get_cmap("tab20").colors[: max(n - 1, 1)])
    cmap = ListedColormap(colors[:n])
    data = np.vstack([np.where(gt < 0, 0, gt + 1), np.where(pred < 0, 0, pred + 1)])
    fig, ax = plt.subplots(figsize=(12, 2.5))
    ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=n - 1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["GT", "pred"])
    ax.set_xlabel("frame")
    ax.set_title(path.stem)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_latency_cdf(out_path, thresholds, rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    for tau, row in zip(thresholds, rows):
        vals = np.sort(np.array(row["latencies_sec"], dtype=float))
        if len(vals) == 0:
            continue
        yy = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, yy, label=f"tau={tau:g}")
    ax.set_xlabel("latency (s)")
    ax.set_ylabel("CDF")
    ax.set_title("Onset latency CDF")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_metrics_vs_threshold(out_path, thresholds, rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, [r["frame_accuracy"] for r in rows], "o-", label="frame acc")
    ax.plot(thresholds, [r["frame_macro_f1"] for r in rows], "o-", label="macro-F1")
    ax.plot(thresholds, [r["detection_rate"] for r in rows], "o-", label="detection rate")
    ax.plot(thresholds, [r["f1_50"] for r in rows], "o-", label="F1@50")
    ax.set_xlabel("background threshold")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["inhard", "ikea"], default="inhard")
    ap.add_argument("--data", default=None, help="processed data dir (default per dataset)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", default="data/InHARD")
    ap.add_argument("--segments", default="data/ikea_asm/action_annotations/gt_segments.json")
    ap.add_argument("--pose-cache", default="data/ikea_asm/pose_dev3")
    ap.add_argument(
        "--split",
        choices=["official", "xsubject", "testing", "train_subset"],
        default=None,
        help="default: xsubject (inhard) / testing (ikea); train_subset = tau tuning",
    )
    ap.add_argument("--window", type=int, default=None, help="default 120 (inhard) / 72 (ikea)")
    ap.add_argument("--stride", type=int, default=None, help="default 15 (inhard) / 12 (ikea)")
    ap.add_argument("--sustain", type=int, default=2)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.0, 0.5, 0.7, 0.9])
    ap.add_argument("--boundary-tol-sec", type=float, default=0.5)
    ap.add_argument("--window2", type=int, default=None,
                    help="C2: second window scale, mean-prob voting with --window")
    ap.add_argument("--smooth", choices=["ema", "median"], default=None,
                    help="C3: causal probability smoothing")
    ap.add_argument("--smooth-param", type=float, default=0.7,
                    help="EMA alpha or median length")
    ap.add_argument("--transitions", default=None,
                    help="C5: transitions json (from --fit-transitions) -> causal forward decode")
    ap.add_argument("--fit-transitions", default=None, metavar="OUT_JSON",
                    help="fit the C5 bigram transition matrix from TRAIN-split "
                         "annotations at stride granularity, write json, exit")
    ap.add_argument("--tau-lo", type=float, default=None,
                    help="C4: hysteresis exit threshold (entry = each --thresholds tau)")
    ap.add_argument("--rgb-oracle", action="store_true",
                    help="fusion runs: per-window RGB from cached GT-segment features "
                         "(oracle crop timing upper bound)")
    ap.add_argument("--oracle-data", default=None,
                    help="dir with the SEGMENT-level meta for oracle assignment "
                         "(T1-fusion runs: the trimmed processed dir)")
    ap.add_argument("--oracle-features", default=None,
                    help="features npz for --rgb-oracle (default: run config's)")
    ap.add_argument("--rgb-stream", default=None,
                    help="dir of per-recording {ends,feats} npz from "
                         "scripts/phase15_stageb_*.py — LIVE causal features, "
                         "no oracle asterisk")
    ap.add_argument("--segment-aligned", action="store_true",
                    help="G1 sanity: one window per GT segment with exact boundaries; "
                         "must recover ~trimmed accuracy")
    ap.add_argument("--max-recordings", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ikea = args.dataset == "ikea"
    data_dir = args.data or ("data/ikea_asm/processed" if ikea else "data/processed_xsubject")
    split = args.split or ("testing" if ikea else "xsubject")
    window = args.window or (72 if ikea else 120)
    stride = args.stride or (12 if ikea else 15)
    fps = IKEA_FPS if ikea else OUT_FPS
    tol_frames = max(1, int(round(args.boundary_tol_sec * fps)))

    # ---- C5 transition fitting: annotations only, no model ----
    if args.fit_transitions:
        classes = json.load(open(Path(data_dir) / "classes.json"))
        sequences = []
        if ikea:
            database = json.load(open(args.segments))["database"]
            label_to_id = {c["label"]: int(c["id"]) for c in classes}
            for key in sorted(k for k, v in database.items() if v["subset"] == "training"):
                anns = database[key]["annotation"]
                length = max(int(a["segment"][1]) for a in anns) + 1
                gt, _ = ikea_timeline(anns, length, label_to_id)
                sequences.append(gt[stride::stride])
        else:
            class_map = {int(c["meta_num"]): int(c["id"]) for c in classes}
            df = pd.read_csv(next(Path(args.data_root).glob("**/InHARD.csv")))
            step = 4  # InHARD BVH is uniformly 120 Hz -> 30 Hz timeline
            train_recs = [f for f in S_TRAIN if f[:3] not in XSUBJECT_VAL] if split != "official" else list(S_TRAIN)
            for rec in train_recs:
                rows = df[df["File"] == rec]
                if not len(rows):
                    continue
                length = int(np.ceil(rows["Action_end_bvh_frame"].max() / step))
                gt, _ = inhard_timeline(rows, length, step, class_map)
                sequences.append(gt[stride::stride])
        trans = fit_transitions(sequences, len(classes))
        json.dump(
            {"dataset": args.dataset, "stride": stride, "num_classes": len(classes),
             "matrix": trans.tolist()},
            open(args.fit_transitions, "w"),
        )
        print(f"wrote {args.fit_transitions} from {len(sequences)} train sequences")
        return

    out = Path(args.out) if args.out else Path(args.run) / "stream"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model, classes, cfg = load_model(args.run, data_dir, device)
    # T1 streaming variants carry an explicit trained background class (last
    # id, label "background"): its predictions map to background (-1) and it
    # is excluded from the action-class metrics.
    bg_class = next((int(c["id"]) for c in classes if c["label"] == "background"), None)
    if bg_class is not None:
        assert bg_class == len(classes) - 1, "background must be the last class id"
        classes = [c for c in classes if int(c["id"]) != bg_class]
    labels = [c["label"] for c in classes]
    family_of = load_family_map(data_dir, classes)

    if args.rgb_oracle and args.rgb_stream:
        raise SystemExit("--rgb-oracle and --rgb-stream are mutually exclusive")
    if (args.rgb_oracle or args.rgb_stream) and not cfg.get("rgb_dim"):
        raise SystemExit("--rgb-oracle/--rgb-stream require a fusion run with rgb_dim")
    if args.rgb_stream and ikea:
        raise SystemExit("--rgb-stream currently supports InHARD Stage B features only")
    if args.segment_aligned and args.rgb_stream:
        raise SystemExit(
            "--segment-aligned cannot use per-update live features; use --rgb-oracle "
            "for the segment-aligned fusion sanity check"
        )
    if cfg.get("rgb_dim") and not (args.rgb_oracle or args.rgb_stream):
        raise SystemExit(
            "run was trained with RGB fusion; streaming it needs per-window features. "
            "Pass --rgb-oracle for the cached-feature upper bound or --rgb-stream for "
            "live Stage B features."
        )
    feat_arr, feat_meta = (None, None)
    if args.rgb_oracle:
        feats_path = args.oracle_features or cfg.get("rgb_features")
        if not feats_path:
            raise SystemExit("--rgb-oracle requires a fusion run (rgb_features in config)")
        feat_arr, feat_meta = load_oracle_features(feats_path, args.oracle_data or data_dir, split)

    stream_spec = cfg.get("skeleton_streams")
    if stream_spec:
        # window-then-derive: streams are rebuilt per window so velocity is
        # consistent with how trimmed training clips were derived
        from .evaluate import resolve_parents_path
        from .streams import build_streams
        stream_parents = json.load(open(resolve_parents_path(cfg, data_dir)))["parents"]

    if ikea:
        with open(args.segments) as f:
            database = json.load(f)["database"]
        label_to_id = {c["label"]: int(c["id"]) for c in classes}
        recordings = ikea_scan_list(database, split)
    else:
        parents = json.load(open(Path(data_dir) / "parents.json"))
        class_map = {int(c["meta_num"]): int(c["id"]) for c in classes}
        df = pd.read_csv(next(Path(args.data_root).glob("**/InHARD.csv")))
        recordings = inhard_recording_list(split)
    if args.max_recordings:
        recordings = recordings[: args.max_recordings]

    def apply_streams(windows):
        if stream_spec and len(windows):
            return build_streams(
                torch.from_numpy(windows), stream_spec, cfg["stream_format"], stream_parents
            ).numpy()
        return windows

    # ---- G1 sanity mode: exact GT segment windows ----
    if args.segment_aligned:
        correct, total = 0, 0
        for rec in recordings:
            if ikea:
                pose_p = ikea_pose_path(args.pose_cache, rec)
                if not pose_p.exists():
                    continue
                pose = np.load(pose_p)
                if len(pose) == 0:
                    print(f"  {rec}: empty pose cache, skipping")
                    continue
                gt, segments = ikea_timeline(database[rec]["annotation"], len(pose), label_to_id)
                clips = [ikea_segment_clip(pose, s) for s in segments]
            else:
                bvh_path = next(Path(args.data_root).glob(f"**/Skeleton/{rec}.bvh"), None)
                if bvh_path is None:
                    continue
                pos, pos_raw, step, _ = load_recording_positions(
                    bvh_path, parents["keep_indices"]
                )
                if len(pos) == 0:
                    print(f"  {rec}: empty recording, skipping")
                    continue
                gt, segments = inhard_timeline(df[df["File"] == rec], len(pos), step, class_map)
                clips = [inhard_segment_clip(pos_raw, s, step) for s in segments]
                # drop segments training itself excluded (<4 raw samples)
                segments = [s for s, c in zip(segments, clips) if c is not None]
                clips = [c for c in clips if c is not None]
            if not segments:
                continue
            X = apply_streams(np.stack(clips).astype(np.float32))
            rgb = None
            if feat_arr is not None:
                spans = oracle_segment_features(segments, feat_meta, rec, args.dataset)
                idx_by_span = {(s, e): i for s, e, i in spans}
                rgb = np.zeros((len(segments), feat_arr.shape[1]), dtype=np.float32)
                for k, seg in enumerate(segments):
                    i = idx_by_span.get((seg["start"], seg["end"]))
                    if i is not None:
                        rgb[k] = feat_arr[i]
            pred = predict_windows(model, X, device, rgb=rgb).argmax(axis=1)
            y = np.array([s["class_id"] for s in segments])
            correct += int((pred == y).sum())
            total += len(y)
        acc = correct / total if total else 0.0
        report = {
            "mode": "segment_aligned",
            "run": args.run,
            "dataset": args.dataset,
            "split": split,
            "rgb_oracle": bool(feat_arr is not None),
            "segments": total,
            "accuracy": acc,
        }
        json.dump(report, open(out / "segment_aligned_report.json", "w"), indent=2)
        print(f"segment-aligned accuracy {acc:.4f} ({correct}/{total})")
        print("wrote", out / "segment_aligned_report.json")
        return

    trans = None
    if args.transitions:
        tj = json.load(open(args.transitions))
        if tj["num_classes"] != len(classes) or tj["stride"] != stride:
            raise SystemExit("transitions json was fit for a different class set or stride")
        trans = np.array(tj["matrix"], dtype=np.float64)

    # ---- streaming mode ----
    per_tau_gt = [[] for _ in args.thresholds]
    per_tau_pred = [[] for _ in args.thresholds]
    per_tau_segments = [
        {"segments": 0, "detected": 0, "skipped_short_segments": 0,
         "latencies_sec": [], "latency_fracs": []}
        for _ in args.thresholds
    ]
    per_tau_f1 = [{k: [0, 0, 0] for k in F1_OVERLAPS} for _ in args.thresholds]
    per_tau_edit = [[] for _ in args.thresholds]
    per_tau_decomp = [None for _ in args.thresholds]
    first_timeline = None
    n_used = 0

    for rec in recordings:
        if ikea:
            pose_p = ikea_pose_path(args.pose_cache, rec)
            if not pose_p.exists():
                print(f"  {rec}: pose cache missing, skipping")
                continue
            pose = np.load(pose_p)
            if len(pose) == 0:
                print(f"  {rec}: empty pose cache, skipping")
                continue
            gt, segments = ikea_timeline(database[rec]["annotation"], len(pose), label_to_id)
            windows, ends = ikea_windows(pose, window, stride)
        else:
            bvh_path = next(Path(args.data_root).glob(f"**/Skeleton/{rec}.bvh"), None)
            if bvh_path is None:
                continue
            pos, _, step, frame_time = load_recording_positions(
                bvh_path, parents["keep_indices"]
            )
            if len(pos) == 0:
                print(f"  {rec}: empty recording, skipping")
                continue
            gt, segments = inhard_timeline(df[df["File"] == rec], len(pos), step, class_map)
            windows, ends = inhard_windows(pos, window, stride)
        n_used += 1
        windows = apply_streams(windows)
        rgb = None
        if feat_arr is not None:
            spans = oracle_segment_features(segments, feat_meta, rec, args.dataset)
            rgb = oracle_window_features(spans, feat_arr, ends, window)
        elif args.rgb_stream:
            try:
                rgb = load_live_features(
                    args.rgb_stream, rec, ends,
                    expected_dim=int(cfg["rgb_dim"]), expected_stride=stride,
                    expected_frame_time=frame_time,
                    expected_decimation_step=step,
                )
            except (FileNotFoundError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
        probs = predict_windows(model, windows, device, rgb=rgb)
        if args.window2:
            if ikea:
                windows2, _ = ikea_windows(pose, args.window2, stride)
            else:
                windows2, _ = inhard_windows(pos, args.window2, stride)
            # Live Stage B features are update-time crops, independent of the
            # skeleton window span, so both scales intentionally share them.
            # Oracle features are span-assigned and must be recomputed for W2.
            rgb2 = rgb
            if feat_arr is not None:
                rgb2 = oracle_window_features(spans, feat_arr, ends, args.window2)
            probs2 = predict_windows(model, apply_streams(windows2), device, rgb=rgb2)
            probs = (probs + probs2) / 2.0
        if args.smooth:
            probs = smooth_probs(probs, args.smooth, args.smooth_param)
        if trans is not None and len(probs):
            # Argmax over all states, including decoder background, so tau=0
            # has the same background semantics as the non-decoder branch.
            conf, pred_updates = decoded_predictions(
                probs, trans, has_bg_output=bg_class is not None
            )
        elif len(probs):
            pred_updates = probs.argmax(axis=1)
            conf = probs.max(axis=1)
            if bg_class is not None:
                pred_updates = np.where(pred_updates == bg_class, -1, pred_updates)
        else:
            pred_updates = np.empty(0, dtype=np.int64)
            conf = np.empty(0, dtype=np.float32)
        bmask = boundary_mask(gt, tol_frames)
        gt_segs = timeline_to_segments(gt)

        for i, tau in enumerate(args.thresholds):
            pred_tau = threshold_predictions(conf, pred_updates, tau, args.tau_lo)
            timeline = prediction_timeline(len(gt), ends, pred_tau)
            per_tau_gt[i].append(gt)
            per_tau_pred[i].append(timeline)
            pred_segs = timeline_to_segments(timeline)
            for k in F1_OVERLAPS:
                tp, fp_, fn = f1_overlap_counts(gt_segs, pred_segs, k)
                agg = per_tau_f1[i][k]
                agg[0] += tp
                agg[1] += fp_
                agg[2] += fn
            per_tau_edit[i].append(edit_score(gt_segs, pred_segs))
            dec = decompose_errors(gt, timeline, bmask, family_of)
            if per_tau_decomp[i] is None:
                per_tau_decomp[i] = dec
            else:
                for k in dec:
                    per_tau_decomp[i][k] += dec[k]
            stats = onset_stats(segments, ends, pred_tau, stride, args.sustain, fps)
            agg = per_tau_segments[i]
            agg["segments"] += stats["segments"]
            agg["detected"] += stats["detected"]
            agg["skipped_short_segments"] += stats["skipped_short_segments"]
            agg["latencies_sec"].extend(stats["latencies_sec"])
            agg["latency_fracs"].extend(stats["latency_fracs"])
            if first_timeline is None and i == len(args.thresholds) // 2:
                first_timeline = (rec.replace("/", "__"), gt, timeline)

    rows = []
    for i, tau in enumerate(args.thresholds):
        seg = per_tau_segments[i]
        row = aggregate_frame_metrics(
            np.concatenate(per_tau_gt[i]) if per_tau_gt[i] else np.empty(0, dtype=np.int64),
            np.concatenate(per_tau_pred[i]) if per_tau_pred[i] else np.empty(0, dtype=np.int64),
            len(classes),
        )
        row["threshold"] = tau
        row["edit_score"] = float(np.mean(per_tau_edit[i])) if per_tau_edit[i] else 0.0
        for k in F1_OVERLAPS:
            tp, fp_, fn = per_tau_f1[i][k]
            row[f"f1_{int(k * 100)}"] = float(2 * tp / (2 * tp + fp_ + fn)) if (tp + fp_ + fn) else 0.0
        row["segments"] = seg["segments"]
        row["detected_segments"] = seg["detected"]
        row["detection_rate"] = float(seg["detected"] / seg["segments"]) if seg["segments"] else 0.0
        row["skipped_short_segments"] = seg["skipped_short_segments"]
        lat, frac = seg["latencies_sec"], seg["latency_fracs"]
        row["latency_sec_median"] = float(np.median(lat)) if lat else None
        row["latency_sec_mean"] = float(np.mean(lat)) if lat else None
        row["latency_fraction_median"] = float(np.median(frac)) if frac else None
        row["error_decomposition"] = per_tau_decomp[i]
        row["latencies_sec"] = lat
        row["latency_fracs"] = frac
        rows.append(row)

    if first_timeline is not None:
        rec, gt, pred = first_timeline
        plot_timeline(out / f"timeline_{rec}.png", gt, pred, labels)
    plot_latency_cdf(out / "latency_cdf.png", args.thresholds, rows)
    plot_metrics_vs_threshold(out / "metrics_vs_threshold.png", args.thresholds, rows)

    report_rows = [
        {k: v for k, v in row.items() if k not in {"latencies_sec", "latency_fracs"}}
        for row in rows
    ]
    report = {
        "run": args.run,
        "dataset": args.dataset,
        "data": data_dir,
        "split": split,
        "window": window,
        "stride": stride,
        "sustain": args.sustain,
        "thresholds": args.thresholds,
        "boundary_tol_sec": args.boundary_tol_sec,
        "rgb_oracle": bool(feat_arr is not None),
        "rgb_stream": args.rgb_stream,
        "window2": args.window2,
        "smooth": args.smooth,
        "smooth_param": args.smooth_param if args.smooth else None,
        "transitions": args.transitions,
        "tau_lo": args.tau_lo,
        "recordings": n_used,
        "metrics": report_rows,
    }
    with open(out / "stream_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"stream eval {args.dataset} recordings {n_used} window {window} stride {stride}")
    for row in report_rows:
        latency_med = "n/a" if row["latency_sec_median"] is None else f"{row['latency_sec_median']:.3f}s"
        print(
            f"tau {row['threshold']:.2f} acc {row['frame_accuracy']:.4f}"
            f" macro-F1 {row['frame_macro_f1']:.4f} F1@50 {row['f1_50']:.4f}"
            f" edit {row['edit_score']:.1f} bgFP {row['bg_fp_rate']:.4f}"
            f" detect {row['detection_rate']:.4f} latency_med {latency_med}"
        )
    print("wrote", out / "stream_report.json")


if __name__ == "__main__":
    main()
