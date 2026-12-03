"""Reproduce the fit-only InHARD kinematics audit without reading labels or video."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from har.bvh import BVH, Joint
from har.prepare_data import BODY_JOINTS
from har.protocol import FIT_SUBJECTS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs/backbone_ablation_20260904/payload/reference/manifest.json"
PIN = "705c3e3070c07470e2e05f3e21ef83959feea4e5a3d365e6020d8921dc555c12"
STREAMS = ROOT / "data/processed_xsubject_phase16/streams"
SKELETON = ROOT / "data/InHARD/Online/Skeleton"
OUT = ROOT / "outputs/fit_kinematics_audit_20261128/receipt.json"
CHANNELS = "Xposition Yposition Zposition Yrotation Xrotation Zrotation".split()


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit_rows(manifest):
    rows = [r for r in manifest["recordings"] if r["role"] == "fit"]
    if len({r["recording"] for r in rows}) != 22 or len(rows) != 22:
        raise ValueError("expected 22 unique fit recordings")
    for r in rows:
        name = r["recording"]
        if (not re.fullmatch(r"P\d{2}_R\d{2}", name) or name[:3] != r["subject"]
                or name[:3] not in FIT_SUBJECTS):
            raise ValueError("recording does not belong to fit role")
    if {r["subject"] for r in rows} != FIT_SUBJECTS:
        raise ValueError("incomplete fit subjects")
    return rows


def recording_path(directory, name, suffix):
    path = directory / (name + suffix)
    if path.resolve() != path:
        raise ValueError(f"unexpected symlink in {path}")
    return path


def stream_grid(path, row, source):
    if sha256(path) != source["stream_sha256"]:
        raise ValueError("unexpected stream hash")
    with np.load(path, allow_pickle=False) as data:
        ends = data["ends"]
        if (data["recording"].item() != row["recording"] or data["split"].item() != "train"
                or data["window"].item() != 45 or data["stride"].item() != 15
                or data["bvh_decimation_step"].item() != source["bvh_decimation_step"]
                or data["bvh_frame_time_seconds"].item() != source["bvh_frame_time_seconds"]):
            raise ValueError("stream metadata disagrees with contract")
    if (source["bvh_decimation_step"] != 4 or len(ends) != row["stop"] - row["start"]
            or len(ends) != source["updates"] or ends.dtype.kind not in "iu"
            or not np.array_equal(ends, np.arange(1, len(ends) + 1) * 15)):
        raise ValueError("unexpected endpoint grid")
    return ends


def hierarchy(lines):
    """Read the restricted export dialect, preserving End Site offsets."""
    stack, joints, sites = [], [], {}
    for line in lines:
        p = line.strip().split()
        if not p:
            continue
        if p[0] in {"ROOT", "JOINT"}:
            j = Joint(p[1], stack[-1] if stack else -1, None, [], len(joints) * 6)
            stack.append(len(joints))
            joints.append(j)
        elif p == ["End", "Site"]:
            stack.append(-1)
        elif p[0] == "OFFSET":
            offset = np.array(p[1:], dtype=float)
            if stack[-1] == -1:
                sites[joints[stack[-2]].name] = offset
            else:
                joints[stack[-1]].offset = offset
        elif p[0] == "CHANNELS":
            if p[1:] != ["6", *CHANNELS]:
                raise ValueError("different channel convention")
            joints[stack[-1]].channels = CHANNELS.copy()
        elif p == ["}"]:
            stack.pop()
    if stack or len(joints) != 59 or len(sites) != 13 or any(
            j.offset is None or j.channels != CHANNELS for j in joints):
        raise ValueError("incomplete or unexpected BVH hierarchy")
    return joints, sites


def read_motion(path):
    with path.open("rb") as f:
        header = []
        for line in f:
            if line.strip():
                header.append(line)
            if line.startswith(b"Frame Time:"):
                break
        if len(header) < 3 or header[-3].strip() != b"MOTION":
            raise ValueError("missing motion header")
        n = int(header[-2].split(b":")[1])
        dt = float(header[-1].split(b":")[1])
        joints, sites = hierarchy([line.decode("ascii") for line in header[:-3]])
        # float64 text parse lets the all-frame constancy test see small changes.
        frames = np.loadtxt(f, dtype=np.float64, ndmin=2)
    if frames.shape != (n, 6 * len(joints)) or not np.isfinite(frames).all():
        raise ValueError("invalid BVH motion")
    return joints, sites, frames.reshape(n, len(joints), 6), dt


def fk(joints, frames):
    """Independent float64 FK with intrinsic YXZ rotations, in header order."""
    position = np.empty((*frames.shape[:2], 3))
    local = Rotation.from_euler("YXZ", frames[:, :, 3:].reshape(-1, 3),
                                degrees=True).as_matrix().reshape(*frames.shape[:2], 3, 3)
    world = np.empty_like(local)
    for i, j in enumerate(joints):
        t = frames[:, i, :3] + j.offset
        if j.parent < 0:
            position[:, i], world[:, i] = t, local[:, i]
        else:
            p = j.parent
            position[:, i] = position[:, p] + apply(world[:, p], t)
            world[:, i] = world[:, p] @ local[:, i]
    return position, world


def apply(matrix, v):
    return np.einsum("...ij,...j->...i", matrix, v)


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-9):
        raise ValueError("degenerate direction")
    return v / length


def palm_basis(middle, index, pinky, side):
    forward = unit(middle)
    spread = index - pinky
    if side == "Left":
        spread = -spread
    cross = np.cross(forward, unit(spread))
    normal = unit(cross)
    basis = np.stack([forward, np.cross(normal, forward), normal], axis=-1)
    return basis, np.linalg.norm(cross, axis=-1)


def angles(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                 np.sum(a * b, axis=-1)))


def rotation_angles(m):
    return np.degrees(Rotation.from_matrix(m).magnitude())


def bounds(x):
    return [np.min(x, axis=0).tolist(), np.max(x, axis=0).tolist()]


def arm_matches(arm, elbow, wrist, normal, raw_indices, dt):
    upper, lower = unit(elbow - arm), unit(wrist - elbow)
    lateral = np.cross(upper, lower)
    projected = normal - (normal * lower).sum(-1, keepdims=True) * lower
    keep = ((np.linalg.norm(lateral, axis=-1) > 0.3)
            & (np.linalg.norm(projected, axis=-1) > 0.3))
    idx = np.flatnonzero(keep)
    if not len(idx):
        return {"pairs": 0}
    a, b = upper[idx], lower[idx]
    y = unit(lateral[idx])
    z = np.cross(b, y)
    roll = np.arctan2((projected[idx] * z).sum(-1), (projected[idx] * y).sum(-1))
    pairs = cKDTree(np.column_stack([a, b])).query_pairs(
        np.sqrt(2) * 2 * np.sin(np.deg2rad(3) / 2), output_type="ndarray")
    i, j = pairs.T
    mask = ((angles(a[i], a[j]) <= 3) & (angles(b[i], b[j]) <= 3)
            & ((raw_indices[idx[j]] - raw_indices[idx[i]]) * dt >= 6))
    i, j = i[mask], j[mask]
    if not len(i):
        return {"pairs": 0}
    delta = np.abs((np.rad2deg(roll[j] - roll[i]) + 180) % 360 - 180)
    k = int(delta.argmax())
    return {"pairs": len(delta), "median_deg": float(np.median(delta)),
            "max_deg": float(delta[k]), "max_pair_raw": raw_indices[idx[[i[k], j[k]]]].tolist(),
            "max_pair_upper_lower_deg": [float(angles(a[i[k]], a[j[k]])),
                                         float(angles(b[i[k]], b[j[k]]))]}


def hand_metrics(side, names, pos, rot, sites, raw, dt):
    def joint(suffix):
        return names.index(side + suffix)

    hi = joint("Hand")
    wrist = pos[:, hi]
    v = {finger: pos[:, joint("Hand" + finger + "1")] - wrist
         for finger in ("Thumb", "Index", "Middle", "Pinky")}
    basis, sine = palm_basis(v["Middle"], v["Index"], v["Pinky"], side)
    tips, bends = {}, {}
    for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        base = "Hand" + digit
        a, b, c = (pos[:, joint(base + n)] for n in "123")
        site = apply(rot[:, joint(base + "3")], sites[side + base + "3"])
        tips[digit] = c + site
        bends[digit] = [float(np.ptp(angle)) for angle in
                        (angles(b - a, c - b), angles(c - b, site))]
    forearm = joint("ForeArm")
    # Directly cancel the parent's world rotation to isolate hand-local movement.
    local = rot[:, forearm].transpose(0, 2, 1) @ rot[:, hi]
    hand_fingers = [i for i, n in enumerate(names) if n.startswith(side) and n not in BODY_JOINTS]
    in_hand = rot[:, hi].transpose(0, 2, 1)[:, None] @ rot[:, hand_fingers]
    drift = in_hand[0].transpose(0, 2, 1)[None] @ in_hand
    drift_deg = rotation_angles(drift.reshape(-1, 3, 3)).reshape(len(raw), len(hand_fingers))
    tip_basis, tip_sine = palm_basis(*(tips[k] - wrist for k in ("Middle", "Index", "Pinky")), side)
    thumb, index = tips["Thumb"] - wrist, tips["Index"] - wrist
    return {
        "min_basis_sine": float(sine.min()), "min_basis_determinant": float(np.linalg.det(basis).min()),
        "min_end_site_basis_sine": float(tip_sine.min()),
        "min_end_site_basis_determinant": float(np.linalg.det(tip_basis).min()),
        "base_vs_end_site_basis_angle_deg": bounds(rotation_angles(basis.transpose(0, 2, 1) @ tip_basis)),
        "middle_length": bounds(np.linalg.norm(v["Middle"], axis=-1)),
        "base_spread_length": bounds(np.linalg.norm(v["Index"] - v["Pinky"], axis=-1)),
        "grip_angle_thumb_index_end_sites_deg": bounds(angles(thumb, index)),
        "thumb_index_end_site_aperture": bounds(np.linalg.norm(thumb - index, axis=-1)),
        "thumb_index_joint3_aperture": bounds(np.linalg.norm(pos[:, joint("HandThumb3")]
                                                            - pos[:, joint("HandIndex3")], axis=-1)),
        "middle_joint3_wrist": bounds(np.linalg.norm(pos[:, joint("HandMiddle3")] - wrist, axis=-1)),
        "each_digit_bend_ranges_deg": bends,
        "finger_relative_hand_max_change_deg": float(drift_deg.max()),
        "finger_relative_hand_max_change_deg_by_name": {
            names[i]: float(val) for i, val in zip(hand_fingers, drift_deg.max(axis=0), strict=True)
        },
        "hand_relative_forearm_max_from_first_endpoint_deg": float(rotation_angles(local[0].T @ local).max()),
        "observed_similar_arm_directions": arm_matches(pos[:, joint("Arm")], pos[:, forearm],
                                                      wrist, basis[:, :, 2], raw, dt),
    }



def roll_intervention(joints, frame, side):
    """Rotate a leaf hand by +90° about the actual parent-to-wrist axis."""
    names = [j.name for j in joints]
    h = names.index(side + "Hand")
    # Axis in the parent frame is the same translation vector used by FK.
    axis = unit(joints[h].offset + frame[h, :3])
    local = Rotation.from_euler("YXZ", frame[h, 3:], degrees=True)
    changed = frame.copy()
    changed[h, 3:] = (Rotation.from_rotvec(axis * np.pi / 2) * local).as_euler("YXZ", degrees=True)
    positions, _ = fk(joints, np.stack([frame, changed]))
    vectors = [positions[:, names.index(side + "Hand" + digit + "1")] - positions[:, h]
               for digit in ("Middle", "Index", "Pinky")]
    basis, _ = palm_basis(*vectors, side)
    diff = positions[1] - positions[0]
    return {"basis_change_deg": float(rotation_angles(basis[0].T @ basis[1])),
            "max_body_position_change": float(np.abs(diff[[names.index(n) for n in BODY_JOINTS]]).max())}

def audit_bvh(path, source, ends):
    joints, sites, frames, dt = read_motion(path)
    names = [j.name for j in joints]
    finger_idx = [i for i, n in enumerate(names) if n not in BODY_JOINTS]
    if len(finger_idx) != 38 or len(set(names)) != 59:
        raise ValueError("unexpected joint set")
    step = max(1, round(1 / dt / 30))
    if (dt != source["bvh_frame_time_seconds"] or step != source["bvh_decimation_step"]
            or not np.array_equal(ends * step, np.arange(15 * step, len(frames), 15 * step))):
        raise ValueError("raw frame clock or grid differs from pinned stream")
    raw = ends * step
    pos, rot = fk(joints, frames[raw])
    reference = BVH(joints, frames[raw].astype("f4").reshape(len(raw), -1), dt).world_positions()
    error = float(np.abs(reference - pos).max())
    if error > 1e-3:
        raise ValueError("independent FK disagrees with har.bvh")
    # Reduce one joint at a time, avoiding a full advanced-indexed raw copy.
    ranges = np.array([np.ptp(frames[:, i], axis=0) for i in finger_idx])
    hands = {s: hand_metrics(s, names, pos, rot, sites, raw, dt) for s in ("Right", "Left")}
    for side, metrics in hands.items():
        metrics["synthetic_90deg_roll_first_endpoint"] = roll_intervention(joints, frames[raw[0]], side)
    shoulder_span = pos[:, names.index("RightShoulder")] - pos[:, names.index("LeftShoulder")]
    horizontal = shoulder_span[:, [0, 2]]
    layout = {"joints": [[j.name, j.parent, j.offset.tolist()] for j in joints],
              "end_sites": {k: v.tolist() for k, v in sites.items()}, "channels_per_joint": CHANNELS}
    return layout, {
        "path": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size,
        "raw_frames": len(frames), "raw_endpoint_bounds": [int(raw[0]), int(raw[-1])],
        "last_endpoint_seconds": float(raw[-1] * dt),
        "max_fk_difference_to_production": error,
        "root_world_all_frames": bounds(frames[:, 0, :3] + joints[0].offset),
        "shoulder_heading_min_horizontal_length": float(np.linalg.norm(horizontal, axis=-1).min()),
        "root_position_channels_at_start": frames[0, 0, :3].tolist(),
        "right_wrist_translation_channels_at_start": frames[0, names.index("RightHand"), :3].tolist(),
        "right_wrist_local_translation_norm_endpoint_bounds": bounds(np.linalg.norm(
            frames[raw, names.index("RightHand"), :3] + joints[names.index("RightHand")].offset, axis=-1)),
        "root_world_at_start": (frames[0, 0, :3] + joints[0].offset).tolist(),
        "finger_joint_order": [names[i] for i in finger_idx],
        "finger_local_channels_first_frame": frames[0, finger_idx].tolist(),
        "finger_local_channel_ranges_all_frames": ranges.tolist(),
        "hands": hands,
    }


def main():
    manifest_bytes = MANIFEST.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != PIN:
        raise ValueError("wrong reference manifest")
    manifest = json.loads(manifest_bytes)
    results, layouts = {}, {}
    for row in fit_rows(manifest):
        n = row["recording"]
        source = manifest["provenance"]["source_receipts"][n]
        stream = recording_path(STREAMS, n, ".npz")
        raw_path = recording_path(SKELETON, n, ".bvh")
        ends = stream_grid(stream, row, source)
        result = {"role": "fit", "subject": row["subject"], "payload_slice": [row["start"], row["stop"]],
                  "stream_path": str(stream.relative_to(ROOT)), "stream_sha256": source["stream_sha256"],
                  "updates": len(ends), "decimated_end_bounds": [int(ends[0]), int(ends[-1])],
                  "frame_time_seconds": source["bvh_frame_time_seconds"],
                  "decimation_step": source["bvh_decimation_step"], "raw": None}
        if raw_path.is_file():
            layout, raw = audit_bvh(raw_path, source, ends)
            layout_hash = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
            layouts[layout_hash] = layout
            result["raw"] = {**raw, "layout_id": layout_hash}
        results[n] = result
        print(n, result["raw"]["raw_frames"] if result["raw"] else "missing", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": 1, "manifest_sha256": PIN, "source": str(MANIFEST.relative_to(ROOT)),
               "raw_directory": str(SKELETON.relative_to(ROOT)), "layouts": layouts, "recordings": results}
    OUT.write_text(json.dumps(receipt, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
