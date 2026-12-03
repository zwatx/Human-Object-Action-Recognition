"""Build receipt-bound causal pose and wrist updates from full InHARD-DT captures."""

import argparse
import csv
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from har import bvh
from har.evidence import sha256_file, write_once_json
import prepare_inhard_dt_skeletons as source


PROJECT = Path(__file__).resolve().parents[1]
AUDIT = PROJECT / "work/har-morning-20261201/dt-alignment/report.json"
NAME = re.compile(r"D\d{2}_R\d{2}")
ROLES = ("gradient", "checkpoint", "held")
TARGETS = ("Take screwdriver", "Put down screwdriver", "Take component", "Put down component")
JOINTS = ("Hips", "RightUpLeg", "RightLeg", "RightFoot", "LeftUpLeg", "LeftLeg", "LeftFoot", "Spine", "Spine1",
          "Spine2", "Spine3", "Neck", "Head", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
          "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand")
STRIDE = 60
BODY_WIDTH, WRIST_WIDTH = 2 * 3 * len(JOINTS) + 3, 24
SOURCE = "scripts/cache_inhard_dt_updates.py"


def verified(path, expected):
    if path.is_symlink() or sha256_file(path) != expected:
        raise ValueError(f"digital-twin input changed: {path.name}")
    return path


def registered_data(root, create=False):
    capture = root / "registration.json"
    capture_digest = sha256_file(capture)
    inventory = json.loads(capture.read_text())
    records = inventory["records"]
    directory = verified(root / "directory.bin", source.DIRECTORY_SHA256)
    original = source.canonical_records(source.directory_members(directory.read_bytes()))
    if (capture.is_symlink() or inventory["release"] != source.BASE
            or inventory["source_sha256"] != sha256_file(Path(source.__file__))
            or inventory["directory_sha256"] != source.DIRECTORY_SHA256 or records != original
            or len(records) != 26 or any(not NAME.fullmatch(name) for name in records)
            or any(name.split("_")[0] != row["subject"] or row["role"] not in ROLES for name, row in records.items())):
        raise ValueError("digital-twin capture registration changed")
    subjects = {role: {row["subject"] for row in records.values() if row["role"] == role} for role in ROLES}
    if tuple(map(len, subjects.values())) != (8, 2, 2) or len(set.union(*subjects.values())) != 12:
        raise ValueError("digital-twin roles cross participants")
    receipts = {key: root / f"{key}_receipt.json" for key in ("annotations", "skeletons")}
    identities = {key: json.loads(path.read_text()) for key, path in receipts.items()}
    if any(path.is_symlink() or identities[key]["registration_sha256"] != capture_digest
           or set(identities[key]["sha256"]) != set(records) for key, path in receipts.items()):
        raise ValueError("digital-twin source receipt drift")
    audit = json.loads(AUDIT.read_text())
    if (audit["capture_registration_sha256"] != capture_digest or audit["gradient_only"] is not True
            or len(audit["examples"]) != 12 or any(row["max_channel_difference"] != 0
            or abs(row["delta_frames"]) > 1 or row["unique_minimum"] is not True
            or records[row["capture"]]["role"] != "gradient" for row in audit["examples"])):
        raise ValueError("publisher-trim clock audit did not pass")
    contract = {
        "captures_sha256": capture_digest, "clock_audit_sha256": sha256_file(AUDIT),
        "source_receipts_sha256": {key: sha256_file(path) for key, path in receipts.items()},
        "sources_sha256": {name: sha256_file(PROJECT / name) for name in (
            SOURCE, "src/har/bvh.py", "scripts/prepare_inhard_dt_skeletons.py",
            "work/har-morning-20261201/audit-dt-trims.py",
        )},
        "stride_raw_frames": STRIDE, "body_columns": BODY_WIDTH, "wrist_columns": WRIST_WIDTH,
        "body_joints": list(JOINTS), "classes": ["other", *TARGETS],
    }
    output = root / "updates"
    registration = output / "registration.json"
    if create and not registration.exists():
        write_once_json(registration, contract)
    if output.is_symlink() or registration.is_symlink() or json.loads(registration.read_text()) != contract:
        raise ValueError("digital-twin update cache registration changed")
    return records, identities, sha256_file(registration)


def read_motion(path):
    header = []
    kept = []
    with path.open("rb") as stream:
        for line in stream:
            header.append(line)
            if line.lstrip().startswith(b"Frame Time:"):
                break
            if len(header) > 1200:
                raise ValueError("digital-twin BVH header exceeds bound")
        if not header or not header[-1].lstrip().startswith(b"Frame Time:"):
            raise ValueError("digital-twin BVH clock is missing")
        count, = re.findall(rb"Frames:\s*(\d+)", b"".join(header))
        count = int(count)
        if not 15 < count <= 400000:
            raise ValueError("digital-twin motion frame count exceeds bound")
        with tempfile.NamedTemporaryFile() as temporary:
            temporary.write(b"".join(header))
            temporary.flush()
            parsed = bvh.load(temporary.name, load_motion=False)
        if not .008 < parsed.frame_time < .009:
            raise ValueError("unexpected digital-twin frame time")
        columns = parsed.frames.shape[1]
        index = 0
        for line in stream:
            if not line.strip():
                continue
            if index % (STRIDE // 2) == 0:
                row = np.fromstring(line, sep=" ", dtype=np.float32)
                if row.shape != (columns,) or not np.isfinite(row).all():
                    raise ValueError("invalid digital-twin motion row")
                kept.append(row)
            index += 1
        if index != count:
            raise ValueError("digital-twin BVH extent disagrees with clock")
    parsed.frames = np.stack(kept)
    return parsed, count


def cues(motion):
    current = np.arange(0, len(motion.frames), 2)
    before = np.maximum(current - 1, 0)
    indices = [motion.joint_names.index(name) for name in JOINTS]
    et = motion.world_positions()[:, indices]
    relative = et - et[:, :1]
    body = np.concatenate((relative[current].reshape(len(current), -1),
                           (relative[current] - relative[before]).reshape(len(current), -1),
                           et[current, 0] - et[before, 0]), axis=1)
    axes = []
    for side in ("Right", "Left"):
        hand = motion.joints[motion.joint_names.index(f"{side}Hand")]
        axes.extend(hand.channel_start + hand.channels.index(f"{axis}rotation") for axis in "XYZ")
    angles = np.deg2rad(motion.frames[:, axes])
    a = angles[current]
    velocity = a - angles[before]
    wrist = np.concatenate((np.sin(a), np.cos(a), np.sin(velocity), np.cos(velocity) - 1), axis=1)
    return body, wrist, (current * (STRIDE // 2)).astype(np.int64)


def annotate(path, times, duration):
    votes = np.zeros((len(times), len(TARGETS)), dtype=np.bool_)
    clipped = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start, stop = float(row["Action_start"]), float(row["Action_end"])
            if not 0 <= start < stop < np.inf or start >= duration:
                raise ValueError("digital-twin interval starts outside the recording clock")
            clipped += int(stop > duration)
            if row["Action"] in TARGETS:
                lo, hi = np.searchsorted(times, (start, min(stop, duration)))
                votes[lo:hi, TARGETS.index(row["Action"])] = True
    labels = np.where(votes.any(1), votes.argmax(1) + 1, 0)
    valid = votes.sum(1) < 2
    labels[~valid] = len(TARGETS) + 1
    return labels.astype(np.int64), clipped


def identity(name, record, receipts, registration):
    return {"name": name, "role": record["role"], "subject": record["subject"],
            "registration_sha256": registration,
            "sources_sha256": {key: value["sha256"][name] for key, value in receipts.items()}}


def read_cache(folder, binding):
    path = folder / "receipt.json"
    receipt = json.loads(path.read_text())
    if folder.is_symlink() or path.is_symlink() or {key: receipt[key] for key in binding} != binding:
        raise ValueError("digital-twin recording provenance changed")
    return receipt, verified(folder / "cues.npz", receipt["cues_sha256"]), sha256_file(path)


def cache_record(root, name, binding):
    destination = root / "updates" / name
    if not destination.exists():
        raw = verified(root / "skeletons" / f"{name}.bvh", binding["sources_sha256"]["skeletons"])
        csv_path = verified(root / "annotations" / f"{name}.csv", binding["sources_sha256"]["annotations"])
        motion, count = read_motion(raw)
        body, wrist, frames = cues(motion)
        labels, clipped = annotate(csv_path, frames * motion.frame_time, count * motion.frame_time)
        if body.shape != (len(frames), BODY_WIDTH) or wrist.shape != (len(frames), WRIST_WIDTH):
            raise ValueError("invalid digital-twin feature extent")
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            ready = Path(tmp) / "ready"
            ready.mkdir()
            path = ready / "cues.npz"
            np.savez_compressed(path, body=body, wrist=wrist, frames=frames, labels=labels)
            write_once_json(ready / "receipt.json", {
                **binding, "cues_sha256": sha256_file(path), "raw_frames": count,
                "frame_time": motion.frame_time, "updates": len(frames),
                "ambiguous_updates": int(np.count_nonzero(labels == len(TARGETS) + 1)), "clipped_intervals": clipped,
            })
            ready.rename(destination)
    receipt, _, _ = read_cache(destination, binding)
    print(f"{name} {binding['role']}: {receipt['updates']} updates, "
          f"{receipt['ambiguous_updates']} ambiguous", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    records, receipts, registration = registered_data(args.root, create=True)
    for name, record in records.items():
        if record["role"] == args.role:
            cache_record(args.root, name, identity(name, record, receipts, registration))


if __name__ == "__main__":
    main()
