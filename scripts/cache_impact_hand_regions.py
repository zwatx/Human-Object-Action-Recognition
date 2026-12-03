"""Cache equal-size regions at current and lagged hand locations in IMPACT."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

from cache_impact_front_features import JOINT_KEYS, RGB_WIDTH, STRIDE, WEIGHTS, WEIGHTS_SHA, archive_annotation
from har.evidence import sha256_file, write_once_json
from train_impact_front import PROJECT, ROLES, registered_roles, verified


FRACTION = .22
DELAY = 12
SLOTS = 4
WRIST = JOINT_KEYS.index("VNHLKWRI")
INDEX_KNUCKLE = JOINT_KEYS.index("VNHLKIMCP")
SOURCE = "scripts/cache_impact_hand_regions.py"
SWIFT = "scripts/impact/SampleHandRegions.swift"


def crop_centers(geometry):
    """Order slots as [left current, left lagged, right current, right lagged]."""
    points = geometry.reshape(len(geometry), 2, len(JOINT_KEYS), 3)
    wrist, knuckle = points[..., WRIST, :], points[..., INDEX_KNUCKLE, :]
    valid = (wrist[..., 2] > 0) & (knuckle[..., 2] > 0)
    centers = (wrist[..., :2] + knuckle[..., :2]) / 2
    rows = [[None] * SLOTS for _ in points]
    for index in range(DELAY, len(points)):
        for side in range(2):
            if valid[index, side] and valid[index - DELAY, side]:
                for offset, location in enumerate((index, index - DELAY)):
                    rows[index][2 * side + offset] = centers[location, side].tolist()
    return rows


def crop_plan(geometry, frame_count):
    return {"frameCount": frame_count, "stride": STRIDE, "fraction": FRACTION, "centers": crop_centers(geometry)}


def plan_digest(plan):
    return sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()


def encode_crops(model, directory, centers):
    slots = [(index, slot) for index, row in enumerate(centers)
             for slot, point in enumerate(row) if point is not None]
    names = [f"{index * STRIDE}-{slot}.jpg" for index, slot in slots]
    if {path.name for path in directory.iterdir()} != set(names):
        raise ValueError("native hand crop extent differs from plan")
    result = np.zeros((len(centers), SLOTS, RGB_WIDTH), dtype=np.float32)
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    scale = torch.tensor([.229, .224, .225])[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, len(slots), 64):
            images = []
            for name in names[start:start + 64]:
                with Image.open(directory / name) as image:
                    if image.size != (224, 224) or image.mode != "RGB":
                        raise ValueError("unexpected native hand crop layout")
                    images.append(np.asarray(image))
            rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
            encoded = model((rgb - mean) / scale).numpy()
            for (index, slot), values in zip(slots[start:start + 64], encoded, strict=True):
                result[index, slot] = values
    if not np.isfinite(result).all():
        raise ValueError("nonfinite hand region representation")
    return result


def registration(root, output, sampler, create=False):
    base, path, selection, bindings = registered_roles(root, root / "cache")
    contract = {
        "feature_manifest_sha256": sha256_file(path), "roles": selection,
        "media_receipt_sha256": bindings["media_receipt_sha256"],
        "delay_updates": DELAY, "side_length_fraction": FRACTION, "crop_resolution": 224,
        "rgb_weights_sha256": WEIGHTS_SHA, "output_slots": SLOTS,
        "source_sha256": {name: sha256_file(PROJECT / name) for name in (SOURCE, SWIFT)},
        "binary_sha256": sha256_file(sampler), "macos": platform.mac_ver()[0],
        "torch": str(torch.__version__), "threads": 4,
    }
    target = output / "registration.json"
    if create and not target.exists():
        write_once_json(target, contract)
    if target.is_symlink() or json.loads(target.read_text()) != contract:
        raise ValueError("IMPACT hand region registration changed")
    return base, selection, bindings, sha256_file(target)


def cache_record(model, sampler, root, output, name, frame_count, role, base, binding, media_sha):
    destination = output / name
    source = root / "cache" / name
    source_receipt = json.loads(verified(source / "receipt.json", base["recordings"][name]).read_text())
    updates = (frame_count - 1) // STRIDE + 1
    identity = {
        "recording": name, "role": role, "registration_sha256": binding, "updates": updates, "frames": frame_count,
        "source_receipt_sha256": base["recordings"][name], "media_sha256": media_sha,
    }
    if (source_receipt["recording"] != name or source_receipt["role"] != role
            or source_receipt["media_sha256"] != media_sha or source_receipt["updates"] != updates):
        raise ValueError("IMPACT crop source identity changed")
    if not destination.exists():
        with np.load(verified(source / "features.npz", source_receipt["sha256"]["features.npz"]),
                     allow_pickle=False) as original:
            frames, hands = original["frames"], original["hands"]
        if (not np.array_equal(frames, np.arange(updates) * STRIDE)
                or hands.shape != (updates, 2 * len(JOINT_KEYS) * 3) or not np.isfinite(hands).all()):
            raise ValueError("invalid IMPACT hand geometry and frame extent")
        plan = crop_plan(hands, frame_count)
        centers = plan["centers"]
        with tempfile.TemporaryDirectory(prefix=f".{name}.", dir=output) as temporary:
            paths = Path(temporary)
            plan_path = paths / "plan.json"
            write_once_json(plan_path, plan)
            if sha256_file(plan_path) != plan_digest(plan):
                raise ValueError("native crop plan bytes changed")
            media = verified(root / "front" / f"{name}.mp4", media_sha)
            subprocess.run([sampler, media, paths / "jpeg", plan_path], check=True)
            crops = encode_crops(model, paths / "jpeg", centers)
            ready = paths / "assembled"
            ready.mkdir()
            values = ready / "regions.npz"
            present = np.asarray([[point is not None for point in row] for row in centers], dtype=np.bool_)
            np.savez_compressed(values, frames=frames, regions=crops, present=present)
            write_once_json(ready / "receipt.json", {
                **identity, "plan_sha256": sha256_file(plan_path), "regions_sha256": sha256_file(values),
                "paired_hand_counts": present[:, [0, 2]].sum(0).tolist(),
            })
            ready.rename(destination)
    receipt = read_record(destination, identity)
    print(f"{role} {name}: {updates} updates, paired hands {receipt['paired_hand_counts']}", flush=True)


def read_record(folder, identity):
    path = folder / "receipt.json"
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("unexpected IMPACT hand region symlink")
    receipt = json.loads(path.read_text())
    if {key: receipt[key] for key in identity} != identity:
        raise ValueError("IMPACT hand region cache identity changed")
    verified(folder / "regions.npz", receipt["regions_sha256"])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sampler", type=Path)
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    root, output, sampler = (path.resolve() for path in (args.root, args.output, args.sampler))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base, selection, bindings, registration_hash = registration(root, output, sampler, create=True)
    media = json.loads(verified(root / "front_receipt.json", bindings["media_receipt_sha256"]).read_text())
    model = resnet18()
    model.load_state_dict(torch.load(verified(root / WEIGHTS, WEIGHTS_SHA), map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    with ZipFile(root / "annotations.zip") as archive:
        for name, role in sorted(selection.items()):
            if role == args.role:
                _, frame_count, _ = archive_annotation(archive, name)
                cache_record(model, sampler, root, output, name, frame_count, role, base,
                             registration_hash, media["media_sha256"][name])


if __name__ == "__main__":
    main()
