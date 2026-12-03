"""Build per-recording causal RGB features and machine hand annotations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models import resnet18

from har.evidence import sha256_file, write_once_json
from prepare_impact_front import ANNOTATION_BASE, ANNOTATIONS_SHA, REVISION, choose_recordings


ROOT = Path(__file__).resolve().parents[1]
STRIDE = 15
WEIGHTS = "resnet18-f37072fd.pth"
WEIGHTS_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RGB_WIDTH = 512
JOINT_KEYS = ["VNHLKWRI", "VNHLKTCMC", "VNHLKTMP", "VNHLKTIP", "VNHLKTTIP"] + [
    f"VNHLK{digit}{joint}" for digit in "IMRP" for joint in ("MCP", "PIP", "DIP", "TIP")
]
HANDS = ("left", "right")
HAND_WIDTH = 2 * len(JOINT_KEYS) * 3


def archive_annotation(archive, name):
    data = json.loads(archive.read(f"{ANNOTATION_BASE}/front/{name}.json"))
    metadata = data["meta_data"]
    count = metadata["num_frames"]
    if (data["video_id"] != name or data["view"] != "front" or metadata["fps"] != 30
            or type(count) is not int or not 0 < count <= 30000
            or metadata["view_start"] != 0 or metadata["view_end"] != count - 1
            or data["view_start"] != 0 or data["view_end"] != count - 1):
        raise ValueError(f"unexpected annotation clock or extent for {name}")
    verbs = ["null", *[entry["name"] for entry in data["verbs"]]]
    if [entry["id"] for entry in data["verbs"]] != list(range(22)) or len(set(verbs)) != 23:
        raise ValueError("unexpected verb vocabulary")
    return data, count, verbs


def frame_annotations(data, count):
    labels = np.full((count, len(HANDS)), -1, dtype=np.int64)
    for segment in data["segments"]:
        start, stop, verb = (segment[key] for key in ("start_frame", "end_frame", "verb"))
        hand = HANDS.index(segment["entity"])
        if (not all(type(x) is int for x in (start, stop, verb))
                or not 0 <= start <= stop < count or not -1 <= verb < 22
                or (labels[start:stop + 1, hand] != -1).any()
                or (verb == -1) != (segment["action_label"] == 0)):
            raise ValueError("invalid or overlapping official hand annotation")
        labels[start:stop + 1, hand] = verb + 1
    if (labels < 0).any():
        raise ValueError("unannotated frame in selected official front recording")
    return labels


def hand_features(samples, frames):
    if [entry["frame"] for entry in samples] != frames.tolist():
        raise ValueError("sample frame grid does not match annotation grid")
    geometry = np.zeros((len(frames), len(HANDS), len(JOINT_KEYS), 3), dtype=np.float32)
    coverage = Counter()
    for row, sample in enumerate(samples):
        if not abs(sample["seconds"] - frames[row] / 30) < 0.017:
            raise ValueError("presentation time exceeds half a frame from expected clock")
        observations = sample["hands"]
        if not isinstance(observations, list) or len(observations) > 2:
            raise ValueError("unexpected hand observation count")
        for entry in observations:
            if entry["chirality"] not in (*HANDS, "unknown") or not 0 <= entry["confidence"] <= 1:
                raise ValueError("invalid hand identification")
            if set(entry["joints"]) != set(JOINT_KEYS):
                raise ValueError("unexpected Vision joint vocabulary")
            values = np.array([entry["joints"][key] for key in JOINT_KEYS])
            if values.shape != (len(JOINT_KEYS), 3) or not np.isfinite(values).all():
                raise ValueError("nonfinite Vision landmark")
            if (values[:, 2] < 0).any() or (values[:, 2] > 1).any():
                raise ValueError("invalid Vision landmark confidence")
        for side, hand in enumerate(HANDS):
            candidates = [entry for entry in observations if entry["chirality"] == hand]
            if not candidates:
                continue
            best = max(candidates, key=lambda entry: entry["joints"]["VNHLKWRI"][2])
            coords = np.asarray([best["joints"][key] for key in JOINT_KEYS], dtype=np.float32)
            good = (coords[:, 2] >= .3) & ((coords[:, :2] >= 0) & (coords[:, :2] <= 1)).all(1)
            geometry[row, side, good] = coords[good]
            coverage[hand] += int(good[0])
    return geometry.reshape(len(frames), HAND_WIDTH), dict(coverage)


def rgb_features(model, directory, frames):
    batches = []
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    scale = torch.tensor([.229, .224, .225])[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, len(frames), 32):
            images = []
            for frame in frames[start:start + 32]:
                with Image.open(directory / f"{frame}.jpg") as image:
                    # Preserve the workbench at the edges of the front view.
                    resized = ImageOps.pad(image.convert("RGB"), (224, 224), Image.Resampling.BILINEAR)
                    images.append(np.asarray(resized))
            rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
            batches.append(model((rgb - mean) / scale).numpy())
    features = np.concatenate(batches).astype(np.float32, copy=False)
    if features.shape != (len(frames), RGB_WIDTH) or not np.isfinite(features).all():
        raise ValueError("invalid RGB features")
    return features


def cache_one(model, sampler, root, cache, name, data, count, role, sources):
    destination = cache / name
    media = root / "front" / f"{name}.mp4"
    if media.is_symlink() or sha256_file(media) != sources["media_sha256"][name]:
        raise ValueError(f"media receipt mismatch for {name}")
    frames = np.arange(0, count, STRIDE, dtype=np.int64)
    labels = frame_annotations(data, count)[frames]
    identity = {
        "recording": name, "role": role, "updates": len(frames), "stride": STRIDE,
        "media_sha256": sources["media_sha256"][name],
        "annotation_source": "IMPACT v1.1 official per-hand verb intervals",
        "landmark_source": "Apple Vision hand pose request revision 1 (machine annotations)",
        "bindings": sources["bindings"],
    }
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=f".{name}.", dir=cache) as temp:
            samples_dir = Path(temp) / "samples"
            subprocess.run([sampler, media, samples_dir, str(count), "0", str(STRIDE)], check=True)
            annotations = samples_dir / "samples.json"
            hands, coverage = hand_features(json.loads(annotations.read_text()), frames)
            appearance = rgb_features(model, samples_dir, frames)
            ready = Path(temp) / "cache"
            ready.mkdir()
            np.savez_compressed(ready / "features.npz", frames=frames, rgb=appearance, hands=hands, labels=labels)
            annotations.rename(ready / "machine_landmarks.json")
            write_once_json(ready / "receipt.json", {
                **identity, "wrist_coverage_updates": coverage,
                "sha256": {key: sha256_file(ready / key) for key in ("features.npz", "machine_landmarks.json")},
            })
            if destination.exists():
                raise ValueError("concurrent feature publication")
            ready.rename(destination)
    if destination.is_symlink() or {file.name for file in destination.iterdir()} != {
            "features.npz", "machine_landmarks.json", "receipt.json"}:
        raise ValueError("invalid recording cache")
    receipt = json.loads((destination / "receipt.json").read_text())
    if ({key: receipt[key] for key in identity} != identity
            or set(receipt["sha256"]) != {"features.npz", "machine_landmarks.json"}
            or any((destination / file).is_symlink() or sha256_file(destination / file) != digest
                   for file, digest in receipt["sha256"].items())):
        raise ValueError("recording cache receipt changed")
    print(f"{role} {name} {len(frames)} updates, wrists {receipt['wrist_coverage_updates']}", flush=True)
    return sha256_file(destination / "receipt.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sampler", type=Path)
    args = parser.parse_args()
    root, sampler = (path.resolve(strict=True) for path in (args.root, args.sampler))
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    if cache.is_symlink():
        raise ValueError("unexpected feature cache symlink")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    annotations = root / "annotations.zip"
    if sha256_file(annotations) != ANNOTATIONS_SHA or sha256_file(root / WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("annotations or RGB checkpoint changed")
    subset, media = (json.loads((root / name).read_text())
                     for name in ("front_subset.json", "front_receipt.json"))
    if (media["subset_sha256"] != sha256_file(root / "front_subset.json") or subset["revision"] != REVISION
            or subset["annotations_sha256"] != ANNOTATIONS_SHA):
        raise ValueError("wrong external media input")
    sources = {
        "media_sha256": media["media_sha256"],
        "bindings": {
            "annotations_sha256": ANNOTATIONS_SHA, "media_receipt_sha256": sha256_file(root / "front_receipt.json"),
            "vision_source_sha256": sha256_file(ROOT / "scripts/impact/SampleFront.swift"),
            "vision_binary_sha256": sha256_file(sampler), "vision_macos": platform.mac_ver()[0],
            "python_source_sha256": sha256_file(Path(__file__)), "rgb_weights_sha256": WEIGHTS_SHA,
            "torch_version": str(torch.__version__),
        },
    }
    model = resnet18()
    model.load_state_dict(torch.load(root / WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    receipts = {}
    with ZipFile(annotations) as archive:
        selection = choose_recordings(archive)
        if {name: row["role"] for name, row in subset["records"].items()} != selection:
            raise ValueError("external recording split mismatch")
        verbs = None
        for name, role in sorted(selection.items(), key=lambda pair: (pair[1] == "held", pair[0])):
            data, count, vocabulary = archive_annotation(archive, name)
            if verbs is not None and verbs != vocabulary:
                raise ValueError("annotation vocabulary mismatch across recordings")
            verbs = vocabulary
            receipts[name] = cache_one(model, sampler, root, cache, name, data, count, role, sources)

    summary = {"stride": STRIDE, "git_revision": REVISION, "verbs": verbs, "recordings": receipts, **sources["bindings"]}
    target = cache / "manifest.json"
    if target.exists():
        if json.loads(target.read_text()) != summary:
            raise ValueError("existing feature manifest changed")
    else:
        write_once_json(target, summary)


if __name__ == "__main__":
    main()
