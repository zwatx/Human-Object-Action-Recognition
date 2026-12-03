"""Compare full-frame RGB and pose with matched causal hand regions on IMPACT."""

import argparse
from itertools import product
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

import cache_impact_hand_regions as regions
from har.evidence import sha256_file, write_once_json
import train_impact_front as pilot


ARMS = {
    "full_frame": ("long", "full_frame"),
    "current_regions": ("long", "current_regions"),
    "lagged_locations": ("long", "lagged_locations"),
}
SEEDS = (23117, 23131, 23143)
SOURCE = "scripts/train_impact_hand_regions.py"
ORIGINAL_CRITERION = pilot.criterion
ORIGINAL_INFER = pilot.infer
REGION_WIDTH = pilot.RGB_WIDTH * 2
DESIGN = "docs/research/har_impact_hand_regions_20261201.md"


def features(data, arm):
    appearance, hand, _, _, _ = data
    full = appearance[:, :pilot.RGB_WIDTH]
    views = appearance[:, pilot.RGB_WIDTH:].reshape(len(full), regions.SLOTS, pilot.RGB_WIDTH)
    if arm == "full_frame":
        roi = np.zeros((len(full), REGION_WIDTH), dtype=np.float32)
    else:
        slots = [0, 2] if arm == "current_regions" else [1, 3]
        roi = views[:, slots].reshape(len(full), REGION_WIDTH)
    return np.concatenate((full, hand, roi), axis=1)


def criterion(model, batch, weight):
    if model.training:
        return ORIGINAL_CRITERION(model, batch, weight)
    inputs, labels, boundaries, mask = batch
    verb, boundary = model(inputs)
    logits = verb[mask].reshape(-1, 2, pilot.CLASSES) - weight.log()
    ids = labels[mask]
    left = F.cross_entropy(logits[:, 0], ids // pilot.CLASSES)
    right = F.cross_entropy(logits[:, 1], ids % pilot.CLASSES)
    return (left + right) / 2 + .25 * F.binary_cross_entropy_with_logits(boundary[mask], boundaries[mask])


def role_data(root, crop_cache, base, selection, bindings, crop_hash, role):
    data = pilot.load_role(root / "cache", base, selection, bindings, role)
    appearance, geometry, labels, boundaries, records = data
    media_receipt = pilot.verified(root / "front_receipt.json", bindings["media_receipt_sha256"])
    media = json.loads(media_receipt.read_text())["media_sha256"]
    crop_features, receipts = [], {}
    with ZipFile(root / "annotations.zip") as archive:
        frame_counts = {row["recording"]: regions.archive_annotation(archive, row["recording"])[1]
                        for row in records}
    for row in records:
        name, start, stop = (row[key] for key in ("recording", "start", "stop"))
        count = stop - start
        frame_count = frame_counts[name]
        folder = crop_cache / name
        identity = {
            "recording": name, "role": role, "registration_sha256": crop_hash, "updates": count, "frames": frame_count,
            "source_receipt_sha256": base["recordings"][name], "media_sha256": media[name],
        }
        receipt = regions.read_record(folder, identity)
        path = folder / "regions.npz"
        plan = regions.crop_plan(geometry[start:stop], frame_count)
        if receipt["plan_sha256"] != regions.plan_digest(plan):
            raise ValueError("recorded IMPACT crop plan changed " + name)
        with np.load(path, allow_pickle=False) as saved:
            frames, crops, present = (saved[key] for key in ("frames", "regions", "present"))
            expected = np.asarray([[point is not None for point in row]
                                   for row in plan["centers"]], dtype=np.bool_)
            if (set(saved.files) != {"frames", "regions", "present"}
                    or not np.array_equal(frames, np.arange(count) * regions.STRIDE)
                    or crops.shape != (count, regions.SLOTS, pilot.RGB_WIDTH)
                    or crops.dtype != np.float32 or not np.isfinite(crops).all()
                    or present.dtype != np.bool_ or not np.array_equal(present, expected)
                    or np.any(crops[~present]) or receipt["paired_hand_counts"] != present[:, [0, 2]].sum(0).tolist()):
                raise ValueError("inconsistent hand-region features " + name)
        crop_features.append(crops.reshape(count, -1))
        receipts[name] = sha256_file(folder / "receipt.json")
    appearance = np.concatenate([appearance, np.concatenate(crop_features)], axis=1)
    return (appearance, geometry, labels, boundaries, records), receipts


def adjusted_infer(gradient):
    support = np.stack([np.bincount(rows, minlength=pilot.CLASSES) for rows in gradient[2].T])
    weight = np.minimum(np.sqrt(support.max(axis=1, keepdims=True) / np.maximum(support, 1)), 4)
    correction = np.log(weight.astype(np.float32))

    def infer(model, inputs, records, *, stream):
        return ORIGINAL_INFER(model, inputs, records, stream=stream) - correction
    return infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("sampler", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    root, cache, sampler, output = (path.resolve() for path in (args.root, args.cache, args.sampler, args.output))
    base, selection, bindings, cache_hash = regions.registration(root, cache, sampler)
    pilot.ARMS, pilot.SEEDS, pilot.WIDTH = ARMS, SEEDS, pilot.WIDTH + REGION_WIDTH
    pilot.features, pilot.criterion = features, criterion
    context = (root, cache, base, selection, bindings, cache_hash)
    gradient, gradient_receipts = role_data(*context, "gradient")
    checkpoint, checkpoint_receipts = role_data(*context, "checkpoint")
    design = {
        "region_registration_sha256": cache_hash, "gradient_receipts": gradient_receipts,
        "checkpoint_receipts": checkpoint_receipts, "arms": {name: list(value) for name, value in ARMS.items()},
        "seeds": list(SEEDS), "epochs": pilot.EPOCHS, "batch_chunks": pilot.BATCH,
        "model": pilot.PLAN, "width": pilot.WIDTH, "device": "cpu", "threads": 3,
        "checkpoint": "earliest corrected unweighted NLL plus boundary BCE",
        "sources": {name: sha256_file(pilot.PROJECT / name)
                    for name in (*pilot.SOURCES, SOURCE, regions.SOURCE, regions.SWIFT, DESIGN)},
    }
    registration = output / "registration.json"
    if args.stage == "train" and not registration.exists():
        write_once_json(registration, design)
    if registration.is_symlink() or json.loads(registration.read_text()) != design:
        raise ValueError("IMPACT region training registration changed")
    bound = sha256_file(registration)
    if args.stage == "train":
        pilot.train_all(output, bound, gradient, checkpoint)
        return
    fits = {}
    for arm, seed in product(ARMS, SEEDS):
        key = f"{arm}_s{seed}"
        fits[key] = pilot.read_fit(output / key, {"arm": arm, "seed": seed, "registration_sha256": bound})
    held, held_receipts = role_data(*context, "held")
    pilot.infer = adjusted_infer(gradient)
    evidence = output / "evidence"
    create = args.stage == "score" and not evidence.exists()
    predictions = pilot.evaluate(output, bound, gradient, held, fits, stream=not create)

    def report(archive):
        return {**pilot.result_report(archive, bound, fits, held, predictions, base["verbs"]),
                "held_region_receipts": held_receipts, "promotion": "none"}

    if create:
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            ready = Path(temporary) / "evidence"
            ready.mkdir()
            archive = ready / "predictions.npz"
            np.savez_compressed(archive, labels=held[2], **predictions)
            write_once_json(ready / "report.json", report(archive))
            ready.rename(evidence)
    else:
        archive, path = (evidence / key for key in ("predictions.npz", "report.json"))
        if evidence.is_symlink() or archive.is_symlink() or path.is_symlink():
            raise ValueError("unexpected IMPACT region evidence symlink")
        expected = {"labels": held[2], **predictions}
        with np.load(archive, allow_pickle=False) as saved:
            if set(saved.files) != set(expected):
                raise ValueError("IMPACT region prediction keys changed")
            for key, value in expected.items():
                np.testing.assert_array_equal(saved[key], value)
        if json.loads(path.read_text()) != report(archive):
            raise ValueError("IMPACT region metrics changed")
        if args.stage == "verify":
            receipt = {"report_sha256": sha256_file(path), "predictions_sha256": sha256_file(archive),
                       "models": len(fits), "all_streamed_predictions_exact": True}
            target = evidence / "verification.json"
            if not target.exists():
                write_once_json(target, receipt)
            if target.is_symlink() or json.loads(target.read_text()) != receipt:
                raise ValueError("IMPACT region verification changed")
    headline = json.loads((evidence / "report.json").read_text())["lanes"]
    for arm in ARMS:
        print(f"{arm}: accuracy {headline[arm]['accuracy']:.2%}, "
              f"foreground macro F1 {headline[arm]['foreground_verb_macro_f1']:.2%}", flush=True)


if __name__ == "__main__":
    main()
