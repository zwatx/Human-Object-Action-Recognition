"""Fetch and cache additional recordings from the existing IMPACT gradient workers."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import cache_impact_front_features as cache
from har.evidence import sha256_file, write_once_json
import prepare_impact_front as prepare
import train_impact_front as pilot


SOURCE = "scripts/extend_impact_gradient.py"


def extra_recordings(archive, original):
    train, excluded = [], set(original)
    for hand in ("L", "R"):
        for role in ("train", "val", "test"):
            member = f"{prepare.ANNOTATION_BASE}/splits_TAS-B{hand}/{role}.split1.bundle"
            if role == "test" and member not in archive.namelist():
                continue
            names = {name for name in archive.read(member).decode().splitlines() if name.endswith("_front")}
            if not names or any(not prepare.ID.fullmatch(name) for name in names):
                raise ValueError("unexpected official data split")
            if role == "train":
                train.append(names)
            else:
                excluded.update(names)
    workers = {name.split("_")[0] for name, role in original.items() if role == "gradient"}
    selection = {name: "gradient" for name in sorted((train[0] & train[1]) - excluded)
                 if name.split("_")[0] in workers}
    if len(selection) != 30 or {name.split("_")[0] for name in selection} != workers:
        raise ValueError("unexpected IMPACT extension cohort")
    return selection


def extension(base, destination, create=False):
    _, path, original, _ = pilot.registered_roles(base, base / "cache")
    with ZipFile(base / "annotations.zip") as archive:
        selection = extra_recordings(archive, original)
    contract = {
        "base_feature_manifest_sha256": sha256_file(path), "annotations_sha256": prepare.ANNOTATIONS_SHA,
        "revision": prepare.REVISION, "new_roles": selection,
        "sources_sha256": {name: sha256_file(pilot.PROJECT / name) for name in (SOURCE, *pilot.SOURCES)},
    }
    registration = destination / "gradient_extension.json"
    if create and not registration.exists():
        write_once_json(registration, contract)
    if registration.is_symlink() or json.loads(registration.read_text()) != contract:
        raise ValueError("IMPACT gradient extension registration changed")
    return selection, sha256_file(registration)


def load_extension(base, root):
    selection, digest = extension(base, root)
    with patch.object(pilot, "choose_recordings", return_value=selection):
        manifest, path, confirmed, bindings = pilot.registered_roles(root, root / "cache")
    if confirmed != selection:
        raise ValueError("unexpected IMPACT extension feature scope")
    root_cache = root / "cache"
    data = pilot.load_role(root_cache, manifest, selection, bindings, "gradient")
    return data, {"gradient_extension_sha256": digest, "feature_manifest_sha256": sha256_file(path)}, manifest["verbs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "cache"))
    parser.add_argument("base", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("sampler", type=Path, nargs="?")
    args = parser.parse_args()
    base, target = (path.resolve() for path in (args.base, args.destination))
    if target == base or target in base.parents:
        raise ValueError("gradient extension needs a separate destination")
    selection, _ = extension(base, target, create=args.stage == "download")
    if args.stage == "download":
        for file, digest in (("annotations.zip", prepare.ANNOTATIONS_SHA), (cache.WEIGHTS, cache.WEIGHTS_SHA)):
            destination = target / file
            if not destination.exists():
                destination.hardlink_to(pilot.verified(base / file, digest))
            pilot.verified(destination, digest)
        producer, argv = prepare, [prepare.__file__, str(target)]
    else:
        if args.sampler is None:
            parser.error("cache requires the native sampler")
        producer, argv = cache, [cache.__file__, str(target), str(args.sampler.resolve())]
    with patch.object(producer, "choose_recordings", return_value=selection), patch.object(sys, "argv", argv):
        producer.main()


if __name__ == "__main__":
    main()
