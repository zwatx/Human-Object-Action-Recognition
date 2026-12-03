#!/usr/bin/env python3
"""Reconstruct allowed development rows for three frozen dense backbone seeds.

Prepare a portable, hash-bound payload locally; run inference on Dellbox. No
training, calibration fitting, model selection, or protected-final data access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np


DEFAULT_PLAN = Path("configs/backbone_ablation_20260904.json")
FIT = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
ALLOWED = (
    "P01_R01", "P01_R02", "P01_R03", "P03_R01", "P03_R03", "P03_R04",
    "P04_R01", "P04_R02", "P08_R01", "P08_R02", "P08_R03", "P08_R04",
    "P09_R01", "P09_R02", "P09_R03", "P10_R01", "P10_R02", "P10_R03",
    "P11_R01", "P11_R02", "P12_R01", "P12_R02", "P13_R02", "P14_R01", "P14_R02",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def require_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"input receipt drifted: {path}")


def validate_recordings(manifest):
    rows = manifest["recordings"]
    if [row["recording"] for row in rows] != list(ALLOWED):
        raise ValueError("exact 25-recording allowlist/order is required")
    cursor = 0
    for row in rows:
        subject = row["recording"][:3]
        role = "fit" if subject in FIT else "evaluation"
        if (row["subject"] != subject or row["role"] != role
                or row["start"] != cursor or row["stop"] <= cursor):
            raise ValueError("recording row alignment or role drifted")
        cursor = row["stop"]
    if cursor != manifest["rows"]:
        raise ValueError("recording slices do not cover input rows")


def allowed_windows(source, source_index, manifest, labels):
    """Select by recording identity, never assume source and cache row order."""
    validate_recordings(manifest)
    indexed = {row["recording"]: row for row in source_index["splits"]["train"]}
    windows = []
    for row in manifest["recordings"]:
        original = indexed[row["recording"]]
        selected = slice(original["start"], original["stop"])
        expected = labels[row["start"]:row["stop"]]
        if not np.array_equal(source["y"][selected], expected):
            raise ValueError(f"label alignment drift: {row['recording']}")
        value = source["X"][selected]
        if len(value) != len(expected):
            raise ValueError("window count drifted")
        windows.append(value)
    return np.concatenate(windows).astype(np.float32, copy=False)


def prepare(plan_path, output):
    plan = json.loads(plan_path.read_text())
    data, reference = Path(plan["source_data"]), Path(plan["source_input"])
    require_hash(reference / "manifest.json", plan["input_manifest_sha256"])
    manifest = json.loads((reference / "manifest.json").read_text())
    validate_recordings(manifest)
    for name, expected in manifest["receipts"].items():
        require_hash(reference / name, expected)
    for name, expected in plan["source_hashes"].items():
        require_hash(data / name, expected)
    checkpoints = Path(plan["checkpoint_root"])
    for seed, records in plan["checkpoint_hashes"].items():
        for name, expected in records.items():
            require_hash(checkpoints / f"s{seed}" / name, expected)
    # All source hashes are checked before opening any numeric artifact.
    labels = np.fromfile(reference / "labels.i32", dtype="<i4")
    index = json.loads((data / "sequence_index.json").read_text())
    with np.load(data / "train.npz", allow_pickle=False) as source:
        arrays = {name: source[name] for name in ("X", "y")}
        windows = allowed_windows(arrays, index, manifest, labels)
    if windows.shape != (manifest["rows"], 3, 45, 21):
        raise ValueError(f"unexpected dense joint shape: {windows.shape}")
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "windows.npy", windows, allow_pickle=False)
    shutil.copytree(reference, output / "reference")
    for name in ("parents.json", "classes.json"):
        shutil.copyfile(data / name, output / name)
    shutil.copyfile(plan_path, output / "plan.json")
    for seed, records in plan["checkpoint_hashes"].items():
        for name in records:
            destination = output / "checkpoints" / f"s{seed}" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoints / f"s{seed}" / name, destination)
    files = {str(path.relative_to(output)): sha256(path)
             for path in sorted(output.rglob("*")) if path.is_file()}
    write_json(output / "payload_receipt.json", {
        "schema": "har_backbone_ablation_payload_v1", "files": files,
        "rows": manifest["rows"], "recordings": list(ALLOWED),
        "protected_final_opened": False,
    })
    print(json.dumps({"payload": str(output), "rows": len(windows)}), flush=True)


def verify_payload(payload):
    receipt = json.loads((payload / "payload_receipt.json").read_text())
    if receipt["recordings"] != list(ALLOWED) or receipt["protected_final_opened"]:
        raise ValueError("payload subject scope drifted")
    for name, expected in receipt["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe payload receipt path")
        require_hash(payload / name, expected)
    manifest = json.loads((payload / "reference/manifest.json").read_text())
    validate_recordings(manifest)
    return json.loads((payload / "plan.json").read_text()), manifest


def validate_models(endpoint, temporal, seed, hashes):
    for config in (endpoint, temporal):
        protocol = config["protocol"]
        if (config["seed"] != seed or protocol["checkpoint_role"] != "calibration"
                or protocol["fit_subjects"] != list(FIT)
                or protocol["calibration_subjects"] != ["P13", "P14"]
                or protocol["final_used_for_training_or_checkpointing"]
                or protocol["selection_used_for_training_or_checkpointing"]):
            raise ValueError("checkpoint protocol drifted")
    if (endpoint.get("skeleton_streams") or endpoint.get("rgb_features")
            or endpoint.get("adaptive_graph")
            or endpoint.get("spatial_operator") != "stgcn"
            or endpoint["parameter_count"] != 3081466):
        raise ValueError("endpoint must be the original joint-only ST-GCN")
    embedding = temporal["embedding_config"]
    if (embedding["source_checkpoint_sha256"] != hashes["endpoint/best.pt"]
            or embedding["source_config_sha256"] != hashes["endpoint/config.json"]
            or temporal["input_dim"] != 256 or temporal["hidden_dim"] != 128
            or temporal["dilations"] != [1, 2, 3] or temporal["kernel_size"] != 3
            or temporal["update_stride"] != 15):
        raise ValueError("temporal checkpoint chain/architecture drifted")


def reconstruct(payload, manifest, temporal_config, seed, threads, batch_size):
    import torch
    from har.causal_seg import CausalTCN
    from har.graph import Graph
    from har.model import STGCN

    torch.set_num_threads(threads)
    parents = json.loads((payload / "parents.json").read_text())
    graph = Graph(parents["parents"], center=parents.get("center", 0))
    endpoint = STGCN(manifest["class_count"], graph.A)
    temporal = CausalTCN(
        num_classes=temporal_config["num_classes"], input_dim=256, hidden_dim=128,
        dropout=temporal_config["dropout"], dilations=[1, 2, 3], kernel_size=3,
    )
    root = payload / "checkpoints" / f"s{seed}"
    for name, model in (("endpoint", endpoint), ("temporal", temporal)):
        model.load_state_dict(torch.load(root / name / "best.pt", map_location="cpu", weights_only=True), strict=True)
        model.eval()
    windows = np.load(payload / "windows.npy", mmap_mode="r", allow_pickle=False)
    probabilities, boundaries = [], []
    with torch.inference_mode():
        for row in manifest["recordings"]:
            features = []
            for start in range(row["start"], row["stop"], batch_size):
                batch = np.array(windows[start:min(start + batch_size, row["stop"])], copy=True)
                features.append(endpoint.extract_features(torch.from_numpy(batch)))
            # Reset the causal temporal state at every recording boundary.
            logits, boundary_logits = temporal(torch.cat(features).unsqueeze(0))
            probabilities.append(torch.softmax(logits[0], dim=-1).numpy())
            boundaries.append(torch.sigmoid(boundary_logits[0]).numpy().reshape(-1))
            print(json.dumps({"seed": seed, "recording": row["recording"], "updates": row["stop"] - row["start"]}), flush=True)
    return np.concatenate(probabilities), np.concatenate(boundaries)


def reconstruction_check(reference, probabilities, boundary, tolerance):
    checks = {}
    for name, actual in (("skeleton_probabilities.f32", probabilities), ("boundary_probabilities.f32", boundary)):
        expected = np.fromfile(reference / name, dtype="<f4").reshape(actual.shape)
        difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        checks[name] = {"max_absolute_difference": float(difference.max()),
                       "passed": bool(np.allclose(actual, expected, **tolerance))}
    if not all(row["passed"] for row in checks.values()):
        raise ValueError(f"seed0 reconstruction failed: {checks}")
    return checks


def run(payload, output, seed, threads, batch_size):
    started = time.monotonic()
    plan, manifest = verify_payload(payload)
    if seed not in plan["backbone_seeds"]:
        raise ValueError("seed is outside frozen plan")
    if output.exists():
        raise FileExistsError(output)
    root = payload / "checkpoints" / f"s{seed}"
    endpoint = json.loads((root / "endpoint/config.json").read_text())
    temporal = json.loads((root / "temporal/config.json").read_text())
    hashes = plan["checkpoint_hashes"][str(seed)]
    validate_models(endpoint, temporal, seed, hashes)
    probabilities, boundary = reconstruct(payload, manifest, temporal, seed, threads, batch_size)
    if (probabilities.shape != (manifest["rows"], manifest["class_count"])
            or boundary.shape != (manifest["rows"],)
            or not np.isfinite(probabilities).all() or not np.isfinite(boundary).all()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("reconstructed probabilities are invalid")
    checks = reconstruction_check(payload / "reference", probabilities, boundary, plan["seed0_reconstruction_tolerance"]) if seed == 0 else None
    output.mkdir(parents=True, exist_ok=False)
    reference = payload / "reference"
    for name in manifest["receipts"]:
        shutil.copyfile(reference / name, output / name)
    if seed != 0:
        probabilities.astype("<f4").tofile(output / "skeleton_probabilities.f32")
        boundary.astype("<f4").tofile(output / "boundary_probabilities.f32")
    updated = copy.deepcopy(manifest)
    updated["receipts"] = {name: sha256(output / name) for name in manifest["receipts"]}
    provenance = updated["provenance"]
    for component in ("endpoint", "temporal"):
        provenance[f"{component}_checkpoint_sha256"] = hashes[f"{component}/best.pt"]
        provenance[f"{component}_config_sha256"] = hashes[f"{component}/config.json"]
    provenance.update({"skeleton_model": f"clean_dense_joint_endpoint_plus_temporal_seed{seed}",
                       "backbone_seed": seed, "checkpoint_selection": plan["checkpoint_selection"],
                       "backbone_ablation_plan_sha256": sha256(payload / "plan.json")})
    write_json(output / "manifest.json", updated)
    write_json(output / "reconstruction_receipt.json", {
        "seed": seed, "checkpoint_hashes": hashes, "seed0_reconstruction": checks,
        "reference_arrays_retained_exactly": seed == 0, "seconds": time.monotonic() - started,
        "payload_receipt_sha256": sha256(payload / "payload_receipt.json"),
        "builder_sha256": sha256(Path(__file__)), "threads": threads, "batch_size": batch_size,
        "protected_final_opened": False, "checkpoint_selection": plan["checkpoint_selection"],
    })
    print(json.dumps({"seed": seed, "output": str(output), "seconds": time.monotonic() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch-size must be positive")
    if args.prepare:
        prepare(args.plan, args.payload)
    else:
        if args.output is None or args.seed is None:
            parser.error("inference requires --output and --seed")
        run(args.payload, args.output, args.seed, args.threads, args.batch_size)


if __name__ == "__main__":
    main()
