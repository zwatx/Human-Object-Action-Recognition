#!/usr/bin/env python3
"""Run the paired endpoint refits from a verified fit-internal payload."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from har.evidence import sha256_file, write_once_json
from s3_campaign import CALIBRATION_RECORDINGS, CHECKPOINT_RECORDINGS, FIT_RECORDINGS


def verify_prepared(prepared, plan):
    path = prepared / "contract.json"
    if sha256_file(path) != plan["prepared_contract_sha256"]:
        raise ValueError("fit-internal dataset contract changed")
    contract = json.loads(path.read_text())
    fit = [recording for recording in FIT_RECORDINGS if recording not in CHECKPOINT_RECORDINGS]
    if (
        contract["fit_recordings"] != fit
        or contract["checkpoint_recordings"] != list(CHECKPOINT_RECORDINGS)
        or contract["calibration_recordings"] != list(CALIBRATION_RECORDINGS)
        or contract["checkpoint_is_fit_internal"] is not True
        or contract["calibration_used_for_training_or_selection"] is not False
    ):
        raise ValueError("endpoint training roles changed")
    names = ("train.npz", "val.npz", "classes.json", "parents.json")
    for name in names:
        relative = f"training/{name}"
        file = prepared / relative
        evidence = contract["receipts"][relative]
        if file.stat().st_size != evidence["size"] or sha256_file(file) != evidence["sha256"]:
            raise ValueError(f"fit-internal dataset input changed: {relative}")
    return contract


def run(args):
    plan = json.loads(args.plan.read_text())
    plan_hash = sha256_file(args.plan)
    source = Path(__file__).resolve().parents[1] / "src" / "har"
    source_files = ["train.py", "model.py", "augment.py", "graph.py", "streams.py"]
    sources = {name: sha256_file(source / name) for name in source_files}
    verify_prepared(args.prepared, plan)
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = args.out / "launch.json"
    launch = {
        "plan_sha256": plan_hash,
        "dataset_contract_sha256": plan["prepared_contract_sha256"],
        "trainer_source_sha256": sources,
        "python": sys.version,
        "device": args.device,
        "protected_final_opened": False,
    }
    if receipt.exists():
        if json.loads(receipt.read_text()) != launch:
            raise ValueError("endpoint benchmark launch contract changed")
    else:
        write_once_json(receipt, launch)
    for seed in plan["seeds"]:
        for name, options in plan["conditions"].items():
            output = args.out / f"{name}_s{seed}"
            completed = output / "benchmark_complete.json"
            if completed.exists():
                previous = json.loads(completed.read_text())
                if (previous["plan_sha256"] != plan_hash or previous["condition"] != name
                        or previous["seed"] != seed or previous["epochs_completed"] != plan["epochs"]):
                    raise ValueError(f"completed endpoint fit changed: {output}")
                for filename, digest in previous["artifact_sha256"].items():
                    if sha256_file(output / filename) != digest:
                        raise ValueError(f"completed endpoint artifact changed: {output / filename}")
                continue
            output.mkdir(exist_ok=True)
            command = [
                sys.executable, "-u", "-m", "har.train", "--data", str(args.prepared / "training"),
                "--out", str(output), "--device", args.device, "--seed", str(seed),
                "--epochs", str(plan["epochs"]), "--min-epochs", str(plan["epochs"]),
                "--batch-size", str(plan["batch_size"]), "--lr", str(plan["learning_rate"]), "--save-state",
                *options,
            ]
            state = output / "train_state.pt"
            if state.exists():
                command.extend(["--resume-state", str(state)])
            started = time.monotonic()
            final_weights = output / "last.pt"
            if final_weights.is_file():
                # The local trainer's resume file contains NumPy RNG state as well as tensors.
                saved = torch.load(state, map_location="cpu", weights_only=False)
                weights = torch.load(final_weights, map_location="cpu", weights_only=True)
                if (
                    saved["epoch"] != plan["epochs"] - 1
                    or set(saved["model"]) != set(weights)
                    or any(not torch.equal(weights[key], saved["model"][key]) for key in weights)
                ):
                    raise ValueError(f"endpoint final state does not match the resumed run: {output}")
                print(f"verifying completed {name} seed {seed}", flush=True)
            else:
                print(f"start {name} seed {seed}", flush=True)
                subprocess.run(command, check=True)
            history = json.loads((output / "history.json").read_text())
            if [row["epoch"] for row in history] != list(range(plan["epochs"])):
                raise ValueError(f"incomplete endpoint fit: {output}")
            artifacts = ("config.json", "history.json", "best.pt", "last.pt", "train_state.pt")
            write_once_json(completed, {
                "plan_sha256": plan_hash,
                "condition": name,
                "seed": seed,
                "epochs_completed": len(history),
                "best_epoch": max(history, key=lambda row: row["val_acc"])["epoch"],
                "elapsed_seconds": time.monotonic() - started,
                "total_epoch_seconds": sum(row["sec"] for row in history),
                "artifact_sha256": {filename: sha256_file(output / filename) for filename in artifacts},
                "protected_final_opened": False,
            })
            print(f"finish {name} seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    run(parser.parse_args())
