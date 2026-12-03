#!/usr/bin/env python3
"""Run the fixed three-backbone ablation sequentially; stop on any failure."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = (
    "build_backbone_ablation_cache.py", "run_component_ablation.mjs",
    "run_decoder_ablation.mjs", "run_appearance_skeleton_screen.mjs",
    "run_backbone_ablation_campaign.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def publish_status(output, value):
    temporary = output / "status.json.tmp"
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(output / "status.json")


def verify_seed0(output, payload, builder):
    receipt = json.loads((output / "input_s0/reconstruction_receipt.json").read_text())
    checks = receipt.get("seed0_reconstruction", {})
    if (receipt.get("seed") != 0 or receipt.get("reference_arrays_retained_exactly") is not True
            or set(checks) != {"skeleton_probabilities.f32", "boundary_probabilities.f32"}
            or any(row.get("passed") is not True for row in checks.values())
            or receipt.get("payload_receipt_sha256") != sha256(payload / "payload_receipt.json")
            or receipt.get("builder_sha256") != sha256(builder)):
        raise ValueError("seed0 full-array reconstruction prerequisite did not pass")


def run_campaign(root, output, payload, python, node, threads, batch_size):
    root, output, payload = root.resolve(), output.resolve(), payload.resolve()
    output.relative_to(root)
    if (output / "status.json").exists() or (output / "campaign_manifest.json").exists():
        raise FileExistsError("campaign already started; use a new output directory")
    for seed in (0, 1, 2):
        for name in (f"input_s{seed}", f"component_s{seed}.json", f"decoder_s{seed}.json", f"decoder_protocol_s{seed}.json"):
            if (output / name).exists():
                raise FileExistsError(output / name)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = {"state": "running", "seed": None, "stage": "preflight", "completed": [], "seconds": 0.0}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    builder = root / "scripts/build_backbone_ablation_cache.py"

    def stage(seed, name, command):
        status.update(seed=seed, stage=name, seconds=time.monotonic() - started)
        publish_status(output, status)
        stage_started = time.monotonic()
        subprocess.run(command, cwd=root, env=env, check=True)
        status["completed"].append({"seed": seed, "stage": name, "seconds": time.monotonic() - stage_started})

    publish_status(output, status)
    try:
        sources = {name: sha256(root / "scripts" / name) for name in SOURCE_NAMES}
        payload_hash = sha256(payload / "payload_receipt.json")
        for seed in (0, 1, 2):
            if seed:
                verify_seed0(output, payload, builder)
            input_dir = output / f"input_s{seed}"
            stage(seed, "reconstruct", [python, str(builder), "--payload", str(payload),
                  "--output", str(input_dir), "--seed", str(seed), "--threads", str(threads),
                  "--batch-size", str(batch_size)])
            if seed == 0:
                verify_seed0(output, payload, builder)
            component = output / f"component_s{seed}.json"
            stage(seed, "component_ablation", [node, str(root / "scripts/run_component_ablation.mjs"),
                  "--input", str(input_dir), "--output", str(component)])
            protocol = output / f"decoder_protocol_s{seed}.json"
            write_once(protocol, {
                "schema": "har_matched_decoder_ablation_v1", "backbone_seed": seed,
                "input_directory": str(input_dir.relative_to(root)),
                "input_manifest_sha256": sha256(input_dir / "manifest.json"),
                "baseline_report": str(component.relative_to(root)),
                "baseline_report_sha256": sha256(component), "seeds": [0, 1, 2],
                "conditions": ["skeleton_decoded", "skeleton_argmax", "fusion_decoded", "fusion_argmax"],
                "method": "Matched fixed 2x2 replay, no selection or parameter fitting",
                "evidence_scope": "exploratory_calibration_already_used_for_checkpoint_selection",
                "protected_final_accessed": False,
            })
            stage(seed, "decoder_ablation", [node, str(root / "scripts/run_decoder_ablation.mjs"),
                  "--protocol", str(protocol), "--output", str(output / f"decoder_s{seed}.json")])
        for name, expected in sources.items():
            if sha256(root / "scripts" / name) != expected:
                raise ValueError(f"campaign source changed during execution: {name}")
        reports = [output / f"{name}_s{seed}.json" for seed in (0, 1, 2) for name in ("component", "decoder", "decoder_protocol")]
        manifests = [output / f"input_s{seed}" / name for seed in (0, 1, 2) for name in ("manifest.json", "reconstruction_receipt.json")]
        write_once(output / "campaign_manifest.json", {
            "state": "completed", "backbone_seeds": [0, 1, 2], "fusion_seeds": [0, 1, 2],
            "source_sha256": sources, "payload_receipt_sha256": payload_hash,
            "files": {str(path.relative_to(output)): sha256(path) for path in [*reports, *manifests]},
            "seconds": time.monotonic() - started, "protected_final_accessed": False,
            "evidence_scope": "independent_backbone_seed_sensitivity_on_reused_calibration",
        })
        status.update(state="completed", seed=None, stage="completed", seconds=time.monotonic() - started)
        publish_status(output, status)
    except Exception as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}", seconds=time.monotonic() - started)
        publish_status(output, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/backbone_ablation_20260904"))
    parser.add_argument("--payload", type=Path, default=Path("outputs/backbone_ablation_20260904/payload"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--node", default="node")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch-size must be positive")
    run_campaign(ROOT, args.output, args.payload, args.python, args.node, args.threads, args.batch_size)


if __name__ == "__main__":
    main()
