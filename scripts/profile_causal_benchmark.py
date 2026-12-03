#!/usr/bin/env python3
"""Measure single-update CPU latency on the fitted temporal heads."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from har.evidence import sha256_file, write_once_json
from train_causal_benchmark_heads import make_model


def profile(model, features):
    samples = []
    state = None
    with torch.inference_mode():
        for index, update in enumerate(features):
            started = time.perf_counter_ns()
            _, _, state = model.forward_stream(update[None, None, :], state)
            if index >= 64:
                samples.append((time.perf_counter_ns() - started) / 1e6)
    return {
        f"p{q}_ms": float(np.percentile(samples, q))
        for q in (50, 95, 99)
    }


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan_hash = sha256_file(args.plan)
    plan = json.loads(args.plan.read_text())
    seed = plan["head_seeds"][0]
    results = []
    for condition in plan["conditions"]:
        for backbone in plan["backbones"]:
            name = condition["name"]
            directory = args.heads / f"backbone_s{backbone}" / f"{name}_s{seed}"
            report = json.loads((directory / "report.json").read_text())
            path = directory / "head.pt"
            digest = sha256_file(path)
            contract = report["contract"]
            if (
                contract["plan_sha256"] != plan_hash or contract["protected_final_opened"] is not False
                or contract["condition"] != condition or contract["seed"] != seed or contract["backbone"] != backbone
                or digest != report["artifacts"]["head.pt"]
            ):
                raise ValueError(f"latency checkpoint receipt changed: {directory}")
            model = make_model(condition, plan, report["feature_dimensions"], 14).eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            generator = torch.Generator().manual_seed(20261125)
            features = torch.randn((576, model.input_dim), generator=generator)
            results.append({
                "name": name, "backbone": backbone, "head_seed": seed, "checkpoint_sha256": digest,
                "parameters": report["parameters"], **profile(model, features),
            })
    write_once_json(args.out, {
        "plan_sha256": plan_hash, "scope": "CPU model call only, normalized synthetic inputs, batch=1, 64 warmups, 512 timed updates",
        "threads": 1, "platform": platform.machine(), "torch": str(torch.__version__), "results": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
