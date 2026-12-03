#!/usr/bin/env python3
"""Cache embeddings on the receipt-bound development payload only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from build_backbone_ablation_cache import validate_models, verify_payload
from har.causal_seg import CausalTCN
from har.evidence import sha256_file, write_once_json
from har.graph import Graph
from har.model import STGCN
from phase16_embed_updates import extract


def run(plan_path, payload, output, threads):
    started = time.monotonic()
    plan = json.loads(plan_path.read_text())
    receipt_path = payload / "payload_receipt.json"
    if sha256_file(receipt_path) != plan["payload_receipt_sha256"]:
        raise ValueError("benchmark payload receipt changed")
    source_plan, manifest = verify_payload(payload)
    windows = np.load(payload / "windows.npy", mmap_mode="r", allow_pickle=False)
    if windows.shape != (manifest["rows"], 3, 45, 21) or windows.dtype != np.float32:
        raise ValueError("skeleton payload shape or dtype changed")

    torch.set_num_threads(threads)
    device = torch.device("cpu")
    parents = json.loads((payload / "parents.json").read_text())
    graph = Graph(parents["parents"], center=parents["center"])
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    reconstruction = None
    for seed in plan["backbones"]:
        print(f"extracting frozen backbone {seed} on {len(windows)} updates", flush=True)
        source = payload / "checkpoints" / f"s{seed}"
        endpoint_config = json.loads((source / "endpoint/config.json").read_text())
        temporal_config = json.loads((source / "temporal/config.json").read_text())
        validate_models(endpoint_config, temporal_config, seed, source_plan["checkpoint_hashes"][str(seed)])
        model = STGCN(manifest["class_count"], graph.A)
        model.load_state_dict(torch.load(source / "endpoint/best.pt", map_location="cpu", weights_only=True))
        # extract() uses torch.from_numpy, so give it a writable copy.
        embeddings = extract(model, np.array(windows), device, batch_size=64)
        if embeddings.shape != (manifest["rows"], 256) or not np.isfinite(embeddings).all():
            raise ValueError("invalid frozen endpoint embeddings")
        if seed == 0:
            temporal = CausalTCN(manifest["class_count"]).eval()
            temporal.load_state_dict(torch.load(source / "temporal/best.pt", map_location="cpu", weights_only=True))
            scores = []
            with torch.inference_mode():
                for row in manifest["recordings"]:
                    value = torch.from_numpy(embeddings[row["start"]:row["stop"]])
                    logits, _ = temporal(value.unsqueeze(0))
                    scores.append(logits[0].softmax(dim=-1).numpy())
            actual = np.concatenate(scores)
            expected = np.fromfile(payload / "reference/skeleton_probabilities.f32", dtype="<f4").reshape(actual.shape)
            reconstruction = float(np.max(np.abs(actual - expected)))
            if not np.allclose(actual, expected, atol=1e-5, rtol=1e-5):
                raise ValueError(f"frozen seed 0 posterior reconstruction failed: {reconstruction}")
        path = output / f"embeddings_s{seed}.npy"
        with path.open("xb") as handle:
            np.save(handle, embeddings, allow_pickle=False)
        artifacts[path.name] = sha256_file(path)
    write_once_json(output / "receipt.json", {
        "plan_sha256": sha256_file(plan_path),
        "payload_receipt_sha256": sha256_file(receipt_path),
        "embedding_sha256": artifacts,
        "seed0_posterior_max_abs_difference": reconstruction,
        "torch": str(torch.__version__),
        "threads": threads,
        "elapsed_seconds": time.monotonic() - started,
        "protected_final_opened": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.plan, args.payload, args.out, args.threads)
