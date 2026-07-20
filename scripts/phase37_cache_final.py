#!/usr/bin/env python3
"""Cache the one authorized protected-final skeleton and video evaluation."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import CausalTCN
from har.domain_video import load_recording_features
from har.evaluate import load_model
from har.evidence import atomic_write_json, sha256_file
from har.protocol import FINAL_SUBJECTS, clean_protocol_contract
from har.train import get_device
from phase16_embed_updates import extract


def validate_freeze(path):
    freeze = json.loads(Path(path).read_text())
    if not (
        freeze.get("protected_final_authorized") is True
        and freeze.get("allowed_evaluations") == 1
        and freeze.get("evaluation_count") == 0
        and freeze.get("protected_final_opened") is False
    ):
        raise ValueError("Phase 37 freeze does not authorize final access")
    return freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-data", required=True)
    parser.add_argument("--endpoint-run", required=True)
    parser.add_argument("--temporal-run", required=True)
    parser.add_argument("--phase35-run", required=True)
    parser.add_argument("--video-cache", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    endpoint_data, endpoint_run, temporal_run, phase35_run, video_cache, out = map(
        Path,
        (
            args.endpoint_data,
            args.endpoint_run,
            args.temporal_run,
            args.phase35_run,
            args.video_cache,
            args.out,
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    freeze = validate_freeze(args.freeze)
    index = json.loads((endpoint_data / "sequence_index.json").read_text())
    expected_protocol = clean_protocol_contract(index)
    endpoint_config = json.loads((endpoint_run / "config.json").read_text())
    temporal_config = json.loads((temporal_run / "config.json").read_text())
    phase35_config = json.loads((phase35_run / "config.json").read_text())
    if endpoint_config.get("protocol") != expected_protocol:
        raise ValueError("final endpoint run is outside the frozen clean protocol")
    if temporal_config.get("protocol") != expected_protocol:
        raise ValueError("final temporal run is outside the frozen clean protocol")
    if phase35_config.get("checkpoint_role") != "calibration":
        raise ValueError("final fusion run was not calibration-checkpointed")
    recipe_hashes = freeze.get("recipe_artifact_sha256", {})
    required = (endpoint_run / "best.pt", temporal_run / "best.pt", phase35_run / "rgb.pt", phase35_run / "gate_best.pt")
    for path in required:
        if recipe_hashes.get(str(path.resolve())) != sha256_file(path):
            raise ValueError(f"frozen recipe does not bind {path}")
    video_config = json.loads((video_cache / "cache_config.json").read_text())
    if video_config.get("phase37_freeze_sha256") != sha256_file(Path(args.freeze)):
        raise ValueError("final video cache belongs to a different freeze")
    access_claim = Path(args.freeze).with_name(
        f"{Path(args.freeze).stem}_access_claim.json"
    )
    claim = json.loads(access_claim.read_text())
    if claim.get("phase37_freeze_sha256") != sha256_file(Path(args.freeze)):
        raise ValueError("protected-final access claim drifted")
    sequences = index["splits"]["val"]
    recordings = [row["recording"] for row in sequences]
    if set(recording[:3] for recording in recordings) != set(FINAL_SUBJECTS):
        raise ValueError("protected-final subject set drifted")
    if video_config.get("cached_recordings") != recordings:
        raise ValueError("final video cache recording order drifted")
    with np.load(endpoint_data / "val.npz", allow_pickle=False) as values:
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    device = get_device() if args.device == "auto" else torch.device(args.device)
    endpoint, classes, _ = load_model(endpoint_run, endpoint_data, device)
    embeddings = extract(endpoint, windows, device, batch_size=64)
    temporal = CausalTCN(
        num_classes=temporal_config["num_classes"],
        input_dim=temporal_config["input_dim"],
        hidden_dim=temporal_config["hidden_dim"],
        dropout=temporal_config["dropout"],
        dilations=temporal_config["dilations"],
