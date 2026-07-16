#!/usr/bin/env python3
"""Run a tiny CPU prepare-to-train-to-evaluate pipeline without private data."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from har import evaluate, train
from har.evidence import (
    atomic_write_json,
    capture_run_environment,
    sha256_file,
    validate_receipt,
    write_once_json,
    write_receipt_once,
)


def prepare_synthetic_data(data: Path) -> None:
    """Create the smallest real on-disk dataset accepted by the core pipeline."""

    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train_x = rng.normal(size=(8, 3, 20, 5)).astype(np.float32)
    val_x = rng.normal(size=(4, 3, 20, 5)).astype(np.float32)
    train_y = np.asarray([0, 1] * 4, dtype=np.int64)
    val_y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    np.savez(data / "train.npz", X=train_x, y=train_y)
    np.savez(data / "val.npz", X=val_x, y=val_y)
    atomic_write_json(
        data / "parents.json",
        {"parents": [-1, 0, 1, 2, 3], "center": 0},
    )
    atomic_write_json(
        data / "classes.json",
        [
            {"id": 0, "label": "synthetic action a"},
            {"id": 1, "label": "synthetic action b"},
        ],
    )
    atomic_write_json(
        data / "val_meta.json",
        [
            {"expert": True, "action": "synthetic action a"},
            {"expert": False, "action": "synthetic action b"},
            {"expert": True, "action": "synthetic action a"},
            {"expert": False, "action": "synthetic action b"},
        ],
    )


def run_smoke(root: Path) -> dict[str, object]:
    data = root / "data"
    run = root / "run"
    prepare_synthetic_data(data)
    run.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run / "environment.json", capture_run_environment())
    write_once_json(
        run / "claim.json",
        {
            "artifact_version": 1,
            "status": "claimed",
            "scope": "synthetic_cpu_prepare_train_evaluate",
            "selection_inference_count": 1,
        },
    )
    cpu = torch.device("cpu")
    with patch.object(
        sys,
        "argv",
        [
            "har.train",
            "--data",
            str(data),
            "--out",
            str(run),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--seed",
            "7",
        ],
    ), patch("har.train.get_device", return_value=cpu):
        train.main()
    with patch.object(
        sys,
        "argv",
        [
            "har.evaluate",
            "--data",
            str(data),
            "--run",
            str(run),
            "--quick",
        ],
    ), patch("har.evaluate.get_device", return_value=cpu):
        evaluate.main()
    artifacts = [
        run / "environment.json",
        run / "config.json",
        run / "history.json",
        run / "best.pt",
        run / "last.pt",
        run / "report.json",
        run / "val_preds.npz",
    ]
    receipt = write_receipt_once(
        run / "receipt.json",
        root,
        artifacts,
        details={
            "scope": "synthetic_cpu_prepare_train_evaluate",
            "selection_inference_count": 1,
            "claim_sha256": sha256_file(run / "claim.json"),
        },
    )
    validate_receipt(root, receipt)
    history = json.loads((run / "history.json").read_text())
    report = json.loads((run / "report.json").read_text())
    if len(history) != 1 or not 0.0 <= report["val_accuracy"] <= 1.0:
        raise ValueError("synthetic pipeline produced an invalid training or evaluation result")
    return {
        "epochs": len(history),
        "val_accuracy": report["val_accuracy"],
        "macro_f1": report["macro_f1"],
        "receipt_artifacts": len(receipt["artifacts"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="keep smoke artifacts at this path")
    args = parser.parse_args()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if args.out:
            root = Path(args.out).resolve()
            root.mkdir(parents=True, exist_ok=True)
            result = run_smoke(root)
        else:
            with tempfile.TemporaryDirectory() as temporary:
                result = run_smoke(Path(temporary))
        print(json.dumps(result, indent=2))
        print("PASS: synthetic CPU prepare -> train -> evaluate")
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    main()
