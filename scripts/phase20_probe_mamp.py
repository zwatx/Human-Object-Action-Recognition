#!/usr/bin/env python3
"""Deterministic frozen probe for random versus fit-only MAMP features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har.mamp import MAMPEncoder, mamp_model_contract
from har.protocol import protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, sha256_file
from har.train import get_device


ARTIFACT_VERSION = 1
NUM_CLASSES = 14


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    return {
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=np.arange(NUM_CLASSES),
                average="macro", zero_division=0,
            )
        ),
    }


def _extract(encoder, windows, batch_size, device) -> np.ndarray:
    encoder.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            tokens = encoder.encode_full(
                torch.from_numpy(windows[start : start + batch_size]).to(device)
            )
            parts.append(tokens.mean(dim=1).cpu().numpy())
    features = np.concatenate(parts).astype(np.float32, copy=False)
    if features.shape != (len(windows), 192) or not np.isfinite(features).all():
        raise ValueError("MAMP frozen features are invalid")
    return features


def _load_encoder(checkpoint, mean, std, device):
    encoder = MAMPEncoder(torch.as_tensor(mean), torch.as_tensor(std))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict(state, strict=True)
    return encoder.to(device)


def _fit_probe(features, labels, fit_indices, seed):
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, tol=1e-6,
            random_state=seed,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        probe.fit(features[fit_indices], labels[fit_indices])
    predictions = probe.predict(features).astype(np.int64, copy=False)
    if predictions.shape != labels.shape:
        raise ValueError("MAMP probe prediction alignment drifted")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    data, run, out = (Path(value).resolve() for value in (args.data, args.run, args.out))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("fresh MAMP probe output directory must be empty")
    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    required_files = [
        run / "initial.pt", run / "last.pt", run / "normalization.npz",
        run / "fit_indices.npy", run / "history.json", run / "train_state.pt",
        data / "train.npz", data / "sequence_index.json",
    ]
    if any(not path.is_file() for path in required_files):
        raise ValueError("MAMP probe source artifacts are incomplete")
    index = json.loads((data / "sequence_index.json").read_text())
    protocol = protocol_contract(index)
    partitions = protocol_partitions(index)
    if (
        config.get("protocol") != protocol
        or config.get("official_recipe") is not True
        or config.get("promotion_eligible") is not True
        or config.get("epochs") != 120
        or config.get("completed_epochs") != 120
        or config.get("checkpoint_selection_used") is not False
        or config.get("fit_only") is not True
        or config.get("protected_final_arrays_opened") is not False
        or config.get("final_split_cached") is not False
        or config.get("calibration_or_selection_rows_used_by_optimizer") is not False
        or config.get("model_contract") != mamp_model_contract()
    ):
        raise ValueError("MAMP pretraining run is not promotion eligible")
    provenance = config.get("provenance", {})
    expected_hashes = {
        "train_sha256": sha256_file(data / "train.npz"),
        "sequence_index_sha256": sha256_file(data / "sequence_index.json"),
        "fit_indices_sha256": sha256_file(run / "fit_indices.npy"),
        "normalization_sha256": sha256_file(run / "normalization.npz"),
    }
    fit_source_rows_sha256 = hashlib.sha256(
        np.ascontiguousarray(
            np.load(run / "fit_indices.npy", allow_pickle=False), dtype="<i8"
        ).tobytes()
    ).hexdigest()
    if provenance != {
        "source_data": str(data),
        **expected_hashes,
        "fit_source_rows_sha256": fit_source_rows_sha256,
    }:
        raise ValueError("MAMP pretraining provenance drifted")

    # The probe opens the development train artifact because it evaluates the
    # held-out P15/P16 rows. It still never opens the protected final val.npz.
    with np.load(data / "train.npz", allow_pickle=False) as values:
        windows = np.asarray(values["X"], dtype=np.float32)
        labels = np.asarray(values["y"], dtype=np.int64)
    expected_rows = int(index["splits"]["train"][-1]["stop"])
    if windows.shape != (expected_rows, 3, 45, 21) or labels.shape != (expected_rows,):
        raise ValueError("MAMP probe arrays drifted")
    fit_indices = np.load(run / "fit_indices.npy", allow_pickle=False)
    if not np.array_equal(fit_indices, partitions["fit"]["indices"]):
        raise ValueError("MAMP probe fit rows drifted")
    selection_indices = np.asarray(partitions["selection"]["indices"], dtype=np.int64)
    with np.load(run / "normalization.npz", allow_pickle=False) as values:
        mean, std = np.asarray(values["mean"]), np.asarray(values["std"])

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    predictions = {}
    for variant, checkpoint in (
        ("random", run / "initial.pt"), ("pretrained", run / "last.pt")
    ):
        encoder = _load_encoder(checkpoint, mean, std, device)
        features = _extract(encoder, windows, args.batch_size, device)
        predictions[variant] = _fit_probe(
            features, labels, fit_indices, int(config["seed"])
        )
        del encoder, features

    subject_ids = np.full(len(labels), "", dtype="<U3")
    for sequence in partitions["selection"]["sequences"]:
        subject_ids[int(sequence["start"]) : int(sequence["stop"])] = sequence["recording"][:3]
    prediction_path = out / "probe_predictions.npz"
    temporary = out / ".probe_predictions.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(ARTIFACT_VERSION),
            target_class_ids=labels,
            random_predicted_class_ids=predictions["random"],
            pretrained_predicted_class_ids=predictions["pretrained"],
            selection_subject_ids=subject_ids,
        )
    os.replace(temporary, prediction_path)

    variant_metrics = {}
    for variant in ("random", "pretrained"):
        current = predictions[variant]
        variant_metrics[variant] = {
            "fit": _metrics(labels[fit_indices], current[fit_indices]),
            "selection": _metrics(labels[selection_indices], current[selection_indices]),
            "per_subject_selection_accuracy": {
                subject: float(np.mean(current[subject_ids == subject] == labels[subject_ids == subject]))
                for subject in ("P15", "P16")
            },
        }
    deltas = {
        "selection_accuracy": (
            variant_metrics["pretrained"]["selection"]["accuracy"]
            - variant_metrics["random"]["selection"]["accuracy"]
        ),
        "selection_macro_f1": (
            variant_metrics["pretrained"]["selection"]["macro_f1"]
            - variant_metrics["random"]["selection"]["macro_f1"]
        ),
        "per_subject_selection_accuracy": {
            subject: (
                variant_metrics["pretrained"]["per_subject_selection_accuracy"][subject]
                - variant_metrics["random"]["per_subject_selection_accuracy"][subject]
            )
            for subject in ("P15", "P16")
        },
    }
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "protocol": protocol,
        "seed": int(config["seed"]),
        "variants": variant_metrics,
        "deltas": deltas,
        "pretraining": {
            "run": str(run),
            "official_recipe": True,
            "epochs": 120,
            "checkpoint_selection_used": False,
            "fit_only": True,
            "protected_final_arrays_opened": False,
            "final_split_cached": False,
            "config_sha256": sha256_file(config_path),
            "initial_checkpoint_sha256": sha256_file(run / "initial.pt"),
            "last_checkpoint_sha256": sha256_file(run / "last.pt"),
            "history_sha256": sha256_file(run / "history.json"),
            "train_state_sha256": sha256_file(run / "train_state.pt"),
            "model_contract": mamp_model_contract(),
        },
        "provenance": {
            "source_data": str(data),
            **expected_hashes,
        },
        "prediction_artifact": {
            "path": str(prediction_path.resolve()),
            "sha256": sha256_file(prediction_path),
        },
    }
    atomic_write_json(out / "probe_report.json", report)
    print(json.dumps({"deltas": deltas}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
