#!/usr/bin/env python3
"""Run the fit/calibration-only Phase 23 video representation screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from har.evidence import (
    atomic_write_json,
    capture_run_environment,
    sha256_file,
    write_once_json,
    write_receipt_once,
)
from har.protocol import CALIBRATION_SUBJECTS, FINAL_SUBJECTS, SELECTION_SUBJECTS
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device
from har.video_probe import context_summary, feasibility_gate


ARMS = ("ordered_cls", "history_shuffle", "r3d18_fullscene")
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


class LinearVideoProbe(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.classifier = torch.nn.Linear(input_dim, num_classes)
        self.boundary = torch.nn.Linear(input_dim, 1)

    def forward(self, features):
        return self.classifier(features), self.boundary(features).squeeze(1)


def localize_sequences(sequences):
    localized, cursor = [], 0
    for sequence in sequences:
        length = int(sequence["stop"]) - int(sequence["start"])
        localized.append({**sequence, "start": cursor, "stop": cursor + length})
        cursor += length
    return localized


def load_inputs(video_cache, local_rgb, embeddings):
    cache_config = json.loads((video_cache / "cache_config.json").read_text())
    recordings = cache_config.get("cached_recordings", [])
    if (
        cache_config.get("selection_media_opened") is not False
        or cache_config.get("protected_final_media_opened") is not False
        or not recordings
    ):
        raise ValueError("video cache violates the fit/calibration-only contract")
    forbidden = SELECTION_SUBJECTS | FINAL_SUBJECTS
    if any(recording[:3] in forbidden for recording in recordings):
        raise ValueError("video cache includes selection or protected-final subjects")
    index = json.loads((embeddings / "sequence_index.json").read_text())
    source_sequences = [
        row for row in index["splits"]["train"] if row["recording"] in recordings
    ]
    if [row["recording"] for row in source_sequences] != recordings:
        raise ValueError("video cache recording order drifted")
    sequences = localize_sequences(source_sequences)
    with np.load(embeddings / "train.npz", allow_pickle=False) as values:
        all_labels = np.asarray(values["y"])
        all_boundaries = np.asarray(values["boundary"])
    labels = np.concatenate(
        [all_labels[int(row["start"]):int(row["stop"])] for row in source_sequences]
    )
    boundaries = np.concatenate(
        [all_boundaries[int(row["start"]):int(row["stop"])] for row in source_sequences]
    )
    candidate, baseline = [], []
    for source, sequence in zip(source_sequences, sequences):
        recording = source["recording"]
        cache_path = video_cache / f"{recording}.npz"
        baseline_path = local_rgb / f"{recording}.npz"
        metadata = json.loads((video_cache / f"{recording}.json").read_text())
        if (
            metadata.get("recording") != recording
            or metadata.get("role") not in {"fit", "calibration"}
            or sha256_file(cache_path) != metadata.get("artifact_sha256")
            or sha256_file(baseline_path)
            != metadata.get("source_phase21_artifact_sha256")
        ):
            raise ValueError(f"{recording}: video cache provenance drifted")
        with np.load(cache_path, allow_pickle=False) as values:
            ends = np.asarray(values["ends"])
            update_times = np.asarray(values["update_rgb_times"])
            frame_upper_bounds = np.asarray(values["frame_time_upper_bounds"])
            features = np.asarray(values["features"], dtype=np.float32)
            available = np.asarray(values["available"])
        with np.load(baseline_path, allow_pickle=False) as values:
            baseline_ends = np.asarray(values["ends"])
            baseline_times = np.asarray(values["update_rgb_times"])
            frame_cls = np.asarray(values["frame_cls"], dtype=np.float32)
        expected = sequence["stop"] - sequence["start"]
        if (
            features.shape != (expected, 512)
            or frame_cls.shape != (expected, 2, 768)
            or frame_upper_bounds.shape != (expected, 8)
            or not available.all()
            or not np.array_equal(ends, baseline_ends)
            or not np.array_equal(update_times, baseline_times)
            or np.any(frame_upper_bounds > update_times[:, None] + 1e-9)
        ):
            raise ValueError(f"{recording}: video probe artifacts do not align")
        candidate.append(features)
        baseline.append(frame_cls.reshape(expected, -1))
    return {
        "config": cache_config,
        "source_sequences": source_sequences,
        "sequences": sequences,
        "labels": labels,
        "boundaries": boundaries,
        "candidate": np.concatenate(candidate),
        "baseline": np.concatenate(baseline),
    }


def fit_indices(sequences):
    return np.concatenate(
        [
            np.arange(row["start"], row["stop"])
            for row in sequences
            if row["recording"][:3] not in CALIBRATION_SUBJECTS
        ]
    )


def calibration_indices(sequences):
    return np.concatenate(
        [
            np.arange(row["start"], row["stop"])
            for row in sequences
            if row["recording"][:3] in CALIBRATION_SUBJECTS
        ]
    )


def normalize(features, fit):
    mean = features[fit].mean(0, dtype=np.float64).astype(np.float32)
    std = features[fit].std(0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return ((features - mean) / std).astype(np.float32), mean, std


def train_probe(features, labels, boundaries, fit, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    normalized, mean, std = normalize(features, fit)
    positive = float(boundaries[fit].sum())
    boundary_weight = (len(fit) - positive) / positive
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(normalized[fit]),
            torch.from_numpy(labels[fit]),
            torch.from_numpy(boundaries[fit]),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    model = LinearVideoProbe(normalized.shape[1], 14).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    for epoch in range(EPOCHS):
        model.train()
        total = rows = 0
        for x, y, boundary in loader:
            x, y, boundary = x.to(device), y.to(device), boundary.to(device)
            optimizer.zero_grad()
            logits, boundary_logits = model(x)
            loss = F.cross_entropy(logits, y) + F.binary_cross_entropy_with_logits(
                boundary_logits,
                boundary,
                pos_weight=torch.as_tensor(boundary_weight, device=device),
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(y)
            rows += len(y)
        history.append({"epoch": epoch, "fit_loss": total / rows})
    model.eval()
    with torch.no_grad():
        all_features = torch.from_numpy(normalized).to(device)
        class_logits, boundary_logits = model(all_features)
    return {
        "class_probabilities": class_logits.softmax(1).cpu().numpy(),
        "boundary_probabilities": boundary_logits.sigmoid().cpu().numpy(),
        "history": history,
        "mean": mean,
        "std": std,
    }


def subject_f1(per_recording, subject):
    counts = [0, 0, 0]
    for row in per_recording:
        if row["recording"][:3] != subject:
            continue
        current = row["f1_counts"]["50"]
        counts[0] += current["tp"]
        counts[1] += current["fp"]
        counts[2] += current["fn"]
    denominator = 2 * counts[0] + counts[1] + counts[2]
    return 2 * counts[0] / denominator if denominator else 0.0


def evaluate_arm(data, predictions, calibration, source_data, family_of):
    source_sequences = [
        row
        for row in data["sequences"]
        if row["recording"][:3] in CALIBRATION_SUBJECTS
    ]
    sequences = localize_sequences(source_sequences)
    classes = [
        predictions["class_probabilities"][row["start"]:row["stop"]]
        for row in source_sequences
    ]
    boundaries = [
        predictions["boundary_probabilities"][row["start"]:row["stop"]]
        for row in source_sequences
    ]
    targets = data["boundaries"][calibration]
    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        classes,
        boundaries,
        targets,
        13,
        family_of,
        13,
    )
    return metrics, per_recording


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-cache", default="data/phase23_r3d18_fullscene")
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--embeddings", default="data/phase18_embeddings_dev_s0")
    parser.add_argument("--out", default="outputs/phase23/screen_s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    video_cache, local_rgb, embeddings, out = map(
        Path, (args.video_cache, args.local_rgb, args.embeddings, args.out)
    )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("video screen output must be empty")
    data = load_inputs(video_cache, local_rgb, embeddings)
    fit = fit_indices(data["sequences"])
    calibration = calibration_indices(data["sequences"])
    fit_subjects = sorted(
        {
            row["recording"][:3]
            for row in data["sequences"]
            if row["recording"][:3] not in CALIBRATION_SUBJECTS
        }
    )
    if not fit_subjects or {
        row["recording"][:3]
        for row in data["sequences"]
        if row["recording"][:3] in CALIBRATION_SUBJECTS
    } != set(CALIBRATION_SUBJECTS):
        raise ValueError("screen requires fit recordings and both calibration subjects")
    device = get_device() if args.device == "auto" else torch.device(args.device)
    embedding_config = json.loads((embeddings / "embedding_config.json").read_text())
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((embeddings / "classes.json").read_text())
    family_of = load_family_map(source_data, classes[:-1])
    config = {
        "artifact_version": 1,
        "experiment": "phase23_video_representation_screen",
        "seed": args.seed,
        "arms": list(ARMS),
        "epochs": EPOCHS,
        "probe": "fit_only_linear_probe_over_fixed_13_update_summary",
        "fit_subjects": fit_subjects,
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects_opened": [],
        "protected_final_subjects_opened": [],
        "causal_extraction_contract": data["config"]["causal_extraction_contract"],
        "environment": capture_run_environment(),
    }
    config_path = out / "config.json"
    atomic_write_json(config_path, config)
    claim_path = out / "screen_claim.json"
    write_once_json(
        claim_path,
        {
            "artifact_version": 1,
            "status": "claimed",
            "config_sha256": sha256_file(config_path),
            "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            "selection_subjects_opened": [],
            "protected_final_subjects_opened": [],
        },
    )
    raw = {
        "ordered_cls": data["baseline"],
        "history_shuffle": data["baseline"],
        "r3d18_fullscene": data["candidate"],
    }
    reports = {}
    artifacts = [config_path, claim_path]
    for arm in ARMS:
        features = context_summary(
            raw[arm],
            data["sequences"],
            shuffle_history=arm == "history_shuffle",
        )
        predictions = train_probe(
            features, data["labels"], data["boundaries"], fit, args.seed, device
        )
        metrics, per_recording = evaluate_arm(
            data, predictions, calibration, source_data, family_of
        )
        report = {
            "artifact_version": 1,
            "arm": arm,
            "split": "train_subject_calibration",
            "fit_subjects": fit_subjects,
            "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            "selection_subjects_opened": [],
            "protected_final_subjects_opened": [],
            "metrics": [metrics],
            "per_recording": per_recording,
            "subject_f1_50": {
                subject: subject_f1(per_recording, subject)
                for subject in sorted(CALIBRATION_SUBJECTS)
            },
            "history": predictions["history"],
        }
        report_path = out / f"{arm}_report.json"
        atomic_write_json(report_path, report)
        prediction_path = out / f"{arm}_predictions.npz"
        with prediction_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                artifact_version=np.int64(1),
                class_probabilities=predictions["class_probabilities"][calibration],
                boundary_probabilities=predictions["boundary_probabilities"][calibration],
                target_class_ids=data["labels"][calibration],
                boundary_targets=data["boundaries"][calibration],
            )
        artifacts.extend((report_path, prediction_path))
        reports[arm] = report
        print(
            f"{arm}: macro={metrics['frame_macro_f1']:.4f} "
            f"f1@50={metrics['f1_50']:.4f}",
            flush=True,
        )
    candidate_metrics = {
        **reports["r3d18_fullscene"]["metrics"][0],
        "causal_extraction_contract": config["causal_extraction_contract"],
    }
    subjects = {
        subject: {
            "candidate": reports["r3d18_fullscene"]["subject_f1_50"][subject],
            "ordered_cls": reports["ordered_cls"]["subject_f1_50"][subject],
        }
        for subject in sorted(CALIBRATION_SUBJECTS)
    }
    gate = feasibility_gate(
        candidate_metrics,
        reports["ordered_cls"]["metrics"][0],
        reports["history_shuffle"]["metrics"][0],
        subjects,
    )
    gate.update(
        {
            "artifact_version": 1,
            "experiment": "phase23_video_representation_screen",
            "candidate": "r3d18_fullscene",
            "subject_f1_50": subjects,
            "selection_evaluation_authorized": gate["passed"],
            "fusion_authorized": False,
        }
    )
    gate_path = out / "gate.json"
    atomic_write_json(gate_path, gate)
    artifacts.append(gate_path)
    write_receipt_once(
        out / "screen_receipt.json",
        Path.cwd(),
        artifacts,
        details={
            "experiment": "phase23_video_representation_screen",
            "selection_subjects_opened": [],
            "protected_final_subjects_opened": [],
            "decision": gate["decision"],
        },
    )
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
