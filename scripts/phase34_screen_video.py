#!/usr/bin/env python3
"""Screen domain-pretrained causal video evidence on calibration subjects."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import phase23_video_probe as probe
from har.domain_video import domain_video_gate, load_cache
from har.evidence import atomic_write_json, capture_run_environment, sha256_file
from har.protocol import CALIBRATION_SUBJECTS
from har.stream_eval import load_family_map
from har.video_probe import context_summary


ARMS = ("ordered_cls", "history_shuffle", "domain_video")


def load_inputs(video_cache, local_rgb, embeddings):
    index = json.loads((embeddings / "sequence_index.json").read_text())
    cache_config = json.loads((video_cache / "cache_config.json").read_text())
    recordings = cache_config["cached_recordings"]
    source_sequences = [
        row for row in index["splits"]["train"] if row["recording"] in recordings
    ]
    sequences = probe.localize_sequences(source_sequences)
    with np.load(embeddings / "train.npz", allow_pickle=False) as values:
        all_labels = np.asarray(values["y"])
        all_boundaries = np.asarray(values["boundary"])
    labels = np.concatenate(
        [all_labels[row["start"] : row["stop"]] for row in source_sequences]
    )
    boundaries = np.concatenate(
        [all_boundaries[row["start"] : row["stop"]] for row in source_sequences]
    )
    update_times, baseline = {}, []
    for source in source_sequences:
        recording = source["recording"]
        with np.load(local_rgb / f"{recording}.npz", allow_pickle=False) as values:
            ends = np.asarray(values["ends"])
            times = np.asarray(values["update_rgb_times"])
            frame_cls = np.asarray(values["frame_cls"], dtype=np.float32)
        expected = source["stop"] - source["start"]
        if ends.shape != (expected,) or frame_cls.shape != (expected, 2, 768):
            raise ValueError(f"{recording}: ordered CLS baseline does not align")
        update_times[recording] = times
        baseline.append(frame_cls.reshape(expected, -1))
    candidate, validated = load_cache(video_cache, index, update_times)
    if validated != cache_config:
        raise ValueError("Phase 34 cache config changed while loading")
    return {
        "config": cache_config,
        "source_sequences": source_sequences,
        "sequences": sequences,
        "labels": labels,
        "boundaries": boundaries,
        "candidate": candidate,
        "baseline": np.concatenate(baseline),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-cache", required=True)
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    video_cache, local_rgb, embeddings, out = map(
        Path, (args.video_cache, args.local_rgb, args.embeddings, args.out)
    )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Phase 34 screen output must be empty")
    data = load_inputs(video_cache, local_rgb, embeddings)
    fit = probe.fit_indices(data["sequences"])
    calibration = probe.calibration_indices(data["sequences"])
    device = probe.get_device() if args.device == "auto" else torch.device(args.device)
    embedding_config = json.loads((embeddings / "embedding_config.json").read_text())
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((embeddings / "classes.json").read_text())
    family_of = load_family_map(source_data, classes[:-1])
    config = {
        "artifact_version": 1,
        "experiment": "phase34_domain_video_screen",
        "seed": args.seed,
        "arms": list(ARMS),
        "epochs": probe.EPOCHS,
        "fit_subjects": sorted({row["recording"][:3] for row in data["sequences"] if row["recording"][:3] not in CALIBRATION_SUBJECTS}),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects_opened": [],
        "protected_final_subjects_opened": [],
        "video_cache_sha256": sha256_file(video_cache / "cache_config.json"),
        "environment": capture_run_environment(),
    }
    atomic_write_json(out / "config.json", config)
    raw = {
        "ordered_cls": data["baseline"],
        "history_shuffle": data["candidate"],
        "domain_video": data["candidate"],
    }
    reports = {}
    for arm in ARMS:
        features = context_summary(
            raw[arm],
            data["sequences"],
            shuffle_history=arm == "history_shuffle",
        )
        predictions = probe.train_probe(
            features, data["labels"], data["boundaries"], fit, args.seed, device
        )
        metrics, per_recording = probe.evaluate_arm(
            data, predictions, calibration, source_data, family_of
        )
        report = {
            "artifact_version": 1,
            "arm": arm,
            "split": "train_subject_calibration",
            "metrics": [metrics],
            "per_recording": per_recording,
            "subject_f1_50": {
                subject: probe.subject_f1(per_recording, subject)
                for subject in sorted(CALIBRATION_SUBJECTS)
            },
            "history": predictions["history"],
        }
        atomic_write_json(out / f"{arm}_report.json", report)
        reports[arm] = report
    subjects = {
        subject: {
            "candidate": reports["domain_video"]["subject_f1_50"][subject],
            "ordered_cls": reports["ordered_cls"]["subject_f1_50"][subject],
        }
        for subject in sorted(CALIBRATION_SUBJECTS)
    }
    gate = domain_video_gate(
        reports["domain_video"]["metrics"][0],
        reports["ordered_cls"]["metrics"][0],
        reports["history_shuffle"]["metrics"][0],
        subjects,
    )
    gate.update(
        {
            "artifact_version": 1,
            "experiment": "phase34_domain_video_screen",
            "subject_f1_50": subjects,
            "selection_evaluation_authorized": gate["passed"],
            "fusion_authorized": gate["passed"],
        }
    )
    atomic_write_json(out / "gate.json", gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
