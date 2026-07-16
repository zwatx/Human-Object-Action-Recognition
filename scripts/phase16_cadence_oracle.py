"""Evaluate the frozen endpoint recognizer on denser causal update grids."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from har.causal_seg import WINDOW_FRAMES, endpoint_targets
from har.evaluate import load_model
from har.stream_eval import (
    inhard_timeline,
    inhard_windows,
    load_family_map,
    load_recording_positions,
)
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device


def probability_change_boundaries(probabilities):
    """Causal total-variation distance between adjacent class distributions."""

    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2:
        raise ValueError("class probabilities must have shape (N,C)")
    result = np.zeros(len(probabilities), dtype=np.float32)
    if len(result) > 1:
        result[1:] = 0.5 * np.abs(probabilities[1:] - probabilities[:-1]).sum(axis=1)
    return np.clip(result, 0.0, 1.0)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer(model, windows, device, batch_size):
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            probabilities.append(model(batch).softmax(1).cpu().numpy())
    return np.concatenate(probabilities).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.stride < 1 or args.batch_size < 1:
        raise ValueError("stride and batch size must be positive")

    data, run, out = Path(args.data), Path(args.run), Path(args.out)
    streams_dir = out / "streams"
    streams_dir.mkdir(parents=True, exist_ok=True)
    data_config = json.loads((data / "phase16_config.json").read_text())
    run_config = json.loads((run / "config.json").read_text())
    if (
        data_config.get("window") != WINDOW_FRAMES
        or data_config.get("label_mode") != "endpoint"
        or data_config.get("background_id") != 13
    ):
        raise ValueError("cadence oracle requires the registered Phase16 contract")
    if Path(run_config["data"]).resolve() != data.resolve():
        raise ValueError("endpoint checkpoint was trained on different data")
    if run_config.get("rgb_features") or run_config.get("skeleton_streams"):
        raise ValueError("cadence oracle requires the skeleton-only endpoint checkpoint")
    if run_config.get("seed") != 0:
        raise ValueError("cadence oracle is frozen to the seed-0 endpoint checkpoint")
    classes = json.loads((data / "classes.json").read_text())
    parents = json.loads((data / "parents.json").read_text())
    index = json.loads((data / "sequence_index.json").read_text())
    recordings = [row["recording"] for row in index["splits"]["val"]]
    source_classes = classes[:-1]
    background_id = len(source_classes)
    class_map = {int(row["meta_num"]): int(row["id"]) for row in source_classes}
    csv_path = next(Path(data_config["data_root"]).glob("**/InHARD.csv"))
    dataframe = pd.read_csv(csv_path)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    model, loaded_classes, _ = load_model(run, data, device)
    if loaded_classes != classes:
        raise ValueError("endpoint checkpoint class contract differs")
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("cadence oracle requires 13 actions plus final background")

    sequences = []
    class_sequences = []
    boundary_sequences = []
    boundary_targets = []
    labels = []
    cursor = 0
    for recording in recordings:
        path = next(Path(data_config["data_root"]).glob(f"**/Skeleton/{recording}.bvh"), None)
        if path is None:
            raise FileNotFoundError(f"missing recording: {recording}")
        positions, _, step, frame_time = load_recording_positions(path, parents["keep_indices"])
        gt, segments = inhard_timeline(
            dataframe[dataframe["File"] == recording], len(positions), step, class_map
        )
        windows, ends = inhard_windows(positions, WINDOW_FRAMES, args.stride)
        current_labels, current_boundaries = endpoint_targets(gt, ends, background_id)
        probabilities = infer(model, windows, device, args.batch_size)
        predicted_boundaries = probability_change_boundaries(probabilities)
        start, stop = cursor, cursor + len(ends)
        cursor = stop
        stream_name = f"{recording}.npz"
        np.savez_compressed(
            streams_dir / stream_name,
            artifact_version=np.int64(1),
            recording=recording,
            window=np.int64(WINDOW_FRAMES),
            stride=np.int64(args.stride),
            bvh_frame_time_seconds=np.float64(frame_time),
            bvh_decimation_step=np.int64(step),
            gt=gt,
            ends=ends,
        )
        sequences.append(
            {
                "recording": recording,
                "start": start,
                "stop": stop,
                "stream": f"streams/{stream_name}",
                "frames": int(len(gt)),
                "updates": int(len(ends)),
                "segments": segments,
            }
        )
        class_sequences.append(probabilities)
        boundary_sequences.append(predicted_boundaries)
        boundary_targets.append(current_boundaries)
        labels.append(current_labels)
        print(f"{recording}: {len(ends)} updates")

    flat_boundaries = np.concatenate(boundary_targets)
    family_of = load_family_map(data, source_classes)
    boundary_tolerance_updates = max(1, int(np.floor(15 / args.stride + 0.5)))
    metrics, per_recording = aggregate_stream_predictions(
        out,
        sequences,
        class_sequences,
        boundary_sequences,
        flat_boundaries,
        len(source_classes),
        family_of,
        background_id,
        update_stride=args.stride,
        boundary_tolerance_updates=boundary_tolerance_updates,
        boundary_tolerance_frames=15,
    )
    flat_classes = np.concatenate(class_sequences)
    flat_labels = np.concatenate(labels)
    lengths = [row["stop"] - row["start"] for row in sequences]
    prediction_path = out / "stream_predictions.npz"
    np.savez_compressed(
        prediction_path,
        artifact_version=np.int64(1),
        class_probabilities=flat_classes,
        boundary_probabilities=np.concatenate(boundary_sequences),
        target_class_ids=flat_labels,
        boundary_targets=flat_boundaries,
        sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
        sequence_stops=np.cumsum(lengths, dtype=np.int64),
        sequence_recordings=np.asarray(recordings, dtype="U"),
        background_id=np.int64(background_id),
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": args.data,
        "split": "xsubject",
        "model": "frozen_endpoint_cadence_oracle",
        "window": WINDOW_FRAMES,
        "stride": args.stride,
        "endpoint_only": True,
        "boundary_source": "causal adjacent total-variation distance",
        "source_checkpoint_sha256": sha256(run / "best.pt"),
        "decoder": {
            "sustain_updates": 2,
            "refractory_updates": 1,
            "boundary_threshold": 0.5,
            "boundary_tolerance_frames": 15,
            "boundary_tolerance_updates": boundary_tolerance_updates,
            "boundary_tolerance_nominal_seconds": boundary_tolerance_updates * args.stride / 30.0,
            "update_interval_nominal_seconds": args.stride / 30.0,
            "minimum_sustain_nominal_seconds": 2 * args.stride / 30.0,
            "initial_update_frame": args.stride,
        },
        "recordings": len(sequences),
        "prediction_artifact": {
            "artifact_version": 1,
            "path": prediction_path.name,
            "updates": len(flat_labels),
        },
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    path = out / "stream_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
