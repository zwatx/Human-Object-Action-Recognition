"""Prepare the registered Phase 16 endpoint-labeled InHARD dataset."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from har.causal_seg import UPDATE_STRIDE, WINDOW_FRAMES, endpoint_targets
from har.prepare_data import S_TRAIN, S_VAL, XSUBJECT_VAL
from har.stream_eval import inhard_timeline, inhard_windows, load_recording_positions


ARTIFACT_VERSION = 1
DEFAULT_SOURCE = "data/processed_xsubject"
DEFAULT_OUTPUT = "data/processed_xsubject_phase16"


def split_recordings():
    recordings = S_TRAIN + S_VAL
    return {
        "train": [rec for rec in recordings if rec[:3] not in XSUBJECT_VAL],
        "val": [rec for rec in recordings if rec[:3] in XSUBJECT_VAL],
    }


def recording_arrays(
    pos, gt, background_id, window=WINDOW_FRAMES, stride=UPDATE_STRIDE
):
    windows, ends = inhard_windows(pos, window, stride)
    labels, boundaries = endpoint_targets(gt, ends, background_id)
    return windows, ends, labels, boundaries


def build_split(
    split,
    recordings,
    dataframe,
    data_root,
    keep_indices,
    class_map,
    background_id,
    streams_dir,
    window=WINDOW_FRAMES,
    stride=UPDATE_STRIDE,
):
    all_windows = []
    all_labels = []
    all_boundaries = []
    metadata = []
    sequence_index = []
    cursor = 0
    for recording in recordings:
        path = next(Path(data_root).glob(f"**/Skeleton/{recording}.bvh"), None)
        if path is None:
            raise FileNotFoundError(f"missing registered recording: {recording}")
        pos, _, step, frame_time = load_recording_positions(path, keep_indices)
        if not len(pos):
            raise ValueError(f"empty registered recording: {recording}")
        gt, segments = inhard_timeline(
            dataframe[dataframe["File"] == recording], len(pos), step, class_map
        )
        windows, ends, labels, boundaries = recording_arrays(
            pos, gt, background_id, window, stride
        )
        start = cursor
        cursor += len(ends)
        stream_name = f"{recording}.npz"
        np.savez_compressed(
            streams_dir / stream_name,
            artifact_version=np.int64(ARTIFACT_VERSION),
            recording=recording,
            split=split,
            window=np.int64(window),
            stride=np.int64(stride),
            bvh_frame_time_seconds=np.float64(frame_time),
            bvh_decimation_step=np.int64(step),
            gt=gt,
            ends=ends,
        )
        sequence_index.append(
            {
                "recording": recording,
                "start": start,
                "stop": cursor,
                "stream": f"streams/{stream_name}",
                "frames": int(len(gt)),
                "updates": int(len(ends)),
                "segments": segments,
            }
        )
        all_windows.append(windows)
        all_labels.append(labels)
        all_boundaries.append(boundaries)
        metadata.extend(
            {
                "file": recording,
                "row": -1,
                "subject": recording[:3],
                "expert": False,
                "action": int(label),
                "end_frame": int(end),
                "duration": 0.0,
                "transition": bool(boundary),
            }
            for end, label, boundary in zip(ends, labels, boundaries)
        )
        print(
            f"  {recording}: frames={len(gt)} updates={len(ends)} "
            f"transitions={int(boundaries.sum())}"
        )
    return (
        np.concatenate(all_windows),
        np.concatenate(all_labels),
        np.concatenate(all_boundaries),
        metadata,
        sequence_index,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--data-root", default="data/InHARD")
    parser.add_argument("--out", default=DEFAULT_OUTPUT)
    parser.add_argument("--window", type=int, default=WINDOW_FRAMES)
    parser.add_argument("--stride", type=int, default=UPDATE_STRIDE)
    args = parser.parse_args()
    if args.window < 1 or args.stride < 1:
        parser.error("window and stride must be positive")

    source = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    streams_dir = out / "streams"
    streams_dir.mkdir(exist_ok=True)

    source_classes = json.loads((source / "classes.json").read_text())
    if any(row.get("label") == "background" for row in source_classes):
        raise ValueError("Phase 16 source must contain action classes only")
    background_id = len(source_classes)
    classes = source_classes + [
        {"id": background_id, "label": "background", "meta_num": -1}
    ]
    parents = json.loads((source / "parents.json").read_text())
    class_map = {
        int(row["meta_num"]): int(row["id"])
        for row in source_classes
    }
    csv_path = next(Path(args.data_root).glob("**/InHARD.csv"))
    dataframe = pd.read_csv(csv_path)

    index = {"artifact_version": ARTIFACT_VERSION, "splits": {}}
    for split, recordings in split_recordings().items():
        print(f"{split}: {len(recordings)} recordings")
        windows, labels, boundaries, metadata, sequences = build_split(
            split,
            recordings,
            dataframe,
            args.data_root,
            parents["keep_indices"],
            class_map,
            background_id,
            streams_dir,
            args.window,
            args.stride,
        )
        np.savez_compressed(
            out / f"{split}.npz",
            artifact_version=np.int64(ARTIFACT_VERSION),
            X=windows.astype(np.float32, copy=False),
            y=labels.astype(np.int64, copy=False),
            boundary=boundaries.astype(np.float32, copy=False),
        )
        (out / f"{split}_meta.json").write_text(json.dumps(metadata))
        index["splits"][split] = sequences
        print(
            f"{split}: X={windows.shape} background={(labels == background_id).mean():.3f} "
            f"boundary={boundaries.mean():.3f}"
        )

    (out / "classes.json").write_text(json.dumps(classes, indent=2))
    for name in ("parents.json", "verb_groups.json"):
        source_path = source / name
        if source_path.exists():
            shutil.copy(source_path, out / name)
    (out / "sequence_index.json").write_text(json.dumps(index, indent=2))
    config = {
        "artifact_version": ARTIFACT_VERSION,
        "dataset": "inhard",
        "split": "xsubject",
        "source": args.source,
        "data_root": args.data_root,
        "window": args.window,
        "stride": args.stride,
        "label_mode": "endpoint",
        "transition_target": "state_change_since_previous_update_frame0_for_first",
        "background_id": background_id,
    }
    (out / "phase16_config.json").write_text(json.dumps(config, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
