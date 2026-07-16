"""Audit frozen Phase 15 errors and Phase 16 action-duration coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from har.causal_seg import UPDATE_STRIDE
from har.prepare_data import S_TRAIN, S_VAL, XSUBJECT_VAL
from har.stream_eval import inhard_timeline, load_recording_positions


REPORTS = {
    "t1": [
        "outputs/phase15/t1_inhard_base/stream_report.json",
        "outputs/phase15/t1_inhard_base_s1/stream_report.json",
        "outputs/phase15/t1_inhard_base_s2/stream_report.json",
    ],
    "s1": [
        f"outputs/phase15/s1_inhard_t1_s15_live_fusion_s{seed}/stream_report.json"
        for seed in range(3)
    ],
}
ERROR_KEYS = (
    "bg_fp",
    "missed",
    "boundary",
    "interior_same_family",
    "interior_cross_family",
    "interior_ungrouped",
)


def tau_zero(report_path):
    report = json.loads(Path(report_path).read_text())
    for field, expected in (
        ("dataset", "inhard"),
        ("window", 60),
        ("stride", 15),
        ("recordings", 9),
    ):
        if report.get(field) != expected:
            raise ValueError(
                f"{report_path}: {field}={report.get(field)!r}, expected {expected!r}"
            )
    rows = [row for row in report["metrics"] if row["threshold"] == 0.0]
    if len(rows) != 1:
        raise ValueError(f"{report_path}: expected exactly one tau-zero row")
    return rows[0]


def error_audit(root):
    audit = {}
    for name, relative_paths in REPORTS.items():
        rows = [tau_zero(root / path) for path in relative_paths]
        seeds = []
        summed = {key: 0 for key in ("frames", "wrong", *ERROR_KEYS)}
        for seed, row in enumerate(rows):
            decomposition = row["error_decomposition"]
            if sum(decomposition[key] for key in ERROR_KEYS) != decomposition["wrong"]:
                raise ValueError(f"{name} seed {seed}: error categories do not sum")
            for key in summed:
                summed[key] += int(decomposition[key])
            seeds.append(
                {
                    "seed": seed,
                    "frame_accuracy": row["frame_accuracy"],
                    "frame_macro_f1": row["frame_macro_f1"],
                    "f1_50": row["f1_50"],
                    "edit_score": row["edit_score"],
                    "error_decomposition": decomposition,
                    "error_shares": {
                        key: decomposition[key] / decomposition["wrong"]
                        for key in ERROR_KEYS
                    },
                }
            )
        audit[name] = {
            "seeds": seeds,
            "summed_error_decomposition": summed,
            "summed_error_shares": {
                key: summed[key] / summed["wrong"] for key in ERROR_KEYS
            },
        }
    return audit


def duration_audit(data_root, source):
    source = Path(source)
    parents = json.loads((source / "parents.json").read_text())
    classes = json.loads((source / "classes.json").read_text())
    class_map = {int(row["meta_num"]): int(row["id"]) for row in classes}
    dataframe = pd.read_csv(next(Path(data_root).glob("**/InHARD.csv")))
    recordings = S_TRAIN + S_VAL
    splits = {
        "train": [rec for rec in recordings if rec[:3] not in XSUBJECT_VAL],
        "val": [rec for rec in recordings if rec[:3] in XSUBJECT_VAL],
    }
    output = {}
    for split, split_recordings in splits.items():
        durations = []
        no_update = []
        total_updates = 0
        for recording in split_recordings:
            path = next(Path(data_root).glob(f"**/Skeleton/{recording}.bvh"), None)
            if path is None:
                raise FileNotFoundError(f"missing registered recording: {recording}")
            pos, _, step, _ = load_recording_positions(path, parents["keep_indices"])
            gt, segments = inhard_timeline(
                dataframe[dataframe["File"] == recording], len(pos), step, class_map
            )
            ends = np.arange(UPDATE_STRIDE, len(gt), UPDATE_STRIDE)
            total_updates += len(ends)
            for segment in segments:
                duration = segment["duration_frames"] / 30.0
                durations.append(duration)
                if not np.any((ends >= segment["start"]) & (ends <= segment["end"])):
                    no_update.append(
                        {
                            "recording": recording,
                            "class_id": segment["class_id"],
                            "label": segment["label"],
                            "start": segment["start"],
                            "end": segment["end"],
                            "duration_seconds": duration,
                        }
                    )
        values = np.asarray(durations, dtype=np.float64)
        output[split] = {
            "recordings": len(split_recordings),
            "updates": total_updates,
            "actions": len(values),
            "duration_seconds": {
                "min": float(values.min()),
                "p10": float(np.quantile(values, 0.10)),
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.90)),
                "max": float(values.max()),
            },
            "duration_buckets": {
                "lt_1s": int((values < 1.0).sum()),
                "1_to_2s": int(((values >= 1.0) & (values < 2.0)).sum()),
                "2_to_4s": int(((values >= 2.0) & (values < 4.0)).sum()),
                "ge_4s": int((values >= 4.0).sum()),
            },
            "actions_without_stride15_update": no_update,
            "actions_without_stride15_update_count": len(no_update),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", default="data/InHARD")
    parser.add_argument("--source", default="data/processed_xsubject")
    parser.add_argument("--out", default="outputs/phase16/audit.json")
    args = parser.parse_args()
    root = Path(args.root)
    output = {
        "phase": 16,
        "protocol": {
            "dataset": "inhard",
            "split": "xsubject",
            "update_stride": UPDATE_STRIDE,
            "error_source": "frozen_phase15_tau0_stream_reports",
        },
        "errors": error_audit(root),
        "durations": duration_audit(args.data_root, args.source),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
