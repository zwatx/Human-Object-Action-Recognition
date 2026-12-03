#!/usr/bin/env python3
"""Run the Phase 38 four-class frozen localized-RGB feature probe."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from har.evidence import atomic_write_json, sha256_file
from har.local_rgb_expert import input_hashes, load_local_rgb_dataset
from har.target_probe import (
    ARTIFACT_VERSION,
    TARGET_CLASS_IDS,
    run_target_probe,
    target_probe_rows,
)


def _write_predictions(
    path: Path,
    predictions: dict[str, np.ndarray],
    *,
    calibration_indices: np.ndarray,
    labels: np.ndarray,
    recordings: np.ndarray,
) -> None:
    calibration_indices = np.asarray(calibration_indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    recordings = np.asarray(recordings, dtype="U16")
    if (
        calibration_indices.ndim != 1
        or labels.shape != calibration_indices.shape
        or recordings.shape != calibration_indices.shape
        or any(
            np.asarray(values).shape != calibration_indices.shape
            for values in predictions.values()
        )
    ):
        raise ValueError("target-probe prediction artifact arrays do not align")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                artifact_version=np.int64(ARTIFACT_VERSION),
                calibration_indices=calibration_indices,
                labels=labels,
                recordings=recordings,
                target_class_ids=np.asarray(TARGET_CLASS_IDS, dtype=np.int64),
                **predictions,
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--embeddings", default="data/phase18_embeddings_dev_s0")
    parser.add_argument("--out", default="docs/phase38_target_probe_manifest.json")
    parser.add_argument("--predictions", default="docs/phase38_target_probe_predictions.npz")
    args = parser.parse_args()

    local_rgb = Path(args.local_rgb).resolve()
    embeddings = Path(args.embeddings).resolve()
    output = Path(args.out).resolve()
    prediction_path = Path(args.predictions).resolve()
    dataset = load_local_rgb_dataset(local_rgb, embeddings)
    report, predictions = run_target_probe(dataset)
    rows = target_probe_rows(dataset)
    _write_predictions(
        prediction_path,
        predictions,
        calibration_indices=rows.calibration,
        labels=dataset.labels[rows.calibration],
        recordings=rows.recordings[rows.calibration],
    )
    report["input_sha256"] = input_hashes(local_rgb, embeddings)
    report["prediction_artifact"] = {
        "path": prediction_path.as_posix(),
        "sha256": sha256_file(prediction_path),
        "format": "npz_allow_pickle_false",
    }
    atomic_write_json(output, report)
    print(
        f"{report['gate']['decision']}: ordered={report['gate']['ordered_target_macro_f1']:.4f} "
        f"control={report['gate']['strongest_control_target_macro_f1']:.4f} "
        f"({report['gate']['strongest_supported_control']})"
    )


if __name__ == "__main__":
    main()
