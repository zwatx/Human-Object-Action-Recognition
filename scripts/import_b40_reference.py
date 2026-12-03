"""Re-evaluate returned stride-15 checkpoints on the calibration subjects."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from har.evaluate import load_model
from har.train import resolve_device
from har.stream_eval import prediction_timeline
from phase16_eval_tcn import campaign_metric_summary, target_class_metrics


SEEDS = (0, 1, 2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(command: list[str], repo: Path) -> None:
    environment = os.environ.copy()
    python_path = [str(repo / "src"), str(repo / "scripts")]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    subprocess.run(command, cwd=repo, env=environment, check=True)


def prepare_run(source: Path, data: Path, work: Path, seed: int) -> tuple[Path, Path]:
    source_seed = source / f"s{seed}"
    endpoint_source = source_seed / "endpoint"
    temporal_source = source_seed / "temporal"
    for required in (
        endpoint_source / "best.pt",
        endpoint_source / "config.json",
        temporal_source / "best.pt",
        temporal_source / "config.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"returned checkpoint artifact is missing: {required}")

    endpoint = work / f"seed{seed}" / "endpoint"
    temporal = work / f"seed{seed}" / "temporal"
    endpoint.mkdir(parents=True, exist_ok=True)
    temporal.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(endpoint_source / "best.pt", endpoint / "best.pt")
    shutil.copyfile(temporal_source / "best.pt", temporal / "best.pt")

    endpoint_config = json.loads((endpoint_source / "config.json").read_text())
    endpoint_config["data"] = str(data)
    endpoint_config["parents_json"] = str(data / "parents.json")
    endpoint_config["out"] = str(endpoint)
    write_json(endpoint / "config.json", endpoint_config)

    temporal_config = json.loads((temporal_source / "config.json").read_text())
    temporal_config["data"] = str(work / f"seed{seed}" / "embeddings")
    write_json(temporal / "config.json", temporal_config)
    return endpoint, temporal


def import_selection_report(source: Path, data: Path, seed: int) -> dict:
    """Convert the already-returned P15/P16 evidence without rerunning inference."""

    selection = source / f"s{seed}" / "selection"
    report_path = selection / "stream_report.json"
    predictions_path = selection / "stream_predictions.npz"
    report = json.loads(report_path.read_text())
    metrics = report["metrics"][0]
    background_id = 13
    labels_by_subject: dict[str, list[np.ndarray]] = {}
    predictions_by_subject: dict[str, list[np.ndarray]] = {}
    frame_labels = []
    frame_predictions = []
    with np.load(predictions_path, allow_pickle=False) as values:
        recordings = np.asarray(values["sequence_recordings"])
        starts = np.asarray(values["sequence_starts"])
        stops = np.asarray(values["sequence_stops"])
        decoded = np.asarray(values["decoded_class_ids"])
        for recording, start, stop in zip(recordings, starts, stops, strict=True):
            recording = str(recording)
            with np.load(data / "streams" / f"{recording}.npz", allow_pickle=False) as stream:
                gt = np.asarray(stream["gt"])
                ends = np.asarray(stream["ends"])
            sequence_decoded = decoded[int(start) : int(stop)]
            deployed = prediction_timeline(
                len(gt),
                ends,
                np.where(sequence_decoded == background_id, -1, sequence_decoded),
            )
            comparable_labels = np.where(gt < 0, background_id, gt)
            comparable_predictions = np.where(deployed < 0, background_id, deployed)
            subject = recording[:3]
            labels_by_subject.setdefault(subject, []).append(comparable_labels)
            predictions_by_subject.setdefault(subject, []).append(comparable_predictions)
            frame_labels.append(comparable_labels)
            frame_predictions.append(comparable_predictions)
    if set(labels_by_subject) != {"P15", "P16"}:
        raise ValueError(f"seed {seed} returned selection evidence has the wrong subjects")
    target_metrics = target_class_metrics(
        np.concatenate(frame_labels), np.concatenate(frame_predictions), (2, 3, 8, 9)
    )
    by_subject = {
        subject: {
            "target_macro_f1": target_class_metrics(
                np.concatenate(labels_by_subject[subject]),
                np.concatenate(predictions_by_subject[subject]),
                (2, 3, 8, 9),
            )["macro_f1"]
        }
        for subject in sorted(labels_by_subject)
    }
    return {
        "artifact_version": 1,
        "evaluation_role": "imported_previous_selection",
        "split": "imported_selection",
        "seed": seed,
        "protected_final_opened": True,
        "subjects": ["P15", "P16"],
        "target_class_ids": [2, 3, 8, 9],
        "metrics": campaign_metric_summary(metrics, target_metrics, by_subject),
        "imported_evidence": {
            "stream_report_sha256": sha256(report_path),
            "stream_predictions_sha256": sha256(predictions_path),
        },
    }


def cache_calibration_embeddings(
    data: Path, endpoint: Path, embeddings: Path, device_name: str, batch_size: int
) -> None:
    """Cache only the P13/P14 slices needed for baseline calibration scoring."""

    index = json.loads((data / "sequence_index.json").read_text())
    selected = [
        row
        for row in index["splits"]["train"]
        if str(row["recording"])[:3] in {"P13", "P14"}
    ]
    if {str(row["recording"])[:3] for row in selected} != {"P13", "P14"}:
        raise ValueError("stride-15 data is missing calibration subjects")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        windows = np.asarray(values["X"])
        labels = np.asarray(values["y"])
        boundaries = np.asarray(values["boundary"])
    selected_windows = np.concatenate(
        [windows[int(row["start"]) : int(row["stop"])] for row in selected]
    )
    device = resolve_device(device_name)
    model, classes, run_config = load_model(endpoint, data, device)
    parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(selected_windows), batch_size):
            batch = torch.from_numpy(selected_windows[start : start + batch_size]).to(device)
            parts.append(model.extract_features(batch).cpu().numpy())
    selected_embeddings = np.concatenate(parts).astype(np.float32, copy=False)
    all_embeddings = np.zeros((len(labels), selected_embeddings.shape[1]), dtype=np.float32)
    cursor = 0
    for row in selected:
        start, stop = int(row["start"]), int(row["stop"])
        count = stop - start
        all_embeddings[start:stop] = selected_embeddings[cursor : cursor + count]
        cursor += count
    if cursor != len(selected_embeddings):
        raise ValueError("calibration embedding slices did not align")
    embeddings.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        embeddings / "train.npz",
        artifact_version=np.int64(1),
        embeddings=all_embeddings,
        y=labels.astype(np.int64, copy=False),
        boundary=boundaries.astype(np.float32, copy=False),
    )
    shutil.copyfile(data / "classes.json", embeddings / "classes.json")
    shutil.copyfile(data / "sequence_index.json", embeddings / "sequence_index.json")
    write_json(
        embeddings / "embedding_config.json",
        {
            "artifact_version": 1,
            "source_data": str(data),
            "source_run": str(endpoint),
            "source_checkpoint": str(endpoint / "best.pt"),
            "source_checkpoint_sha256": sha256(endpoint / "best.pt"),
            "source_config_sha256": sha256(endpoint / "config.json"),
            "source_model_parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "spatial_operator": run_config.get("spatial_operator", "stgcn"),
            "encoder": "STGCN.extract_features",
            "encoder_frozen": True,
            "embedding_dim": selected_embeddings.shape[1],
            "window": 45,
            "stride": 15,
            "protocol": run_config["protocol"],
            "final_split_cached": False,
            "calibration_slices_only": True,
            "sequence_index_sha256": sha256(data / "sequence_index.json"),
        },
    )
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    source = Path(args.source).resolve()
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    work = out / "work"
    reference = out / "reference"
    if not (data / "sequence_index.json").is_file():
        raise FileNotFoundError(f"stride-15 data is incomplete: {data}")

    provenance = {
        "artifact_version": 1,
        "kind": "imported_stride15_calibration_reference",
        "source": str(source),
        "data_sequence_index_sha256": sha256(data / "sequence_index.json"),
        "seeds": [],
    }
    for seed in SEEDS:
        endpoint, temporal = prepare_run(source, data, work, seed)
        seed_root = work / f"seed{seed}"
        embeddings = seed_root / "embeddings"
        evaluation = seed_root / "calibration"
        metrics = evaluation / "campaign_metrics.json"
        if not (embeddings / "embedding_config.json").is_file():
            cache_calibration_embeddings(
                data, endpoint, embeddings, args.device, args.batch_size
            )
        if not metrics.is_file():
            run(
                [
                    sys.executable,
                    "scripts/phase16_eval_tcn.py",
                    "--data",
                    str(embeddings),
                    "--run",
                    str(temporal),
                    "--out",
                    str(evaluation),
                    "--split",
                    "calibration",
                    "--seed",
                    str(seed),
                    "--campaign-metrics-out",
                    str(metrics),
                    "--device",
                    args.device,
                ],
                repo,
            )
        report = json.loads(metrics.read_text())
        if (
            report.get("evaluation_role") != "calibration"
            or report.get("seed") != seed
            or report.get("subjects") != ["P13", "P14"]
            or report.get("protected_final_opened") is not False
        ):
            raise ValueError(f"seed {seed} calibration report failed isolation checks")
        destination = reference / f"seed{seed}.json"
        write_json(destination, report)
        selection_destination = reference / f"selection_seed{seed}.json"
        write_json(selection_destination, import_selection_report(source, data, seed))
        provenance["seeds"].append(
            {
                "seed": seed,
                "endpoint_checkpoint_sha256": sha256(endpoint / "best.pt"),
                "temporal_checkpoint_sha256": sha256(temporal / "best.pt"),
                "calibration_report_sha256": sha256(destination),
                "imported_selection_report_sha256": sha256(selection_destination),
            }
        )
    write_json(out / "import_receipt.json", provenance)
    print(f"wrote {reference}")


if __name__ == "__main__":
    main()
