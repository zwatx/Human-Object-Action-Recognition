"""Evaluate the frozen Phase 16 temporal reference with a causal two-rate grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from har.adaptive_cadence import AdaptiveCadencePolicy, fit_cadence_thresholds
from har.causal_seg import CausalTCN, WINDOW_FRAMES, endpoint_targets
from har.evidence import (
    atomic_write_json,
    capture_run_environment,
    sha256_file,
    write_once_json,
    write_receipt_once,
)
from har.evaluate import load_model
from har.protocol import CALIBRATION_SUBJECTS, SELECTION_SUBJECTS, protocol_contract
from har.stream_eval import (
    inhard_timeline,
    inhard_windows,
    load_family_map,
    load_recording_positions,
)
from har.stream_reporting import aggregate_stream_predictions
from har.train import get_device


BASE_STRIDE = 15
DENSE_STRIDE = 5
TRIGGER_QUANTILE = 0.95
BURST_FRAMES = 30
COOLDOWN_FRAMES = 120
MAX_UPDATE_RATIO = 1.5
EVAL_CHUNK = 256


def extract_embeddings(model, windows, device, batch_size):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            outputs.append(model.extract_features(batch).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def temporal_model(run, device):
    config = json.loads((run / "config.json").read_text())
    if config.get("model") != "causal_tcn_typed_segment":
        raise ValueError("Phase 22 requires the frozen matched-control temporal head")
    if config.get("typed_weight") != 0.0 or config.get("segment_weight") != 0.0:
        raise ValueError("Phase 22 reference must be the matched-loss control")
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
        typed_transitions=True,
    ).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.eval()
    return model, config


def infer_temporal(model, embeddings, device):
    class_parts, boundary_parts = [], []
    state = None
    with torch.no_grad():
        for start in range(0, len(embeddings), EVAL_CHUNK):
            chunk = torch.from_numpy(embeddings[start : start + EVAL_CHUNK]).unsqueeze(0).to(device)
            class_logits, boundary_logits, state = model.forward_stream(chunk, state)
            class_parts.append(class_logits.softmax(-1)[0].cpu().numpy())
            boundary_parts.append(boundary_logits.sigmoid()[0].cpu().numpy())
    return (
        np.concatenate(class_parts).astype(np.float32, copy=False),
        np.concatenate(boundary_parts).astype(np.float32, copy=False),
    )


def infer_adaptive(model, dense_embeddings, dense_ends, thresholds, device):
    base_updates = int(np.count_nonzero(dense_ends % BASE_STRIDE == 0))
    policy = AdaptiveCadencePolicy(
        thresholds,
        base_updates=base_updates,
        base_stride=BASE_STRIDE,
        dense_stride=DENSE_STRIDE,
        burst_frames=BURST_FRAMES,
        cooldown_frames=COOLDOWN_FRAMES,
        max_update_ratio=MAX_UPDATE_RATIO,
    )
    end_to_index = {int(end): index for index, end in enumerate(dense_ends)}
    selected_ends, class_rows, boundary_rows = [], [], []
    state = None
    end = BASE_STRIDE
    with torch.no_grad():
        while end in end_to_index:
            index = end_to_index[end]
            embedding = torch.from_numpy(dense_embeddings[index : index + 1]).unsqueeze(0).to(device)
            class_logits, boundary_logits, state = model.forward_stream(embedding, state)
            classes = class_logits.softmax(-1)[0, 0].cpu().numpy()
            boundary = float(boundary_logits.sigmoid()[0, 0].cpu())
            selected_ends.append(end)
            class_rows.append(classes)
            boundary_rows.append(boundary)
            policy.observe(end, classes, boundary)
            end = policy.next_end(end)
    return (
        np.asarray(selected_ends, dtype=np.int64),
        np.asarray(class_rows, dtype=np.float32),
        np.asarray(boundary_rows, dtype=np.float32),
        policy,
    )


def load_recording(data_config, parents, dataframe, class_map, recording):
    path = next(
        Path(data_config["data_root"]).glob(f"**/Skeleton/{recording}.bvh"), None
    )
    if path is None:
        raise FileNotFoundError(f"missing recording: {recording}")
    positions, _, step, frame_time = load_recording_positions(
        path, parents["keep_indices"]
    )
    gt, segments = inhard_timeline(
        dataframe[dataframe["File"] == recording], len(positions), step, class_map
    )
    return positions, gt, segments, step, frame_time


def write_mode(
    root,
    mode,
    source_data,
    source_classes,
    family_of,
    background_id,
    rows,
    *,
    nominal_stride,
    source_checkpoint,
    temporal_checkpoint,
):
    out = root / mode
    streams = out / "streams"
    streams.mkdir(parents=True, exist_ok=True)
    sequences, classes, boundaries, targets = [], [], [], []
    cursor = 0
    for row in rows:
        ends = row[f"{mode}_ends"]
        probabilities = row[f"{mode}_classes"]
        boundary_probabilities = row[f"{mode}_boundaries"]
        _, boundary_targets = endpoint_targets(row["gt"], ends, background_id)
        start, stop = cursor, cursor + len(ends)
        cursor = stop
        stream_name = f"{row['recording']}.npz"
        np.savez_compressed(
            streams / stream_name,
            artifact_version=np.int64(1),
            recording=row["recording"],
            window=np.int64(WINDOW_FRAMES),
            nominal_stride=np.int64(nominal_stride),
            gt=row["gt"],
            ends=ends,
        )
        sequences.append(
            {
                "recording": row["recording"],
                "start": start,
                "stop": stop,
                "stream": f"streams/{stream_name}",
                "frames": int(len(row["gt"])),
                "updates": int(len(ends)),
                "segments": row["segments"],
            }
        )
        classes.append(probabilities)
        boundaries.append(boundary_probabilities)
        targets.append(boundary_targets)
    flat_targets = np.concatenate(targets)
    tolerance = 3 if nominal_stride == DENSE_STRIDE else 1
    metrics, per_recording = aggregate_stream_predictions(
        out,
        sequences,
        classes,
        boundaries,
        flat_targets,
        len(source_classes),
        family_of,
        background_id,
        update_stride=nominal_stride,
        boundary_tolerance_updates=tolerance,
    )
    lengths = [len(values) for values in classes]
    prediction = out / "stream_predictions.npz"
    np.savez_compressed(
        prediction,
        artifact_version=np.int64(1),
        class_probabilities=np.concatenate(classes),
        boundary_probabilities=np.concatenate(boundaries),
        boundary_targets=flat_targets,
        sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
        sequence_stops=np.cumsum(lengths, dtype=np.int64),
        sequence_recordings=np.asarray([row["recording"] for row in rows], dtype="U"),
        background_id=np.int64(background_id),
    )
    report = {
        "artifact_version": 1,
        "phase": 22,
        "split": "train_subject_selection",
        "mode": mode,
        "nominal_stride": nominal_stride,
        "variable_rate": mode == "adaptive",
        "updates": int(sum(lengths)),
        "recordings": len(rows),
        "source_checkpoint_sha256": sha256_file(source_checkpoint),
        "temporal_checkpoint_sha256": sha256_file(temporal_checkpoint),
        "prediction_artifact": {
            "path": prediction.name,
            "sha256": sha256_file(prediction),
        },
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    report_path = out / "stream_report.json"
    atomic_write_json(report_path, report)
    return report_path, prediction, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed_xsubject_phase16")
    parser.add_argument("--embedding-data", required=True)
    parser.add_argument("--endpoint-run", required=True)
    parser.add_argument("--temporal-run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")

    data = Path(args.data)
    embedding_data = Path(args.embedding_data)
    endpoint_run = Path(args.endpoint_run)
    temporal_run = Path(args.temporal_run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_config = json.loads((data / "phase16_config.json").read_text())
    sequence_index = json.loads((data / "sequence_index.json").read_text())
    protocol = protocol_contract(sequence_index)
    embedding_config = json.loads((embedding_data / "embedding_config.json").read_text())
    endpoint_config = json.loads((endpoint_run / "config.json").read_text())
    if Path(endpoint_config.get("data", "")).resolve() != data.resolve():
        raise ValueError("endpoint checkpoint was trained on different Phase 16 data")
    if Path(embedding_config.get("source_run", "")).resolve() != endpoint_run.resolve():
        raise ValueError("temporal embeddings and endpoint run differ")
    if embedding_config.get("source_checkpoint_sha256") != sha256_file(endpoint_run / "best.pt"):
        raise ValueError("endpoint checkpoint drifted from temporal embedding provenance")
    seed = int(endpoint_config["seed"])
    device = get_device() if args.device == "auto" else torch.device(args.device)
    endpoint, classes, _ = load_model(endpoint_run, data, device)
    temporal, temporal_config = temporal_model(temporal_run, device)
    if temporal_config.get("seed") != seed:
        raise ValueError("endpoint and temporal seeds differ")
    if Path(temporal_config.get("data", "")).resolve() != embedding_data.resolve():
        raise ValueError("temporal checkpoint was trained on different embeddings")

    parents = json.loads((data / "parents.json").read_text())
    source_classes = classes[:-1]
    background_id = len(source_classes)
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase 22 requires the Phase 16 class contract")
    class_map = {int(row["meta_num"]): int(row["id"]) for row in source_classes}
    csv_path = next(Path(data_config["data_root"]).glob("**/InHARD.csv"))
    dataframe = pd.read_csv(csv_path)

    calibration_classes, calibration_boundaries = [], []
    train_recordings = [row["recording"] for row in sequence_index["splits"]["train"]]
    for recording in train_recordings:
        if recording[:3] not in CALIBRATION_SUBJECTS:
            continue
        positions, _, _, _, _ = load_recording(
            data_config, parents, dataframe, class_map, recording
        )
        windows, _ = inhard_windows(positions, WINDOW_FRAMES, BASE_STRIDE)
        embeddings = extract_embeddings(endpoint, windows, device, args.batch_size)
        current_classes, current_boundaries = infer_temporal(
            temporal, embeddings, device
        )
        calibration_classes.append(current_classes)
        calibration_boundaries.append(current_boundaries)
    thresholds = fit_cadence_thresholds(
        np.concatenate(calibration_classes),
        np.concatenate(calibration_boundaries),
        quantile=TRIGGER_QUANTILE,
    )

    config = {
        "artifact_version": 1,
        "phase": 22,
        "seed": seed,
        "data": args.data,
        "endpoint_run": args.endpoint_run,
        "temporal_run": args.temporal_run,
        "protocol": protocol,
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "protected_final_opened": False,
        "base_stride": BASE_STRIDE,
        "dense_stride": DENSE_STRIDE,
        "trigger_quantile": TRIGGER_QUANTILE,
        "thresholds": {
            "boundary_probability": thresholds.boundary_probability,
            "class_uncertainty": thresholds.class_uncertainty,
        },
        "trigger_signals": [
            "boundary_probability",
            "class_uncertainty",
            "recent_label_change",
        ],
        "burst_frames": BURST_FRAMES,
        "cooldown_frames": COOLDOWN_FRAMES,
        "max_update_ratio": MAX_UPDATE_RATIO,
        "variable_rate_tcn_contract": (
            "the frozen update-domain TCN carries its preceding 12 emitted embeddings; "
            "wall-clock receptive field contracts only during a causally triggered burst"
        ),
        "environment": capture_run_environment(),
    }
    config_path = out / "config.json"
    atomic_write_json(config_path, config)
    claim_path = out / "selection_evaluation_claim.json"
    write_once_json(
        claim_path,
        {
            "artifact_version": 1,
            "status": "claimed",
            "phase": 22,
            "seed": seed,
            "selection_subjects": sorted(SELECTION_SUBJECTS),
            "config_sha256": sha256_file(config_path),
            "endpoint_checkpoint_sha256": sha256_file(endpoint_run / "best.pt"),
            "temporal_checkpoint_sha256": sha256_file(temporal_run / "best.pt"),
        },
    )

    rows = []
    trigger_counts = {"boundary": 0, "uncertainty": 0, "label_change": 0}
    for recording in train_recordings:
        if recording[:3] not in SELECTION_SUBJECTS:
            continue
        positions, gt, segments, _, _ = load_recording(
            data_config, parents, dataframe, class_map, recording
        )
        dense_windows, dense_ends = inhard_windows(
            positions, WINDOW_FRAMES, DENSE_STRIDE
        )
        dense_embeddings = extract_embeddings(
            endpoint, dense_windows, device, args.batch_size
        )
        fixed5_classes, fixed5_boundaries = infer_temporal(
            temporal, dense_embeddings, device
        )
        base_mask = dense_ends % BASE_STRIDE == 0
        fixed15_ends = dense_ends[base_mask]
        fixed15_classes, fixed15_boundaries = infer_temporal(
            temporal, dense_embeddings[base_mask], device
        )
        adaptive_ends, adaptive_classes, adaptive_boundaries, policy = infer_adaptive(
            temporal, dense_embeddings, dense_ends, thresholds, device
        )
        for key, value in policy.trigger_counts.items():
            trigger_counts[key] += value
        rows.append(
            {
                "recording": recording,
                "gt": gt,
                "segments": segments,
                "fixed15_ends": fixed15_ends,
                "fixed15_classes": fixed15_classes,
                "fixed15_boundaries": fixed15_boundaries,
                "fixed5_ends": dense_ends,
                "fixed5_classes": fixed5_classes,
                "fixed5_boundaries": fixed5_boundaries,
                "adaptive_ends": adaptive_ends,
                "adaptive_classes": adaptive_classes,
                "adaptive_boundaries": adaptive_boundaries,
            }
        )
        print(
            f"{recording}: fixed15={len(fixed15_ends)} "
            f"adaptive={len(adaptive_ends)} fixed5={len(dense_ends)}"
        )
    if {row["recording"][:3] for row in rows} != set(SELECTION_SUBJECTS):
        raise ValueError("selection evaluation is missing P15 or P16")

    family_of = load_family_map(data, source_classes)
    artifacts = [config_path, claim_path]
    reports = {}
    for mode, stride in (("fixed15", BASE_STRIDE), ("adaptive", BASE_STRIDE), ("fixed5", DENSE_STRIDE)):
        report_path, prediction_path, report = write_mode(
            out,
            mode,
            data,
            source_classes,
            family_of,
            background_id,
            rows,
            nominal_stride=stride,
            source_checkpoint=endpoint_run / "best.pt",
            temporal_checkpoint=temporal_run / "best.pt",
        )
        artifacts.extend((report_path, prediction_path))
        reports[mode] = report
    summary = {
        "artifact_version": 1,
        "phase": 22,
        "seed": seed,
        "thresholds": config["thresholds"],
        "trigger_counts": trigger_counts,
        "update_ratio": reports["adaptive"]["updates"] / reports["fixed15"]["updates"],
        "modes": {
            mode: {
                "updates": report["updates"],
                "frame_macro_f1": report["metrics"][0]["frame_macro_f1"],
                "edit_score": report["metrics"][0]["edit_score"],
                "f1_50": report["metrics"][0]["f1_50"],
                "latency_sec_median": report["metrics"][0]["latency_sec_median"],
                "short_action_recall": report["metrics"][0]["recall_by_duration_bucket"]["lt_1s"]["recall"],
            }
            for mode, report in reports.items()
        },
    }
    summary_path = out / "summary.json"
    atomic_write_json(summary_path, summary)
    artifacts.append(summary_path)
    receipt_path = out / "selection_evaluation_receipt.json"
    write_receipt_once(
        receipt_path,
        Path.cwd(),
        artifacts,
        details={
            "phase": 22,
            "seed": seed,
            "protected_final_opened": False,
            "selection_subjects": sorted(SELECTION_SUBJECTS),
        },
    )
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
