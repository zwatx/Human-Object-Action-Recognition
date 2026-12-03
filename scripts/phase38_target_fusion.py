#!/usr/bin/env python3
"""Run the gated one-seed four-action fusion screen on frozen experts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from har.evidence import atomic_write_json, capture_run_environment, sha256_file
from har.protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS, SELECTION_SUBJECTS, sequence_indices
from har.reliability_fusion import (
    RGBExpert,
    ReliabilityFusionGate,
    full_class_fusion,
)
from har.stream_eval import load_family_map
from har.stream_reporting import aggregate_stream_predictions
from har.target_fusion import (
    TARGET_CLASS_IDS,
    TARGET_FAMILIES,
    target_fusion_gate,
    target_metrics,
    wrong_object_features,
)
from har.train import get_device
from phase16_train_fusion import fit_temperature, gate_loss_and_accuracy, probabilities


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/phase16_fusion_s0")
    parser.add_argument("--out", default="outputs/phase38/target_fusion_s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rgb-epochs", type=int, default=20)
    parser.add_argument("--gate-epochs", type=int, default=40)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument(
        "--probe-report", default="docs/phase38_target_probe_manifest.json"
    )
    parser.add_argument(
        "--implementation-smoke",
        action="store_true",
        help="Exercise the implementation despite a stopped B2 gate; never benchmark eligible.",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    return parser.parse_args()


def validate_probe_prerequisite(path: Path, *, implementation_smoke: bool) -> dict:
    report = json.loads(path.read_text())
    if (
        report.get("artifact_version") != 1
        or report.get("experiment") != "phase38_target_action_frozen_feature_probe"
        or report.get("target_class_ids") != list(TARGET_CLASS_IDS)
    ):
        raise ValueError("B2 target-probe identity or frozen classes drifted")
    protocol = report.get("protocol", {})
    if (
        set(protocol.get("fit_subjects", [])) != set(FIT_SUBJECTS)
        or set(protocol.get("calibration_subjects", [])) != set(CALIBRATION_SUBJECTS)
        or protocol.get("selection_used_for_fit_checkpoint_or_threshold") is not False
        or protocol.get("protected_final_used_for_fit_checkpoint_or_threshold") is not False
        or protocol.get("calibration_role_use")
        != "evaluation_only_no_model_or_threshold_selection"
    ):
        raise ValueError("B2 target-probe isolation contract drifted")
    controls = report.get("controls", {})
    if (
        controls.get("wrong_object_preserves_verb_family") is not True
        or not isinstance(controls.get("temporal_source_rows_sha256"), str)
        or not isinstance(controls.get("wrong_object_fit_labels_sha256"), str)
    ):
        raise ValueError("B2 target-probe control contract drifted")
    gate = report.get("gate", {})
    checks = gate.get("checks", {})
    named_checks = {
        "ordered_strictly_beats_strongest_supported_control",
        "nonnegative_evidence_on_both_calibration_subjects",
        "target_verb_family_semantics_preserved",
        "temporal_shuffle_stays_within_recording_boundaries",
        "all_linear_probes_converged",
    }
    if (
        set(checks) != named_checks | {"passed", "failed", "total"}
        or any(type(checks[name]) is not bool for name in named_checks)
        or checks.get("passed") != sum(checks[name] for name in named_checks)
        or checks.get("failed") != sum(not checks[name] for name in named_checks)
        or checks.get("total") != len(named_checks)
    ):
        raise ValueError("B2 target-probe gate rows drifted")
    prediction = report.get("prediction_artifact", {})
    prediction_path = Path(prediction.get("path", ""))
    if not prediction_path.is_absolute():
        prediction_path = path.parent / prediction_path
    if (
        prediction.get("format") != "npz_allow_pickle_false"
        or not prediction_path.is_file()
        or sha256_file(prediction_path) != prediction.get("sha256")
    ):
        raise ValueError("B2 target-probe prediction receipt drifted")
    passed = (
        gate.get("decision") == "continue_to_target_fusion_screen"
        and checks["failed"] == 0
    )
    if not passed and not implementation_smoke:
        raise RuntimeError(
            "B2 target probe did not pass; registered B3 fusion is prohibited. "
            "Use --implementation-smoke only for non-promotable code-path verification."
        )
    return {
        "path": path.as_posix(),
        "sha256": sha256_file(path),
        "decision": gate.get("decision"),
        "passed": passed,
    }


def subject_ids(sequences, rows):
    values = np.empty(rows, dtype="U3")
    values[:] = ""
    for sequence in sequences:
        values[int(sequence["start"]) : int(sequence["stop"])] = sequence[
            "recording"
        ][:3]
    if np.any(values == ""):
        raise ValueError("sequence index does not cover every cached row")
    return values


def _train_rgb(features, labels, fit_target, calibration_target, classes, args, device, generator):
    model = RGBExpert(features.shape[1], len(classes)).to(device)
    counts = np.bincount(labels[fit_target], minlength=len(classes)).clip(min=1)
    weights = torch.from_numpy(np.sqrt(len(fit_target) / counts)).float().to(device)
    weights /= weights[list(TARGET_CLASS_IDS)].mean()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(features[fit_target]),
            torch.from_numpy(labels[fit_target]).long(),
        ),
        batch_size=256,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for epoch in range(args.rgb_epochs):
        started = time.perf_counter()
        model.train()
        total = correct = rows = 0
        for current_features, current_labels in loader:
            current_features = current_features.to(device)
            current_labels = current_labels.to(device)
            optimizer.zero_grad()
            logits = model(current_features)
            loss = F.cross_entropy(logits, current_labels, weight=weights)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(current_labels)
            correct += int((logits.argmax(1) == current_labels).sum())
            rows += len(current_labels)
        with torch.no_grad():
            calibration_logits = model(
                torch.from_numpy(features[calibration_target]).to(device)
            )
            calibration_loss = F.cross_entropy(
                calibration_logits,
                torch.from_numpy(labels[calibration_target]).long().to(device),
            )
        history.append(
            {
                "epoch": epoch,
                "fit_loss": total / rows,
                "fit_accuracy": correct / rows,
                "calibration_loss": float(calibration_loss.item()),
                "seconds": time.perf_counter() - started,
            }
        )
    return model, history


def _condition_metrics(
    probabilities,
    labels,
    subjects,
    calibration_indices,
    calibration_sequences,
    boundary_probabilities,
    boundary_targets,
    source_data,
    classes,
):
    predictions = probabilities.argmax(1)
    selected_predictions = predictions[calibration_indices]
    selected_labels = labels[calibration_indices]
    selected_subjects = subjects[calibration_indices]
    class_sequences = [
        probabilities[int(row["start"]) : int(row["stop"])]
        for row in calibration_sequences
    ]
    boundary_sequences = [
        boundary_probabilities[int(row["start"]) : int(row["stop"])]
        for row in calibration_sequences
    ]
    family_of = load_family_map(source_data, classes[:-1])
    stream, _ = aggregate_stream_predictions(
        source_data,
        calibration_sequences,
        class_sequences,
        boundary_sequences,
        boundary_targets,
        len(classes) - 1,
        family_of,
        len(classes) - 1,
    )
    return {
        "target": target_metrics(
            selected_labels, selected_predictions, selected_subjects
        ),
        "stream": stream,
    }


def main():
    args = parse_args()
    if args.rgb_epochs < 1 or args.gate_epochs < 1:
        raise ValueError("training epochs must be positive")
    if not 0 <= args.modality_dropout < 1:
        raise ValueError("modality dropout must be in [0, 1)")
    probe_prerequisite = validate_probe_prerequisite(
        Path(args.probe_report), implementation_smoke=args.implementation_smoke
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_config_path = data / "fusion_config.json"
    index_path = data / "sequence_index.json"
    classes_path = data / "classes.json"
    cache_config = json.loads(cache_config_path.read_text())
    index = json.loads(index_path.read_text())
    classes = json.loads(classes_path.read_text())
    sequences = index["splits"]["train"]
    with np.load(data / "train.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"], dtype=np.float32)
        boundary_logits = np.asarray(values["boundary_logits"], dtype=np.float32)
        rgb_features = np.asarray(values["rgb_features"], dtype=np.float32)
        availability = np.asarray(values["availability"], dtype=bool)
        fresh = np.asarray(values["fresh_detection"], dtype=bool)
        labels = np.asarray(values["y"], dtype=np.int64)
        boundary_targets = np.asarray(values["boundary"], dtype=np.float32)
    arrays = (skeleton_logits, boundary_logits, rgb_features, availability, fresh, labels)
    if any(len(value) != len(labels) for value in arrays):
        raise ValueError("fusion cache arrays do not align")
    if [classes[class_id]["label"] for class_id in TARGET_CLASS_IDS] != [
        "Take screwdriver",
        "Put down screwdriver",
        "Take component",
        "Put down component",
    ]:
        raise ValueError("target class mapping drifted")

    subjects = subject_ids(sequences, len(labels))
    fit = sequence_indices(sequences, FIT_SUBJECTS)
    calibration = sequence_indices(sequences, CALIBRATION_SUBJECTS)
    selection = sequence_indices(sequences, SELECTION_SUBJECTS)
    if np.intersect1d(fit, calibration).size or np.intersect1d(fit, selection).size:
        raise ValueError("target fusion subject roles overlap")
    fit_target = fit[np.isin(labels[fit], TARGET_CLASS_IDS)]
    calibration_target = calibration[np.isin(labels[calibration], TARGET_CLASS_IDS)]
    for role, current in (("fit", fit_target), ("calibration", calibration_target)):
        support = set(labels[current].tolist())
        if support != set(TARGET_CLASS_IDS):
            raise ValueError(f"{role} target rows lack classes {sorted(set(TARGET_CLASS_IDS) - support)}")
    calibration_sequences = [
        row for row in sequences if row["recording"][:3] in CALIBRATION_SUBJECTS
    ]
    if {row["recording"][:3] for row in calibration_sequences} != set(
        CALIBRATION_SUBJECTS
    ):
        raise ValueError("calibration recordings are incomplete")

    device = get_device() if args.device == "auto" else torch.device(args.device)
    rgb_model, rgb_history = _train_rgb(
        rgb_features,
        labels,
        fit_target,
        calibration_target,
        classes,
        args,
        device,
        generator,
    )
    torch.save(rgb_model.state_dict(), out / "rgb.pt")
    rgb_logits_cpu = probabilities(rgb_model, rgb_features, device)
    labels_cpu = torch.from_numpy(labels).long()
    calibration_tensor = torch.from_numpy(calibration_target).long()
    rgb_temperature = fit_temperature(
        rgb_logits_cpu[calibration_tensor].to(device),
        labels_cpu[calibration_tensor].to(device),
    )
    skeleton_logits_cpu = torch.from_numpy(skeleton_logits)
    skeleton_temperature = fit_temperature(
        skeleton_logits_cpu[calibration_tensor].to(device),
        labels_cpu[calibration_tensor].to(device),
    )
    skeleton_raw = skeleton_logits_cpu.softmax(1).to(device)
    skeleton_reliability = (
        skeleton_logits_cpu / skeleton_temperature
    ).softmax(1).to(device)
    rgb_probabilities = (
        rgb_logits_cpu / rgb_temperature
    ).softmax(1).to(device)
    boundary_probabilities = torch.from_numpy(boundary_logits).sigmoid().to(device)
    availability_tensor = torch.from_numpy(availability).bool()
    fresh_tensor = torch.from_numpy(fresh).bool().to(device)
    labels_tensor = labels_cpu.to(device)

    gate = ReliabilityFusionGate(TARGET_FAMILIES).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss = float("inf")
    gate_history = []
    for epoch in range(args.gate_epochs):
        fit_row = gate_loss_and_accuracy(
            gate,
            skeleton_raw,
            skeleton_reliability,
            rgb_probabilities,
            boundary_probabilities,
            availability_tensor,
            fresh_tensor,
            labels_tensor,
            torch.from_numpy(fit_target).long(),
            device,
            512,
            optimizer,
            args.modality_dropout,
            generator,
        )
        calibration_row = gate_loss_and_accuracy(
            gate,
            skeleton_raw,
            skeleton_reliability,
            rgb_probabilities,
            boundary_probabilities,
            availability_tensor,
            fresh_tensor,
            labels_tensor,
            calibration_tensor,
            device,
            1024,
        )
        gate_history.append(
            {"epoch": epoch, "fit": fit_row, "calibration": calibration_row}
        )
        if calibration_row["loss"] < best_loss:
            best_loss = calibration_row["loss"]
            torch.save(gate.state_dict(), out / "gate_best.pt")
    torch.save(gate.state_dict(), out / "gate_last.pt")
    gate.load_state_dict(torch.load(out / "gate_best.pt", map_location=device))
    gate.eval()

    wrong_features, wrong_sources = wrong_object_features(
        rgb_features, labels, subjects, calibration
    )
    wrong_logits = probabilities(rgb_model, wrong_features, device)
    wrong_probabilities = (wrong_logits / rgb_temperature).softmax(1).to(device)
    with torch.no_grad():
        factorized, weights = gate(
            skeleton_raw,
            rgb_probabilities,
            boundary_probabilities,
            availability_tensor.to(device),
            fresh_tensor,
            reliability_skeleton_probabilities=skeleton_reliability,
            reliability_rgb_probabilities=rgb_probabilities,
        )
        wrong_object, _ = gate(
            skeleton_raw,
            wrong_probabilities,
            boundary_probabilities,
            availability_tensor.to(device),
            fresh_tensor,
            reliability_skeleton_probabilities=skeleton_reliability,
            reliability_rgb_probabilities=wrong_probabilities,
        )
        missing, _ = gate(
            skeleton_raw,
            rgb_probabilities,
            boundary_probabilities,
            torch.zeros_like(availability_tensor).to(device),
            torch.zeros_like(fresh_tensor),
            reliability_skeleton_probabilities=skeleton_reliability,
            reliability_rgb_probabilities=rgb_probabilities,
        )
        late_concat = full_class_fusion(skeleton_raw, rgb_probabilities, 0.5)
    missing_exact = torch.equal(missing, skeleton_raw)
    conditions = {
        "skeleton": skeleton_raw.cpu().numpy(),
        "rgb": rgb_probabilities.cpu().numpy(),
        "late_concat": late_concat.cpu().numpy(),
        "factorized": factorized.cpu().numpy(),
        "wrong_object": wrong_object.cpu().numpy(),
        "missing": missing.cpu().numpy(),
    }
    boundary_numpy = boundary_probabilities.cpu().numpy()
    source_data = Path(cache_config["source_data"])
    reports = {
        name: _condition_metrics(
            values,
            labels,
            subjects,
            calibration,
            calibration_sequences,
            boundary_numpy,
            boundary_targets,
            source_data,
            classes,
        )
        for name, values in conditions.items()
    }
    gate_result = target_fusion_gate(reports, missing_exact=missing_exact)
    predictions_path = out / "calibration_predictions.npz"
    with predictions_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            artifact_version=np.int64(1),
            calibration_indices=calibration.astype(np.int64),
            target_class_ids=labels[calibration].astype(np.int64),
            sequence_subjects=subjects[calibration],
            fusion_weights=weights[calibration].cpu().numpy().astype(np.float32),
            wrong_object_source_indices=wrong_sources[calibration].astype(np.int64),
            **{
                f"{name}_probabilities": values[calibration].astype(np.float32)
                for name, values in conditions.items()
            },
        )
    config = {
        "artifact_version": 1,
        "experiment": "phase38_target_fusion",
        "benchmark_eligible": probe_prerequisite["passed"] and not args.implementation_smoke,
        "implementation_smoke": args.implementation_smoke,
        "probe_prerequisite": probe_prerequisite,
        "data": args.data,
        "seed": args.seed,
        "target_class_ids": list(TARGET_CLASS_IDS),
        "target_families": [list(family) for family in TARGET_FAMILIES],
        "rgb_dim": int(rgb_features.shape[1]),
        "num_classes": len(classes),
        "rgb_hidden_dim": 256,
        "gate_hidden_dim": 16,
        "rgb_epochs": args.rgb_epochs,
        "gate_epochs": args.gate_epochs,
        "modality_dropout": args.modality_dropout,
        "rgb_temperature": rgb_temperature,
        "skeleton_temperature_for_reliability": skeleton_temperature,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "checkpoint_role": "calibration",
        "selection_used_for_training_or_checkpointing": False,
        "protected_final_used": False,
        "device": str(device),
        "input_sha256": {
            "train_npz": sha256_file(data / "train.npz"),
            "fusion_config": sha256_file(cache_config_path),
            "sequence_index": sha256_file(index_path),
            "classes": sha256_file(classes_path),
        },
    }
    atomic_write_json(out / "config.json", config)
    atomic_write_json(
        out / "history.json", {"rgb": rgb_history, "gate": gate_history}
    )
    report = {
        "artifact_version": 1,
        "experiment": "phase38_target_fusion",
        "status": (
            "smoke_passed"
            if args.implementation_smoke
            else ("passed" if gate_result["passed"] else "stopped")
        ),
        "benchmark_eligible": config["benchmark_eligible"],
        "reports": reports,
        "gate": gate_result,
        "missing_rgb_exact_skeleton": missing_exact,
        "prediction_sha256": sha256_file(predictions_path),
        "run_environment": capture_run_environment(),
    }
    atomic_write_json(out / "report.json", report)
    print(json.dumps(report["gate"], indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
