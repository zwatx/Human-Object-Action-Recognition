#!/usr/bin/env python3
"""Evaluate the evidence-gated Checkpoint C temporal-RGB controls."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from har.protocol import PROTOCOL_ID, protocol_contract, protocol_partitions
from har.stream_audit import atomic_write_json, audit_stream_predictions, sha256_file
from har.stream_reporting import endpoint_subset_metrics
from har.train import get_device
from phase16_train_fusion import fit_temperature
from phase18_eval_temporal_rgb import (
    CONTEXT_BUCKETS,
    class_only_fusion,
    localize_sequences,
    recording_mismatch,
    select_rows,
    selection_contexts,
)
from phase18_train_temporal_rgb import (
    CONTEXT_UPDATES,
    VARIANTS,
    ContextRGB,
    RGBEndpointDataset,
    StatelessRGB,
    build_variant_features,
    load_cache,
    select_fusion_weight,
)


REQUIRED = {
    ("stateless", "rgb"),
    ("stateless", "fused"),
    ("ordered_raw", "skeleton"),
    ("ordered_raw", "rgb"),
    ("ordered_raw", "fused"),
    ("ordered_raw", "forced_missing"),
    ("ordered_raw", "recording_mismatch_fused"),
    ("endpoint_preserving_history_shuffle", "rgb"),
    ("temporal_augmented", "rgb"),
    ("derived_history_shuffle", "rgb"),
}


class GateError(ValueError):
    pass


def _same_arrays(left, right):
    return all(np.array_equal(left[name], right[name]) for name in left)


def _validate_run_provenance(
    report,
    run_config,
    cache_config,
    cache_root,
    run_root,
    rgb_path,
    expected_protocol,
):
    cache_path = cache_root / "train.npz"
    index_path = cache_root / "sequence_index.json"
    prediction = run_config.get("prediction_artifact", {})
    provenance = report.get("provenance", {})
    index_contract = provenance.get("sequence_index", {})
    source_temporal_checkpoint = Path(
        str(cache_config.get("source_temporal_checkpoint", ""))
    ).resolve()
    if (
        Path(report.get("run", "")).resolve() != run_root
        or Path(report.get("fusion_data", "")).resolve() != cache_root
        or Path(report.get("data", "")).resolve()
        != Path(cache_config.get("source_data", "")).resolve()
        or report.get("protocol") != expected_protocol
        or Path(run_config.get("data", "")).resolve() != cache_root
        or run_config.get("protocol") != expected_protocol
        or run_config.get("final_used_for_training_calibration_or_selection") is not False
        or run_config.get("cache_artifact_sha256") != sha256_file(cache_path)
        or run_config.get("sequence_index_sha256") != sha256_file(index_path)
        or not rgb_path.is_file()
        or prediction.get("sha256") != sha256_file(rgb_path)
        or Path(index_contract.get("path", "")).resolve() != index_path.resolve()
        or index_contract.get("sha256") != sha256_file(index_path)
        or provenance.get("cache_artifact_sha256") != sha256_file(cache_path)
        or provenance.get("run_prediction_sha256") != prediction.get("sha256")
        or provenance.get("source_temporal_checkpoint_sha256")
        != cache_config.get("source_temporal_checkpoint_sha256")
        or not source_temporal_checkpoint.is_file()
        or cache_config.get("source_temporal_checkpoint_sha256")
        != sha256_file(source_temporal_checkpoint)
    ):
        raise GateError("RGB report/run/cache provenance does not reproduce")


def _validate_training_history(run_root, run_config, history):
    epochs = run_config.get("epochs")
    if epochs != 60 or not isinstance(history, list) or len(history) != epochs:
        raise GateError(f"{run_root}: RGB run history is incomplete")
    required = {
        "epoch",
        "fit_loss",
        "fit_class_loss",
        "fit_boundary_loss",
        "fit_accuracy",
        "selection_loss",
        "selection_class_loss",
        "selection_boundary_loss",
        "selection_accuracy",
        "seconds",
    }
    if [row.get("epoch") for row in history] != list(range(epochs)):
        raise GateError(f"{run_root}: RGB run history epochs drifted")
    for row in history:
        if not required.issubset(row) or any(
            isinstance(row[name], bool)
            or not isinstance(row[name], (int, float))
            or not math.isfinite(float(row[name]))
            for name in required
        ):
            raise GateError(f"{run_root}: RGB run history row is incomplete")
        if (
            not 0 <= float(row["fit_accuracy"]) <= 1
            or not 0 <= float(row["selection_accuracy"]) <= 1
            or float(row["seconds"]) < 0
            or not np.isclose(
                row["fit_loss"],
                row["fit_class_loss"] + row["fit_boundary_loss"],
                atol=2e-6,
            )
            or not np.isclose(
                row["selection_loss"],
                row["selection_class_loss"] + row["selection_boundary_loss"],
                atol=2e-6,
            )
        ):
            raise GateError(f"{run_root}: RGB run history metrics drifted")


def _verify_training_run(run_root, run_config, index, arrays, rgb_path):
    """Rebuild normalized inputs and reproduce cached predictions from best.pt."""

    checkpoint_path = run_root / "best.pt"
    history_path = run_root / "history.json"
    normalization_path = run_root / "normalization.npz"
    if not all(path.is_file() for path in (checkpoint_path, history_path, normalization_path)):
        raise GateError(f"{run_root}: RGB training run is incomplete")
    if (
        run_config.get("best_checkpoint_sha256") != sha256_file(checkpoint_path)
        or run_config.get("normalization_sha256") != sha256_file(normalization_path)
    ):
        raise GateError(f"{run_root}: RGB checkpoint or normalization changed")
    history = json.loads(history_path.read_text())
    _validate_training_history(run_root, run_config, history)

    partitions = protocol_partitions(index)
    fit = partitions["fit"]["indices"]
    calibration = partitions["calibration"]["indices"]
    selection = partitions["selection"]["indices"]
    variant, seed = run_config.get("variant"), run_config.get("seed")
    if (
        variant not in VARIANTS
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or not isinstance(run_config.get("batch_size"), int)
        or isinstance(run_config.get("batch_size"), bool)
        or run_config["batch_size"] < 1
        or run_config.get("checkpoint_metric")
        != "P15/P16 RGB class cross-entropy"
        or run_config.get("normalization_fit_subjects")
        != sorted(partitions["fit"]["subjects"])
        or run_config.get("checkpoint_subjects")
        != sorted(partitions["selection"]["subjects"])
        or run_config.get("calibration_subjects")
        != sorted(partitions["calibration"]["subjects"])
    ):
        raise GateError(f"{run_root}: RGB selection semantics drifted")
    features, contexts, mean, std = build_variant_features(
        variant,
        arrays["rgb_features"],
        index["splits"]["train"],
        arrays["availability"],
        arrays["fresh_detection"],
        fit,
        seed,
    )
    with np.load(normalization_path, allow_pickle=False) as values:
        if not {"mean", "std"}.issubset(values.files):
            raise GateError(f"{run_root}: RGB normalization is incomplete")
        stored_mean, stored_std = np.asarray(values["mean"]), np.asarray(values["std"])
    expected_context = None if contexts is None else CONTEXT_UPDATES
    prediction = run_config.get("prediction_artifact", {})
    temperature = run_config.get("rgb_temperature")
    if (
        run_config.get("feature_dim") != features.shape[1]
        or run_config.get("context_updates") != expected_context
        or prediction.get("updates") != len(features)
        or isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0
        or not np.array_equal(stored_mean, mean)
        or not np.array_equal(stored_std, std)
    ):
        raise GateError(f"{run_root}: RGB normalized input contract drifted")

    model = (
        StatelessRGB(features.shape[1], 14)
        if variant == "stateless"
        else ContextRGB(features.shape[1], 14)
    )
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise GateError(f"{run_root}: RGB best.pt is invalid: {error}") from error
    device = get_device()
    model = model.to(device).eval()
    loader = DataLoader(
        RGBEndpointDataset(
            features,
            arrays["y"],
            arrays["boundary"],
            np.arange(len(features)),
            contexts,
        ),
        batch_size=int(run_config.get("batch_size", 0)),
        shuffle=False,
    )
    class_logits, boundary_logits = [], []
    try:
        with torch.no_grad():
            for batch, _, _ in loader:
                classes, boundaries = model(batch.to(device))
                class_logits.append(classes.cpu())
                boundary_logits.append(boundaries.cpu())
    except (RuntimeError, ValueError) as error:
        raise GateError(f"{run_root}: RGB best.pt inference failed: {error}") from error
    logits = torch.cat(class_logits)
    boundaries = torch.cat(boundary_logits)
    best_row = min(history, key=lambda row: row["selection_class_loss"])
    selection_logits = logits[selection]
    selection_labels = torch.from_numpy(arrays["y"][selection]).long()
    selection_loss = float(F.cross_entropy(selection_logits, selection_labels))
    selection_accuracy = float(
        (selection_logits.argmax(1) == selection_labels).float().mean()
    )
    if (
        not np.isclose(
            selection_loss,
            best_row["selection_class_loss"],
            rtol=1e-5,
            atol=2e-5,
        )
        or not np.isclose(
            selection_accuracy, best_row["selection_accuracy"], atol=1e-8
        )
    ):
        raise GateError(f"{run_root}: best.pt does not match the best selection epoch")
    calibration_labels = torch.from_numpy(arrays["y"][calibration]).long()
    reproduced_temperature = fit_temperature(
        logits[calibration].to(device), calibration_labels.to(device)
    )
    reproduced_classes = torch.softmax(logits / reproduced_temperature, dim=1).numpy()
    reproduced_boundaries = torch.sigmoid(boundaries).numpy()
    skeleton = torch.softmax(
        torch.from_numpy(arrays["skeleton_logits"]), dim=1
    ).numpy()
    fusion_weight, fusion_nll = select_fusion_weight(
        skeleton[calibration],
        reproduced_classes[calibration],
        arrays["y"][calibration],
        arrays["availability"][calibration],
    )
    if (
        not np.isclose(float(temperature), reproduced_temperature, rtol=1e-5, atol=1e-5)
        or not np.isclose(
            run_config.get("fusion_weight", np.nan), fusion_weight, atol=1e-12
        )
        or not np.isclose(
            run_config.get("fusion_calibration_nll", np.nan),
            fusion_nll,
            rtol=1e-6,
            atol=1e-7,
        )
    ):
        raise GateError(f"{run_root}: RGB calibration does not reproduce")
    with np.load(rgb_path, allow_pickle=False) as values:
        if not {
            "rgb_class_probabilities",
            "rgb_boundary_probabilities",
        }.issubset(values.files):
            raise GateError(f"{rgb_path}: RGB prediction artifact is incomplete")
        stored_classes = np.asarray(values["rgb_class_probabilities"])
        stored_boundaries = np.asarray(values["rgb_boundary_probabilities"])
    if (
        stored_classes.shape != reproduced_classes.shape
        or stored_boundaries.shape != reproduced_boundaries.shape
        or not np.allclose(
            stored_classes, reproduced_classes, rtol=1e-5, atol=5e-6
        )
        or not np.allclose(
            stored_boundaries, reproduced_boundaries, rtol=1e-5, atol=5e-6
        )
    ):
        raise GateError(f"{rgb_path}: predictions do not reproduce from best.pt")
    return stored_classes


def _reproduce_mode(
    report, probabilities, boundary_probabilities, contexts, verified_runs
):
    cache_root = Path(report["fusion_data"]).resolve()
    run_root = Path(report["run"]).resolve()
    cache_config, index, arrays = load_cache(cache_root)
    expected_protocol = protocol_contract(index)
    run_config = json.loads((run_root / "config.json").read_text())
    prediction = run_config.get("prediction_artifact", {})
    rgb_path = run_root / str(prediction.get("path", ""))
    _validate_run_provenance(
        report,
        run_config,
        cache_config,
        cache_root,
        run_root,
        rgb_path,
        expected_protocol,
    )
    if (
        report.get("variant") != run_config.get("variant")
        or report.get("seed") != run_config.get("seed")
    ):
        raise GateError("RGB report/run/cache provenance does not reproduce")
    if run_root not in verified_runs:
        verified_runs[run_root] = _verify_training_run(
            run_root, run_config, index, arrays, rgb_path
        )
    rgb_all = verified_runs[run_root]
    selection_sequences = protocol_partitions(index)["selection"]["sequences"]
    local_sequences = localize_sequences(selection_sequences)
    skeleton = torch.softmax(
        torch.from_numpy(select_rows(arrays["skeleton_logits"], selection_sequences)),
        dim=1,
    ).numpy()
    skeleton_boundary = torch.sigmoid(
        torch.from_numpy(select_rows(arrays["boundary_logits"], selection_sequences))
    ).numpy()
    rgb = select_rows(rgb_all, selection_sequences)
    availability = select_rows(arrays["availability"], selection_sequences).astype(bool)
    mismatch_mapping = None
    mode = report.get("mode")
    if mode == "skeleton":
        expected_class = skeleton.copy()
    elif mode == "rgb":
        expected_class = skeleton.copy()
        expected_class[availability] = rgb[availability]
    elif mode == "forced_missing":
        expected_class, _ = class_only_fusion(
            skeleton,
            rgb,
            skeleton_boundary,
            np.zeros_like(availability),
            run_config["fusion_weight"],
        )
    elif mode == "recording_mismatch_fused":
        mismatch_rgb, mismatch_availability, mismatch_mapping = recording_mismatch(
            rgb, availability, local_sequences
        )
        expected_class, _ = class_only_fusion(
            skeleton,
            mismatch_rgb,
            skeleton_boundary,
            mismatch_availability,
            run_config["fusion_weight"],
        )
    elif mode == "fused":
        expected_class, _ = class_only_fusion(
            skeleton,
            rgb,
            skeleton_boundary,
            availability,
            run_config["fusion_weight"],
        )
    else:
        raise GateError(f"unknown RGB report mode {mode!r}")
    source_data = Path(cache_config["source_data"]).resolve()
    expected_contexts = np.asarray(
        [
            CONTEXT_BUCKETS.index(value)
            for value in selection_contexts(source_data, local_sequences)
        ],
        dtype=np.uint8,
    )
    if (
        not np.allclose(probabilities, expected_class, rtol=1e-6, atol=1e-7)
        or not np.array_equal(boundary_probabilities, skeleton_boundary)
        or not np.array_equal(contexts, expected_contexts)
        or report.get("recording_mismatch_mapping") != mismatch_mapping
    ):
        raise GateError(f"RGB {mode} output does not reproduce from frozen experts")
    return expected_protocol


def load_evidence(paths):
    evidence = {}
    expert_outputs = {}
    common_arrays = common_provenance = None
    verified_runs = {}
    for path in map(Path, paths):
        report = json.loads(path.read_text())
        key = (int(report.get("seed", -1)), report.get("variant"), report.get("mode"))
        if key in evidence:
            raise GateError(f"duplicate report {key}")
        if report.get("protocol_id") != PROTOCOL_ID:
            raise GateError(f"{path}: protocol drifted")
        artifact = report.get("prediction_artifact", {})
        prediction_path = path.parent / str(artifact.get("path", ""))
        if (
            not prediction_path.is_file()
            or artifact.get("sha256") != sha256_file(prediction_path)
        ):
            raise GateError(f"{path}: prediction artifact is missing or changed")
        with np.load(prediction_path, allow_pickle=False) as values:
            required_arrays = {
                "class_probabilities", "target_class_ids", "context_bucket_ids",
                "sequence_starts", "sequence_stops", "sequence_recordings",
                "boundary_probabilities",
            }
            if not required_arrays.issubset(values.files):
                raise GateError(f"{prediction_path}: incomplete prediction artifact")
            probabilities = np.asarray(values["class_probabilities"])
            boundary_probabilities = np.asarray(values["boundary_probabilities"])
            labels = np.asarray(values["target_class_ids"])
            contexts = np.asarray(values["context_bucket_ids"])
            arrays = {
                name: np.asarray(values[name])
                for name in required_arrays - {"class_probabilities", "boundary_probabilities"}
            }
        if (
            probabilities.shape != (len(labels), 14)
            or contexts.shape != labels.shape
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(1), 1.0, atol=1e-5)
        ):
            raise GateError(f"{prediction_path}: invalid class probabilities")
        canonical_protocol = _reproduce_mode(
            report,
            probabilities,
            boundary_probabilities,
            contexts,
            verified_runs,
        )
        recomputed_endpoint = {
            "all": endpoint_subset_metrics(
                labels, probabilities.argmax(1), np.ones(len(labels), dtype=bool), 14
            ),
            "mixed_window": endpoint_subset_metrics(
                labels, probabilities.argmax(1), np.isin(contexts, (2, 3)), 14
            ),
        }
        for name, values in recomputed_endpoint.items():
            reported = report.get("endpoint_metrics", {}).get(name, {})
            if any(
                not np.isclose(reported.get(metric, np.nan), values[metric], atol=1e-12)
                for metric in ("accuracy", "macro_f1")
            ):
                raise GateError(f"{path}: endpoint metrics do not reproduce")
        provenance = report.get("provenance", {})
        index_contract = provenance.get("sequence_index", {})
        index_path = Path(str(index_contract.get("path", "")))
        if not index_path.is_file() or index_contract.get("sha256") != sha256_file(index_path):
            raise GateError(f"{path}: sequence-index provenance changed")
        audit = audit_stream_predictions(
            prediction_path,
            path,
            index_path,
            Path(report["data"]),
            bootstrap_samples=1,
            seed=0,
        )
        deployed = audit["metrics"]["deployed_decoded"]
        current_provenance = {
            "protocol": canonical_protocol,
            "index": index_contract["sha256"],
            "cache": provenance.get("cache_artifact_sha256"),
            "skeleton": provenance.get("source_temporal_checkpoint_sha256"),
        }
        if common_arrays is None:
            common_arrays, common_provenance = arrays, current_provenance
        elif not _same_arrays(common_arrays, arrays) or common_provenance != current_provenance:
            raise GateError("RGB reports do not share targets, grid, and frozen provenance")
        evidence[key] = {
            "f1_50": deployed["f1_50"],
            "frame_macro_f1": deployed["frame_macro_f1"],
            "edit_score": deployed["edit_score"],
            "bg_fp_rate": deployed["bg_fp_rate"],
            "mixed_accuracy": recomputed_endpoint["mixed_window"]["accuracy"],
            "per_recording_f1_50": {
                row["recording"]: row["deployed"]["f1_50"]
                for row in audit["per_recording"]
            },
            "path": str(path),
        }
        expert_outputs[key] = (probabilities, boundary_probabilities)
    seeds = sorted({key[0] for key in evidence})
    if not seeds or seeds != list(range(seeds[-1] + 1)):
        raise GateError("RGB gate seeds must be contiguous starting at zero")
    expected = {(seed, *key) for seed in seeds for key in REQUIRED}
    if set(evidence) != expected:
        missing = sorted(expected - set(evidence))
        extra = sorted(set(evidence) - expected)
        raise GateError(f"RGB gate report set differs: missing={missing}, extra={extra}")
    for seed in seeds:
        skeleton = expert_outputs[(seed, "ordered_raw", "skeleton")]
        forced = expert_outputs[(seed, "ordered_raw", "forced_missing")]
        if not all(np.array_equal(left, right) for left, right in zip(skeleton, forced)):
            raise GateError("forced-missing class or boundary output differs from skeleton")
    return evidence


def _mean(rows, field):
    return sum(row[field] for row in rows) / len(rows)


def evaluate_gate(evidence):
    seeds = sorted({key[0] for key in evidence})

    def rows(variant, mode):
        return [evidence[(seed, variant, mode)] for seed in seeds]

    skeleton = rows("ordered_raw", "skeleton")
    stateless_rgb = rows("stateless", "rgb")
    stateless_fused = rows("stateless", "fused")
    ordered_rgb = rows("ordered_raw", "rgb")
    ordered_fused = rows("ordered_raw", "fused")
    shuffled_rgb = rows("endpoint_preserving_history_shuffle", "rgb")
    temporal_rgb = rows("temporal_augmented", "rgb")
    derived_shuffle = rows("derived_history_shuffle", "rgb")
    mismatch = rows("ordered_raw", "recording_mismatch_fused")

    deltas = {
        "ordered_vs_stateless_rgb_f1_50": _mean(ordered_rgb, "f1_50") - _mean(stateless_rgb, "f1_50"),
        "ordered_vs_endpoint_history_shuffle_f1_50": _mean(ordered_rgb, "f1_50") - _mean(shuffled_rgb, "f1_50"),
        "ordered_vs_endpoint_history_shuffle_mixed_accuracy": _mean(ordered_rgb, "mixed_accuracy") - _mean(shuffled_rgb, "mixed_accuracy"),
        "ordered_fusion_vs_skeleton_f1_50": _mean(ordered_fused, "f1_50") - _mean(skeleton, "f1_50"),
        "ordered_fusion_vs_stateless_fusion_f1_50": _mean(ordered_fused, "f1_50") - _mean(stateless_fused, "f1_50"),
        "ordered_fusion_vs_skeleton_macro_f1": _mean(ordered_fused, "frame_macro_f1") - _mean(skeleton, "frame_macro_f1"),
        "ordered_fusion_vs_skeleton_edit": _mean(ordered_fused, "edit_score") - _mean(skeleton, "edit_score"),
        "ordered_fusion_vs_skeleton_bg_fp": _mean(ordered_fused, "bg_fp_rate") - _mean(skeleton, "bg_fp_rate"),
        "temporal_augmented_vs_derived_shuffle_rgb_f1_50": _mean(temporal_rgb, "f1_50") - _mean(derived_shuffle, "f1_50"),
        "ordered_fusion_vs_recording_mismatch_f1_50": _mean(ordered_fused, "f1_50") - _mean(mismatch, "f1_50"),
    }
    recording_deltas = {}
    for seed, candidate, baseline in zip(seeds, ordered_fused, skeleton):
        for recording, value in candidate["per_recording_f1_50"].items():
            recording_deltas.setdefault(recording, []).append(
                value - baseline["per_recording_f1_50"][recording]
            )
    per_recording_mean = {
        name: sum(values) / len(values) for name, values in recording_deltas.items()
    }
    nonnegative_fraction = sum(value >= -1e-12 for value in per_recording_mean.values()) / len(per_recording_mean)
    checks = {
        "ordered_beats_stateless_rgb_by_0_01_f1_50": deltas["ordered_vs_stateless_rgb_f1_50"] >= 0.01 - 1e-12,
        "ordered_beats_endpoint_history_shuffle": (
            deltas["ordered_vs_endpoint_history_shuffle_f1_50"] >= 0.005 - 1e-12
            or deltas["ordered_vs_endpoint_history_shuffle_mixed_accuracy"] >= 0.02 - 1e-12
        ),
        "ordered_fusion_beats_skeleton_by_0_01_f1_50": deltas["ordered_fusion_vs_skeleton_f1_50"] >= 0.01 - 1e-12,
        "ordered_fusion_beats_stateless_fusion_by_0_005_f1_50": deltas["ordered_fusion_vs_stateless_fusion_f1_50"] >= 0.005 - 1e-12,
        "macro_f1_regression_at_most_0_005": deltas["ordered_fusion_vs_skeleton_macro_f1"] >= -0.005 - 1e-12,
        "edit_regression_at_most_1_0": deltas["ordered_fusion_vs_skeleton_edit"] >= -1.0 - 1e-12,
        "bg_fp_increase_at_most_0_01": deltas["ordered_fusion_vs_skeleton_bg_fp"] <= 0.01 + 1e-12,
        "nonnegative_on_at_least_3_of_4_recordings": nonnegative_fraction >= 0.75,
        "recording_mismatch_retains_at_most_25_percent_of_fusion_gain": (
            _mean(mismatch, "f1_50") - _mean(skeleton, "f1_50")
            <= 0.25 * deltas["ordered_fusion_vs_skeleton_f1_50"] + 1e-12
        ),
    }
    return {
        "protocol_id": PROTOCOL_ID,
        "seeds": seeds,
        "deltas": deltas,
        "per_recording_mean_f1_50_delta": per_recording_mean,
        "nonnegative_recording_fraction": nonnegative_fraction,
        "checks": checks,
        "passes": all(checks.values()),
        "c2_recording_mismatch_control": "implemented_and_reported",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = evaluate_gate(load_evidence(args.reports))
    if args.out:
        atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Checkpoint C temporal-RGB gate did not pass")
    print("PASS: Checkpoint C temporal-RGB gate")


if __name__ == "__main__":
    main()
