#!/usr/bin/env python3
"""Evaluate the registered clean-development temporal-pooling gate."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch

from har.protocol import PROTOCOL_ID, protocol_contract
from har.stream_audit import atomic_write_json, sha256_file
from har.stream_reporting import endpoint_subset_metrics
from phase17_train_pooling_probe import (
    CONTEXT_BUCKETS,
    MASK_NAMES,
    build_masks,
    evaluate_logits,
    load_artifact,
    selection_masks,
)
from phase17_cache_temporal_tokens import validate_source_run
from har.temporal_pooling import TemporalPoolingHead


VARIANTS = ("global", "endpoint", "endpoint_global", "recency_attention")
SEEDS = (0, 1)


class GateError(ValueError):
    pass


def validate_pooling_history(path: Path, config: dict, report: dict, history: list) -> None:
    epochs = int(config.get("epochs", -1))
    if len(history) != epochs + 1 or epochs < 1:
        raise GateError(f"{path}: pooling run history is incomplete")
    expected_epochs = [-1, *range(epochs)]
    if [row.get("epoch") for row in history] != expected_epochs:
        raise GateError(f"{path}: pooling run history epochs drifted")
    for index, row in enumerate(history):
        required = {"selection_loss", "selection_accuracy", "seconds"}
        if index == 0:
            required.add("initialization")
        else:
            required.update(("train_loss", "train_accuracy"))
        if not required.issubset(row):
            raise GateError(f"{path}: pooling run history row is incomplete")
        numeric = required - {"initialization"}
        if any(
            isinstance(row[name], bool)
            or not isinstance(row[name], (int, float))
            or not math.isfinite(float(row[name]))
            for name in numeric
        ):
            raise GateError(f"{path}: pooling run history is non-finite")
        if not 0 <= float(row["selection_accuracy"]) <= 1:
            raise GateError(f"{path}: pooling selection accuracy is invalid")
    if history[0].get("initialization") != "source_classifier":
        raise GateError(f"{path}: pooling initialization drifted")
    accuracies = np.asarray([row["selection_accuracy"] for row in history])
    best_index = int(accuracies.argmax())
    best_epoch = int(history[best_index]["epoch"])
    best_accuracy = float(accuracies[best_index])
    if (
        config.get("checkpoint_metric") != "selection_endpoint_accuracy"
        or config.get("best_epoch") != best_epoch
        or report.get("best_epoch") != best_epoch
        or not np.isclose(
            float(config.get("best_selection_accuracy", float("nan"))),
            best_accuracy,
            atol=1e-12,
        )
    ):
        raise GateError(f"{path}: pooling checkpoint selection drifted")


def validate_source_provenance(
    path: Path, embedding_config: dict, index: dict, protocol: dict
) -> None:
    source_data = Path(str(embedding_config.get("source_data", ""))).resolve()
    source_run = Path(str(embedding_config.get("source_run", ""))).resolve()
    source_checkpoint = Path(
        str(embedding_config.get("source_checkpoint", ""))
    ).resolve()
    source_config_path = source_run / "config.json"
    if (
        not source_data.is_dir()
        or not source_run.is_dir()
        or source_checkpoint != (source_run / "best.pt").resolve()
        or not source_checkpoint.is_file()
        or not source_config_path.is_file()
        or embedding_config.get("source_checkpoint_sha256")
        != sha256_file(source_checkpoint)
        or embedding_config.get("source_config_sha256")
        != sha256_file(source_config_path)
    ):
        raise GateError(f"{path}: source endpoint files are missing or changed")
    try:
        source_config = validate_source_run(source_run, source_data, index)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise GateError(f"{path}: source endpoint run is invalid: {error}") from error
    if (
        source_config.get("protocol") != protocol
        or int(source_config.get("parameter_count", -1))
        != int(embedding_config.get("source_model_parameter_count", -2))
        or source_config.get("spatial_operator", "stgcn")
        != embedding_config.get("spatial_operator")
    ):
        raise GateError(f"{path}: source endpoint provenance drifted")


def validate_stream_isolation(
    path: Path, train_streams: list[Path], protected_streams: list[Path]
) -> None:
    if (
        len(set(train_streams)) != len(train_streams)
        or len(set(protected_streams)) != len(protected_streams)
        or set(protected_streams).intersection(train_streams)
    ):
        raise GateError(f"{path}: source index aliases protected or duplicate streams")


def load_reports(paths) -> dict[tuple[str, int], dict]:
    reports = {}
    common = None
    common_arrays = None
    for path in paths:
        path = Path(path)
        report = json.loads(path.read_text())
        key = (report.get("variant"), report.get("seed"))
        if key in reports:
            raise GateError(f"duplicate run {key}")
        if key[0] not in VARIANTS or key[1] not in SEEDS:
            raise GateError(f"unexpected variant or seed in {path}")
        config_path = path.parent / "config.json"
        history_path = path.parent / "history.json"
        checkpoint_path = path.parent / "best.pt"
        if not (config_path.is_file() and history_path.is_file() and checkpoint_path.is_file()):
            raise GateError(f"{path}: pooling run is incomplete")
        config = json.loads(config_path.read_text())
        history = json.loads(history_path.read_text())
        if (
            config.get("variant") != key[0]
            or config.get("seed") != key[1]
            or config.get("parameter_count") != report.get("parameter_count")
        ):
            raise GateError(f"{path}: pooling run config or history drifted")
        validate_pooling_history(path, config, report, history)
        if report.get("parameter_count", 100_001) > 100_000:
            raise GateError(f"{key[0]} exceeds the 100K parameter cap")
        token_contract = report.get("provenance", {}).get("token_artifact", {})
        token_path = Path(str(token_contract.get("path", ""))).resolve()
        if not token_path.is_file() or token_contract.get("sha256") != sha256_file(token_path):
            raise GateError(f"{path}: source token artifact is missing or changed")
        token_root = token_path.parent
        (
            embedding_config,
            index,
            partitions,
            _tokens,
            source_labels,
            _boundaries,
            _classifier_weight,
            _classifier_bias,
        ) = load_artifact(token_root)
        protocol = protocol_contract(index)
        validate_source_provenance(path, embedding_config, index, protocol)
        expected_recordings = protocol["selection_recordings"]
        if (
            report.get("protocol_id") != PROTOCOL_ID
            or report.get("protocol") != protocol
            or config.get("protocol") != protocol
            or Path(str(config.get("data", ""))).resolve() != token_root
            or config.get("embedding_config") != embedding_config
            or config.get("token_artifact_sha256") != sha256_file(token_path)
            or report.get("provenance", {}).get("source_checkpoint_sha256")
            != embedding_config.get("source_checkpoint_sha256")
            or report.get("provenance", {}).get("sequence_index_sha256")
            != sha256_file(token_root / "sequence_index.json")
        ):
            raise GateError(f"{path}: exact development provenance drifted")
        source_data = Path(str(embedding_config.get("source_data", ""))).resolve()
        train_streams = [
            (source_data / row["stream"]).resolve()
            for row in index["splits"]["train"]
        ]
        protected_streams = [
            (source_data / row["stream"]).resolve()
            for row in index["splits"]["val"]
        ]
        validate_stream_isolation(path, train_streams, protected_streams)
        for sequence in partitions["selection"]["sequences"]:
            stream_path = (source_data / sequence["stream"]).resolve()
            with np.load(stream_path, allow_pickle=False) as stream:
                if (
                    "recording" not in stream
                    or "split" not in stream
                    or str(np.asarray(stream["recording"]).item()) != sequence["recording"]
                    or str(np.asarray(stream["split"]).item()) != "train"
                ):
                    raise GateError(f"{path}: selection stream identity drifted")
        selection_indices = partitions["selection"]["indices"]
        expected_labels = source_labels[selection_indices]
        expected_context, expected_action, expected_sequences, _ = selection_masks(
            partitions["selection"]["sequences"],
            source_data,
            expected_labels,
            background_id=13,
        )
        expected_context_ids = np.asarray(
            [CONTEXT_BUCKETS.index(value) for value in expected_context],
            dtype=np.uint8,
        )
        artifact = report.get("prediction_artifact", {})
        prediction_path = path.parent / str(artifact.get("path", ""))
        if (
            not prediction_path.is_file()
            or artifact.get("sha256") != sha256_file(prediction_path)
        ):
            raise GateError(f"{path}: prediction artifact is missing or changed")
        required = {
            "class_probabilities",
            "predicted_class_ids",
            "target_class_ids",
            "context_bucket_ids",
            "action_to_action_mask",
            "sequence_starts",
            "sequence_stops",
            "source_sequence_starts",
            "source_sequence_stops",
            "sequence_recordings",
        }
        with np.load(prediction_path, allow_pickle=False) as values:
            if not required.issubset(values.files):
                raise GateError(f"{prediction_path}: incomplete prediction contract")
            probabilities = np.asarray(values["class_probabilities"])
            arrays = {
                name: np.asarray(values[name])
                for name in required - {"class_probabilities", "predicted_class_ids"}
            }
            predictions = np.asarray(values["predicted_class_ids"])
        updates = len(arrays["target_class_ids"])
        if (
            probabilities.shape != (updates, 14)
            or predictions.shape != (updates,)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
            or not np.array_equal(predictions, probabilities.argmax(axis=1))
            or int(artifact.get("updates", -1)) != updates
        ):
            raise GateError(f"{prediction_path}: prediction arrays are misaligned")
        model = TemporalPoolingHead(key[0], num_classes=14)
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except (OSError, RuntimeError, TypeError, ValueError, pickle.UnpicklingError) as error:
            raise GateError(f"{path}: pooling checkpoint is invalid: {error}") from error
        if sum(parameter.numel() for parameter in model.parameters()) != report.get(
            "parameter_count"
        ):
            raise GateError(f"{path}: pooling checkpoint parameter count drifted")
        selection_tokens = torch.from_numpy(_tokens[selection_indices])
        reproduced = torch.softmax(
            evaluate_logits(
                model,
                selection_tokens,
                torch.device("cpu"),
                int(config.get("batch_size", 256)),
            ),
            dim=1,
        ).numpy()
        if not np.allclose(reproduced, probabilities, atol=1e-5, rtol=1e-5):
            raise GateError(
                f"{path}: prediction artifact does not reproduce from best.pt"
            )
        labels = arrays["target_class_ids"]
        context = arrays["context_bucket_ids"]
        expected_grid = {
            "target_class_ids": expected_labels,
            "context_bucket_ids": expected_context_ids,
            "action_to_action_mask": expected_action,
            "sequence_starts": np.asarray([row["start"] for row in expected_sequences]),
            "sequence_stops": np.asarray([row["stop"] for row in expected_sequences]),
            "source_sequence_starts": np.asarray([row["source_start"] for row in expected_sequences]),
            "source_sequence_stops": np.asarray([row["source_stop"] for row in expected_sequences]),
            "sequence_recordings": np.asarray([row["recording"] for row in expected_sequences]),
        }
        if any(not np.array_equal(arrays[name], expected_grid[name]) for name in expected_grid):
            raise GateError(f"{prediction_path}: source labels, masks, or grid drifted")
        masks = build_masks(expected_context, expected_action)
        recomputed = {
            name: endpoint_subset_metrics(labels, predictions, mask, 14)
            for name, mask in masks.items()
        }
        for name, row in recomputed.items():
            reported = report.get("metrics", {}).get(name, {})
            if (
                not {"updates", "accuracy", "macro_f1"}.issubset(reported)
                or reported["updates"] != row["updates"]
                or any(
                (
                    reported[metric] is not None
                    if row[metric] is None
                    else reported[metric] is None
                    or not np.isclose(reported[metric], row[metric], atol=1e-12)
                )
                for metric in ("accuracy", "macro_f1")
                )
            ):
                raise GateError(f"{path}: reported {name} metrics do not reproduce")
        if common_arrays is None:
            common_arrays = arrays
        elif any(
            not np.array_equal(arrays[name], common_arrays[name])
            for name in common_arrays
        ):
            raise GateError("pooling reports use different labels, masks, or update grids")
        recording_names = [
            row.get("recording") for row in report.get("per_recording", [])
        ]
        if len(recording_names) != len(set(recording_names)):
            raise GateError(f"{path}: duplicate per-recording metrics")
        if sorted(recording_names) != sorted(expected_recordings):
            raise GateError(f"{path}: selection recording set drifted")
        report_recordings = {
            row["recording"]: row for row in report["per_recording"]
        }
        for sequence in expected_sequences:
            recorded = report_recordings[sequence["recording"]].get("metrics", {})
            start, stop = sequence["start"], sequence["stop"]
            for name in MASK_NAMES:
                selected = masks[name][start:stop]
                correct = int(np.count_nonzero(
                    predictions[start:stop][selected] == labels[start:stop][selected]
                ))
                total = int(selected.sum())
                expected_row = {
                    "correct": correct,
                    "total": total,
                    "accuracy": correct / total if total else None,
                }
                if recorded.get(name) != expected_row:
                    raise GateError(
                        f"{path}: {sequence['recording']} {name} metrics do not reproduce"
                    )
        current = {
            "protocol": protocol,
            "token": report.get("provenance", {}).get("token_artifact", {}).get("sha256"),
            "checkpoint": report.get("provenance", {}).get("source_checkpoint_sha256"),
            "index": report.get("provenance", {}).get("sequence_index_sha256"),
            "recordings": sorted(recording_names),
        }
        if common is None:
            common = current
        elif current != common:
            raise GateError("pooling reports do not share provenance and recordings")
        for name in ("all", "mixed_window"):
            row = report.get("metrics", {}).get(name, {})
            if row.get("accuracy") is None or row.get("macro_f1") is None:
                raise GateError(f"{path}: missing {name} metrics")
        reports[key] = report
    expected = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    if set(reports) != expected:
        raise GateError(f"pooling gate requires exactly {sorted(expected)}")
    return reports


def evaluate_gate(reports: dict[tuple[str, int], dict]) -> dict:
    candidates = []
    for variant in VARIANTS[1:]:
        seed_rows = []
        recording_deltas: dict[str, list[float]] = {}
        for seed in SEEDS:
            candidate = reports[(variant, seed)]
            baseline = reports[("global", seed)]
            mixed_delta = (
                candidate["metrics"]["mixed_window"]["accuracy"]
                - baseline["metrics"]["mixed_window"]["accuracy"]
            )
            macro_delta = (
                candidate["metrics"]["all"]["macro_f1"]
                - baseline["metrics"]["all"]["macro_f1"]
            )
            seed_rows.append(
                {"seed": seed, "mixed_accuracy_delta": mixed_delta, "endpoint_macro_f1_delta": macro_delta}
            )
            baseline_recordings = {
                row["recording"]: row for row in baseline["per_recording"]
            }
            for row in candidate["per_recording"]:
                recording = row["recording"]
                candidate_value = row["metrics"]["mixed_window"]["accuracy"]
                baseline_value = baseline_recordings[recording]["metrics"]["mixed_window"]["accuracy"]
                if candidate_value is None or baseline_value is None:
                    raise GateError(f"{recording}: mixed-window accuracy is undefined")
                recording_deltas.setdefault(recording, []).append(
                    candidate_value - baseline_value
                )
        mean_mixed = sum(row["mixed_accuracy_delta"] for row in seed_rows) / len(SEEDS)
        mean_macro = sum(row["endpoint_macro_f1_delta"] for row in seed_rows) / len(SEEDS)
        nonnegative = sum(
            sum(values) / len(values) >= -1e-12 for values in recording_deltas.values()
        )
        consistency = nonnegative / len(recording_deltas)
        candidates.append(
            {
                "variant": variant,
                "mean_mixed_accuracy_delta": mean_mixed,
                "mean_endpoint_macro_f1_delta": mean_macro,
                "nonnegative_recording_fraction": consistency,
                "per_seed": seed_rows,
                "per_recording_mean_mixed_delta": {
                    recording: sum(values) / len(values)
                    for recording, values in recording_deltas.items()
                },
                "parameter_count": reports[(variant, 0)]["parameter_count"],
            }
        )
    winner = max(
        candidates,
        key=lambda row: (
            row["mean_mixed_accuracy_delta"],
            row["mean_endpoint_macro_f1_delta"],
            -row["parameter_count"],
        ),
    )
    checks = {
        "mixed_accuracy_delta_at_least_0_02": winner["mean_mixed_accuracy_delta"] >= 0.02 - 1e-12,
        "nonnegative_on_at_least_3_of_4_recordings": winner["nonnegative_recording_fraction"] >= 0.70,
        "endpoint_macro_f1_delta_at_least_minus_0_005": winner["mean_endpoint_macro_f1_delta"] >= -0.005 - 1e-12,
    }
    return {
        "protocol_id": PROTOCOL_ID,
        "variants": list(VARIANTS),
        "seeds": list(SEEDS),
        "candidates": candidates,
        "winner": winner["variant"],
        "checks": checks,
        "passes": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", help="eight selection_report.json files")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = evaluate_gate(load_reports(args.reports))
    if args.out:
        atomic_write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("FAIL: Phase 17 temporal-pooling gate did not pass")
    print("PASS: Phase 17 temporal-pooling gate")


if __name__ == "__main__":
    main()
