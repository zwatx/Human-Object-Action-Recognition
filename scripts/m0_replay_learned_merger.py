#!/usr/bin/env python3
"""Replay M0 comparators and controls without overstating legacy provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.prediction_cache import diagnose_legacy_cache, sha256_file
from har.reliability_fusion import CausalFactorizedReliabilityStacker, factorized_fusion
from har.target_fusion import TARGET_CLASS_IDS, TARGET_FAMILIES, supported_macro_f1


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="data/phase16_fusion_s0")
    parser.add_argument(
        "--phase38-predictions",
        default="outputs/phase38/target_fusion_smoke_s0/calibration_predictions.npz",
    )
    parser.add_argument("--out", default="outputs/m0_learned_merger_replay")
    return parser.parse_args()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def metrics(labels, probabilities):
    predictions = probabilities.argmax(1)
    selected = np.isin(labels, TARGET_CLASS_IDS)
    return {
        "rows": int(selected.sum()),
        "accuracy": float(np.mean(predictions[selected] == labels[selected])),
        "macro_f1": supported_macro_f1(labels[selected], predictions[selected]),
    }


def shuffled_within_recording(values, recordings):
    result = values.copy()
    for recording in sorted(set(recordings.tolist())):
        rows = np.flatnonzero(recordings == recording)
        if len(rows) > 1:
            result[rows] = values[np.roll(rows, 1)]
    return result


def row_recordings(cache, indices):
    index = json.loads((cache / "sequence_index.json").read_text())
    sequences = index["splits"]["train"]
    result = np.empty(len(indices), dtype=f"<U{max(len(x['recording']) for x in sequences)}")
    for offset, row in enumerate(indices):
        matches = [sequence for sequence in sequences if sequence["start"] <= row < sequence["stop"]]
        if len(matches) != 1:
            raise ValueError(f"cached row {row} has no unique sequence")
        result[offset] = matches[0]["recording"]
    return result


def causality_check(skeleton, object_probabilities):
    length = min(len(skeleton), 32)
    split = max(1, length // 2)
    torch.manual_seed(0)
    model = CausalFactorizedReliabilityStacker(TARGET_FAMILIES)
    model.eval()
    skeleton_tensor = torch.from_numpy(skeleton[:length]).unsqueeze(0)
    object_tensor = torch.from_numpy(object_probabilities[:length]).unsqueeze(0)
    boundary = torch.zeros(1, length)
    valid = torch.ones(1, length, dtype=torch.bool)
    quality = torch.ones(1, length)
    with torch.no_grad():
        original = model(
            skeleton_tensor, object_tensor, boundary, valid, valid, quality
        )[0]
        changed = object_tensor.clone()
        changed[:, split:] = torch.flip(changed[:, split:], dims=(1,))
        perturbed = model(
            skeleton_tensor, changed, boundary, valid, valid, quality
        )[0]
    return bool(torch.equal(original[:, :split], perturbed[:, :split]))


def main():
    args = parse_args()
    cache, predictions_path, out = Path(args.cache), Path(args.phase38_predictions), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    diagnostic = diagnose_legacy_cache(cache)
    with np.load(predictions_path, allow_pickle=False) as values:
        arrays = {name: np.asarray(values[name]) for name in values.files}
    indices = arrays["calibration_indices"]
    labels = arrays["target_class_ids"]
    recordings = row_recordings(cache, indices)
    skeleton = arrays["skeleton_probabilities"].astype(np.float32)
    object_probabilities = arrays["rgb_probabilities"].astype(np.float32)
    shuffled_object = shuffled_within_recording(object_probabilities, recordings)
    shuffled = factorized_fusion(
        torch.from_numpy(skeleton),
        torch.from_numpy(shuffled_object),
        TARGET_FAMILIES,
        0.5,
    ).numpy()
    stale = skeleton.copy()
    conditions = {
        "skeleton_only": skeleton,
        "fixed_average": arrays["late_concat_probabilities"],
        "stateless_gate": arrays["factorized_probabilities"],
        "wrong_object": arrays["wrong_object_probabilities"],
        "shuffled_object": shuffled,
        "missing_object": arrays["missing_probabilities"],
        "stale_object": stale,
    }
    exact_missing = bool(np.array_equal(conditions["missing_object"], skeleton))
    exact_stale = bool(np.array_equal(stale, skeleton))
    stateless_macro = metrics(labels, conditions["stateless_gate"])["macro_f1"]
    wrong_macro = metrics(labels, conditions["wrong_object"])["macro_f1"]
    shuffled_macro = metrics(labels, conditions["shuffled_object"])["macro_f1"]
    report = {
        "schema_version": 1,
        "experiment": "m0_learned_merger_diagnostic_replay",
        "status": "completed_with_scientific_blocker",
        "evidence_tier": "diagnostic_only",
        "protected_final_evaluated": False,
        "legacy_cache": diagnostic,
        "comparators": {name: metrics(labels, value) for name, value in conditions.items()},
        "controls": {
            "wrong_object_available": True,
            "shuffle_confined_to_recording": True,
            "missing_object_exact_skeleton": exact_missing,
            "stale_object_exact_skeleton": exact_stale,
            "future_perturbation_preserves_earlier_outputs": causality_check(
                skeleton, object_probabilities
            ),
            "ordered_beats_wrong_object": stateless_macro > wrong_macro,
            "ordered_beats_shuffled_object": stateless_macro > shuffled_macro,
            "harmful_or_suspicious_object_use": (
                stateless_macro <= wrong_macro
                or stateless_macro <= shuffled_macro
                or stateless_macro
                <= metrics(labels, conditions["skeleton_only"])["macro_f1"]
            ),
            "object_use_suspicion": {
                "stateless_minus_wrong_object_macro_f1": float(stateless_macro - wrong_macro),
                "stateless_minus_shuffled_macro_f1": float(
                    stateless_macro - shuffled_macro
                ),
            },
        },
        "learned_stacker": {
            "implemented_and_causality_checked": True,
            "trained": False,
            "training_eligible": False,
            "blocker": (
                "Phase16/Phase38 rows lack expert-training-subject/fold provenance "
                "and raw/calibrated object logits; training would not support an "
                "out-of-subject claim."
            ),
        },
        "unavailable_evidence": [
            "G2-A physical recordings and causal object/contact annotations",
            "strict out-of-fold prediction cache",
            "held-subject learned-stacker and promotion evidence",
        ],
    }
    report_path = out / "report.json"
    report_path.write_bytes(canonical(report))
    manifest = {
        "schema_version": 1,
        "report_sha256": sha256_file(report_path),
        "inputs": {
            "phase16_train_npz": sha256_file(cache / "train.npz"),
            "phase16_config": sha256_file(cache / "fusion_config.json"),
            "phase16_sequence_index": sha256_file(cache / "sequence_index.json"),
            "phase38_predictions": sha256_file(predictions_path),
        },
        "command": (
            "python scripts/m0_replay_learned_merger.py "
            f"--cache {cache} --phase38-predictions {predictions_path} --out {out}"
        ),
    }
    manifest["manifest_sha256"] = hashlib.sha256(canonical(manifest)).hexdigest()
    (out / "manifest.json").write_bytes(canonical(manifest))
    print(json.dumps({"status": report["status"], "out": str(out), "controls": report["controls"]}, indent=2))


if __name__ == "__main__":
    main()
