#!/usr/bin/env python3
"""Train the registered causal merger under the single-reviewer protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from har.prediction_cache import sha256_file, validate_prediction_cache
from har.reliability_fusion import (
    CausalFactorizedReliabilityStacker,
    factorized_fusion,
    fusion_cross_entropy,
)
from har.target_fusion import TARGET_CLASS_IDS, TARGET_FAMILIES, supported_macro_f1

EXPECTED = {
    "manifest": "f745ff5fa26bdd4cbb441349c84e88b1afc1573fc9594e56dfd1efb4d10ac321",
    "npz": "63193e6bc2ccd54c4f872d1f912522f4469c3429157dd9c99dd0e5ecc4324427",
    "evidence": "45c0753dcf529a1b484aadc2bec13eadffa44524064fe8715252b49626e0b3fd",
    "primary": "293758b8f82c37b9821b65e5b0bc9100b09f1a12a5f85ba212a0d7e675cfaca5",
    "declared_manifest": "006761beb67a3e1205e399276eace0b41befb8a2ed92f5cd3a4d34442223a200",
}
DEFAULT_EPOCHS = (8, 16, 32, 64)
DEFAULT_SEEDS = (7, 19, 31)


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def canonical_digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def verify_inputs(root, protocol_path, expected=EXPECTED):
    root, protocol_path = Path(root), Path(protocol_path)
    paths = {
        "manifest": root / "outputs/oof_prediction_cache_phase32_clean_s0_v2/expert_predictions.manifest.json",
        "npz": root / "outputs/oof_prediction_cache_phase32_clean_s0_v2/expert_predictions.npz",
        "evidence": root / "outputs/g2_public_v3/private/observation_evidence_v1.json",
        "primary": root / "outputs/g2_public_v3/private/completed_observations/primary.json",
    }
    for name, path in paths.items():
        if sha256_file(path) != expected[name]:
            raise ValueError(f"{name} input hash mismatch")
    manifest = json.loads(paths["manifest"].read_text())
    declared = manifest.get("manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    if declared != expected["declared_manifest"] or canonical_digest(unsigned) != declared:
        raise ValueError("cache declared manifest hash mismatch")
    if manifest.get("protected_final_included") is not False:
        raise ValueError("protected-final cache rejected")
    if manifest.get("scientific_provenance_eligible") is not True:
        raise ValueError("rejected cache is not scientifically eligible")
    if manifest.get("merger_training_justified") is not False:
        raise ValueError("accepted immutable cache safety state drifted")
    if manifest.get("npz_sha256") != expected["npz"] or manifest.get("rows") != 3357:
        raise ValueError("cache payload binding or row count drifted")
    if set(manifest.get("expert_influence_subjects_by_fold", {})) != {"held_P15", "held_P16"}:
        raise ValueError("cache held-fold contract drifted")
    protocol = json.loads(protocol_path.read_text())
    required = {
        "single_reviewer_waiver": True,
        "user_training_authorized": True,
        "merger_training_justified": True,
        "protected_final_accessed": False,
    }
    if any(protocol.get(key) is not value for key, value in required.items()):
        raise ValueError("single-reviewer protocol does not authorize this run")
    bindings = protocol.get("accepted_inputs", {})
    protocol_hashes = {
        "manifest": bindings.get("expert_predictions_manifest", {}).get("sha256"),
        "npz": bindings.get("expert_predictions_npz", {}).get("sha256"),
        "evidence": bindings.get("observation_evidence", {}).get("sha256"),
        "primary": bindings.get("primary_observations", {}).get("sha256"),
    }
    if protocol_hashes != {key: expected[key] for key in protocol_hashes}:
        raise ValueError("protocol input bindings drifted")
    return paths, manifest, protocol


def softmax(logits):
    values = logits.astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    result = np.exp(values)
    return (result / result.sum(axis=1, keepdims=True)).astype(np.float32)


def load_accepted_cache(paths, manifest):
    # This is deliberately the first NPZ open: hashes and manifest flags are checked above.
    with np.load(paths["npz"], allow_pickle=False) as values:
        arrays = {name: np.asarray(values[name]) for name in values.files}
    validate_prediction_cache(arrays, manifest)
    if set(np.unique(arrays["subject"]).tolist()) != {"P15", "P16"}:
        raise ValueError("cache contains subjects outside P15/P16")
    return arrays


def recording_slices(recordings):
    recordings = np.asarray(recordings).astype(str)
    result = []
    start = 0
    while start < len(recordings):
        stop = start + 1
        while stop < len(recordings) and recordings[stop] == recordings[start]:
            stop += 1
        if recordings[start] in recordings[:start] or recordings[start] in recordings[stop:]:
            raise ValueError("recording rows must be contiguous")
        result.append((recordings[start], np.arange(start, stop)))
        start = stop
    return result


def subject_disjoint_folds(subjects):
    values = set(np.asarray(subjects).astype(str).tolist())
    if values != {"P15", "P16"}:
        raise ValueError("subject-disjoint training requires exactly P15 and P16")
    return (("P15", "P16"), ("P16", "P15"))


def inner_recording_split(subject, recordings):
    names = sorted(set(np.asarray(recordings).astype(str).tolist()))
    names = [name for name in names if name.startswith(f"{subject}_")]
    if len(names) < 2:
        raise ValueError("inner selection requires two training-subject recordings")
    return tuple(names[:-1]), (names[-1],)


def boundary_signal(skeleton, recordings):
    result = np.zeros(len(skeleton), np.float32)
    for _, rows in recording_slices(recordings):
        if len(rows) > 1:
            result[rows[1:]] = 0.5 * np.abs(skeleton[rows[1:]] - skeleton[rows[:-1]]).sum(1)
    return np.clip(result, 0, 1)


def sequence_tensors(data, rows, object_override=None, availability=None, fresh=None):
    obj = data["object"] if object_override is None else object_override
    available = data["available"] if availability is None else availability
    freshness = data["fresh"] if fresh is None else fresh
    return (
        torch.from_numpy(data["skeleton"][rows]).unsqueeze(0),
        torch.from_numpy(obj[rows]).unsqueeze(0),
        torch.from_numpy(data["boundary"][rows]).unsqueeze(0),
        torch.from_numpy(available[rows]).unsqueeze(0),
        torch.from_numpy(freshness[rows]).unsqueeze(0),
        torch.from_numpy(data["quality"][rows]).unsqueeze(0),
    )


def train_model(data, recordings, epochs, seed, learning_rate=0.003):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = CausalFactorizedReliabilityStacker(TARGET_FAMILIES)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    sequences = [(name, rows) for name, rows in recording_slices(data["recording"]) if name in recordings]
    if not sequences:
        raise ValueError("training selection has no recordings")
    target_ids = torch.tensor(TARGET_CLASS_IDS)
    model.train()
    for _ in range(epochs):
        for _, rows in sequences:
            inputs = sequence_tensors(data, rows)
            labels = torch.from_numpy(data["label"][rows])
            selected = torch.isin(labels, target_ids)
            optimizer.zero_grad(set_to_none=True)
            fused = model(*inputs)[0].squeeze(0)
            loss = fusion_cross_entropy(fused[selected], labels[selected])
            loss.backward()
            optimizer.step()
    return model


def predict(model, data, recordings, object_override=None, availability=None, fresh=None):
    output = np.empty_like(data["skeleton"])
    covered = np.zeros(len(output), bool)
    model.eval()
    with torch.no_grad():
        for name, rows in recording_slices(data["recording"]):
            if name not in recordings:
                continue
            output[rows] = model(*sequence_tensors(
                data, rows, object_override=object_override, availability=availability, fresh=fresh
            ))[0].squeeze(0).numpy()
            covered[rows] = True
    return output[covered], np.flatnonzero(covered)


def metric_set(labels, probabilities):
    predictions = probabilities.argmax(1)
    target = np.isin(labels, TARGET_CLASS_IDS)
    if not target.any():
        raise ValueError("metrics require target-class rows")
    return {
        "rows": int(len(labels)),
        "accuracy": float(np.mean(predictions == labels)),
        "macro_f1": supported_macro_f1(labels, predictions, range(probabilities.shape[1])),
        "target_rows": int(target.sum()),
        "target_accuracy": float(np.mean(predictions[target] == labels[target])),
        "target_macro_f1_supported": supported_macro_f1(labels[target], predictions[target]),
    }


def select_candidate(data, train_subject, epochs=DEFAULT_EPOCHS, seeds=DEFAULT_SEEDS):
    inner_train, inner_val = inner_recording_split(train_subject, data["recording"])
    candidates = []
    for seed in seeds:
        model = None
        completed = 0
        for candidate_epoch in epochs:
            # Retraining makes every candidate independently deterministic.
            model = train_model(data, inner_train, candidate_epoch, seed)
            probabilities, rows = predict(model, data, inner_val)
            metrics = metric_set(data["label"][rows], probabilities)
            candidates.append({
                "seed": seed, "epochs": candidate_epoch, "validation": metrics,
                "inner_train_recordings": list(inner_train),
                "inner_validation_recordings": list(inner_val),
            })
            completed = candidate_epoch
        assert completed == epochs[-1]
    chosen = max(candidates, key=lambda row: (
        row["validation"]["target_accuracy"],
        row["validation"]["target_macro_f1_supported"],
        -row["epochs"], -row["seed"],
    ))
    return chosen, candidates


def fixed_average(skeleton, obj):
    with torch.no_grad():
        return factorized_fusion(
            torch.from_numpy(skeleton), torch.from_numpy(obj), TARGET_FAMILIES, 0.5
        ).numpy()


def wrong_object_control(data, rows):
    result = data["object"].copy()
    labels = data["label"]
    for family in TARGET_FAMILIES:
        for target, opposite in (family, family[::-1]):
            destination = rows[labels[rows] == target]
            candidates = rows[labels[rows] == opposite]
            if len(destination) and not len(candidates):
                raise ValueError("wrong-object control lacks opposite-class rows")
            if len(destination):
                result[destination] = data["object"][np.resize(candidates, len(destination))]
    return result


def shuffled_within_recording(values, recordings):
    result = values.copy()
    for _, rows in recording_slices(recordings):
        if len(rows) > 1:
            result[rows] = values[np.roll(rows, 1)]
    return result


def promotion_policy(learned, skeleton, average, per_direction):
    beats_skeleton = learned["target_accuracy"] > skeleton["target_accuracy"]
    beats_average = learned["target_accuracy"] > average["target_accuracy"]
    macro_delta = learned["target_macro_f1_supported"] - max(
        skeleton["target_macro_f1_supported"], average["target_macro_f1_supported"]
    )
    consistent = all(
        fold["learned"]["target_accuracy"] > fold["fixed_average"]["target_accuracy"]
        and fold["learned"]["target_accuracy"] > fold["skeleton"]["target_accuracy"]
        for fold in per_direction
    )
    return {
        "promotion": bool(beats_skeleton and beats_average),
        "accuracy_candidate": bool(beats_skeleton and beats_average),
        "macro_f1_tradeoff": bool(beats_skeleton and beats_average and macro_delta < 0),
        "beats_skeleton_target_accuracy": bool(beats_skeleton),
        "beats_fixed_average_target_accuracy": bool(beats_average),
        "target_macro_f1_delta_vs_best_baseline": float(macro_delta),
        "per_subject_consistent": bool(consistent),
        "rule": "pooled subject-disjoint target accuracy must exceed skeleton and fixed average",
    }


def deterministic_npz(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            payload = BytesIO()
            np.lib.format.write_array(payload, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload.getvalue())


def checkpoint(path, model, metadata):
    torch.save({"architecture": "CausalFactorizedReliabilityStacker", "metadata": metadata,
                "state_dict": model.state_dict()}, path)


def run(root, protocol_path, out, epochs=DEFAULT_EPOCHS, seeds=DEFAULT_SEEDS):
    started = time.monotonic()
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError("output directory must be absent")
    paths, manifest, protocol = verify_inputs(root, protocol_path)
    arrays = load_accepted_cache(paths, manifest)
    data = {
        "subject": arrays["subject"].astype(str),
        "recording": arrays["recording"].astype(str),
        "label": arrays["label"].astype(np.int64),
        "skeleton": softmax(arrays["skeleton_calibrated_logits"]),
        "object": softmax(arrays["object_calibrated_logits"]),
        "available": arrays["object_available"].astype(bool),
        "fresh": arrays["object_fresh"].astype(bool),
        "quality": arrays["object_quality"].astype(np.float32),
    }
    data["boundary"] = boundary_signal(data["skeleton"], data["recording"])
    out.mkdir(parents=False)
    protocol_binding = {
        "schema": "har_learned_merger_protocol_binding", "schema_version": 1,
        "protocol_path": str(Path(protocol_path).relative_to(root)),
        "protocol_sha256": sha256_file(protocol_path),
        "protected_final_accessed": False,
    }
    (out / "protocol_binding.json").write_bytes(canonical_json(protocol_binding))
    prediction_parts, fold_reports = [], []
    for train_subject, evaluation_subject in subject_disjoint_folds(data["subject"]):
        chosen, candidates = select_candidate(data, train_subject, epochs, seeds)
        train_recordings = sorted(set(data["recording"][data["subject"] == train_subject].tolist()))
        evaluation_recordings = sorted(set(data["recording"][data["subject"] == evaluation_subject].tolist()))
        model = train_model(data, train_recordings, chosen["epochs"], chosen["seed"])
        learned, rows = predict(model, data, evaluation_recordings)
        skeleton = data["skeleton"][rows]
        average = fixed_average(skeleton, data["object"][rows])
        wrong = wrong_object_control(data, rows)
        shuffled = shuffled_within_recording(data["object"], data["recording"])
        controls, control_probabilities = {}, {}
        for name, override, available, fresh in (
            ("wrong_object", wrong, None, None),
            ("within_recording_shuffled_object", shuffled, None, None),
            ("missing_object", None, np.zeros(len(data["label"]), bool), None),
            ("stale_object", None, None, np.zeros(len(data["label"]), bool)),
        ):
            probabilities, control_rows = predict(
                model, data, evaluation_recordings, object_override=override,
                availability=available, fresh=fresh,
            )
            assert np.array_equal(rows, control_rows)
            controls[name] = metric_set(data["label"][rows], probabilities)
            control_probabilities[name] = probabilities
            if name in {"missing_object", "stale_object"}:
                controls[name]["exact_skeleton_fallback"] = bool(np.array_equal(probabilities, skeleton))
        fold = {
            "train_subject": train_subject, "evaluation_subject": evaluation_subject,
            "checkpoint_selection_subjects": [train_subject],
            "checkpoint_selection_recordings": chosen["inner_validation_recordings"],
            "evaluation_subject_used_for_selection": False,
            "chosen": chosen,
            "learned": metric_set(data["label"][rows], learned),
            "fixed_average": metric_set(data["label"][rows], average),
            "skeleton": metric_set(data["label"][rows], skeleton),
            "controls": controls,
        }
        fold_reports.append(fold)
        checkpoint(out / f"fold_train_{train_subject}_eval_{evaluation_subject}.pt", model, {
            "role": "cross_subject_fold", "train_subject": train_subject,
            "evaluation_subject": evaluation_subject, "selection": chosen,
            "protected_final_accessed": False,
        })
        prediction_parts.append({
            "row_index": rows, "label": data["label"][rows], "subject": data["subject"][rows],
            "recording": data["recording"][rows], "learned_probabilities": learned,
            "fixed_average_probabilities": average, "skeleton_probabilities": skeleton,
            **{
                f"control_{name}_probabilities": probabilities
                for name, probabilities in control_probabilities.items()
            },
        })
    merged = {name: np.concatenate([part[name] for part in prediction_parts])
              for name in prediction_parts[0]}
    order = np.argsort(merged["row_index"])
    merged = {name: value[order] for name, value in merged.items()}
    deterministic_npz(out / "cross_subject_predictions.npz", merged)
    pooled = {
        name: metric_set(merged["label"], merged[f"{name}_probabilities"])
        for name in ("learned", "fixed_average", "skeleton")
    }
    pooled_controls = {}
    for control in fold_reports[0]["controls"]:
        pooled_controls[control] = metric_set(
            merged["label"], merged[f"control_{control}_probabilities"]
        )
        if control in {"missing_object", "stale_object"}:
            pooled_controls[control]["exact_skeleton_fallback"] = all(
                fold["controls"][control]["exact_skeleton_fallback"] for fold in fold_reports
            )
    decision = promotion_policy(
        pooled["learned"], pooled["skeleton"], pooled["fixed_average"], fold_reports
    )
    chosen_epochs = sorted(fold["chosen"]["epochs"] for fold in fold_reports)
    deployment_epochs = chosen_epochs[len(chosen_epochs) // 2]
    deployment_seed = min(fold["chosen"]["seed"] for fold in fold_reports)
    final_model = train_model(
        data, sorted(set(data["recording"].tolist())), deployment_epochs, deployment_seed
    )
    checkpoint(out / "deployment_candidate.pt", final_model, {
        "role": "deployment_candidate_without_external_test",
        "training_subjects": ["P15", "P16"], "epochs": deployment_epochs,
        "seed": deployment_seed, "policy": "upper_median_fold_selected_epochs_and_min_selected_seed",
        "protected_final_accessed": False,
    })
    report = {
        "schema": "har_single_reviewer_learned_merger_report", "schema_version": 1,
        "status": "training_completed", "training_completed": True,
        "evidence_scope": "P15/P16 subject-disjoint cross-evaluation only",
        "protected_final_accessed": False,
        "architecture": "CausalFactorizedReliabilityStacker_registered_unchanged",
        "selection_objective": ["target_accuracy", "target_macro_f1_supported"],
        "folds": fold_reports, "pooled": pooled, "pooled_controls": pooled_controls,
        "promotion_decision": decision,
        "deployment_checkpoint": {
            "status": "deployment_candidate_without_external_test",
            "training_subjects": ["P15", "P16"], "epochs": deployment_epochs,
            "seed": deployment_seed,
        },
        "limitations": [
            "No independent inter-rater agreement estimate is available.",
            "Only two development subjects are available for cross-subject evaluation.",
            "The deployment checkpoint has no external-subject or protected-final evaluation.",
            "Object quality is the manifested binary availability-and-freshness conjunction, not an independent detector score.",
        ],
        "runtime_seconds": float(time.monotonic() - started),
    }
    (out / "report.json").write_bytes(canonical_json(report))
    artifact_names = sorted(path.name for path in out.iterdir() if path.name != "manifest.json")
    output_hashes = {name: sha256_file(out / name) for name in artifact_names}
    run_manifest = {
        "schema": "har_single_reviewer_learned_merger_manifest", "schema_version": 1,
        "inputs": {name: expected for name, expected in EXPECTED.items()},
        "outputs": output_hashes, "protected_final_accessed": False,
        "runtime_python": os.path.realpath(os.sys.executable),
    }
    run_manifest["manifest_sha256"] = canonical_digest(run_manifest)
    (out / "manifest.json").write_bytes(canonical_json(run_manifest))
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--protocol", default="configs/learned_merger_single_reviewer_protocol_v2.json")
    parser.add_argument("--out", default="outputs/learned_merger_single_reviewer_20260731")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    report = run(root, root / args.protocol, root / args.out)
    print(json.dumps({
        "status": report["status"], "runtime_seconds": report["runtime_seconds"],
        "promotion_decision": report["promotion_decision"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
