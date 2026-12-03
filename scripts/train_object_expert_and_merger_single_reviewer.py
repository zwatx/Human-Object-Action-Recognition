#!/usr/bin/env python3
"""Preregistered frozen-DINO object expert correction and conditional merger run."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from har.target_fusion import TARGET_CLASS_IDS, supported_macro_f1  # noqa: E402
import train_full_class_merger_single_reviewer as merger_base  # noqa: E402

EXPECTED_PROTOCOL_SHA256 = "0b2daee50925ec1778a18c38d05190066b0320de492011ecda9c6ab74f61458e"
TARGET_IDS = np.asarray([2, 3, 8, 9], dtype=np.int64)
FIT_SUBJECTS = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
CALIBRATION_SUBJECTS = ("P13", "P14")
HELD_SUBJECTS = ("P15", "P16")
FORBIDDEN_EXACT_PATHS = {
    "outputs/oof_prediction_cache_phase38_s0",
    "outputs/oof_prediction_cache_phase32_clean_s0",
}
AUTHORIZATION_ONLY_INPUTS = {
    "primary_observations_authorization_only",
    "observation_evidence_authorization_only",
    "rejected_full_class_report",
    "rejected_full_class_predictions",
}
MERGED_FEATURE_SETS = merger_base.MERGED_FEATURE_SETS


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def canonical_digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: np.asarray(values[name]) for name in values.files}


def verify_protocol_and_inputs(root, protocol_path, expected_hash=EXPECTED_PROTOCOL_SHA256):
    root, protocol_path = Path(root), Path(protocol_path)
    if sha256_file(protocol_path) != expected_hash:
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    required = {
        "immutable_preregistration": True,
        "protected_final_accessed": False,
        "sole_reviewer_waiver": True,
        "user_training_authorized": True,
        "user_merger_training_authorized": True,
    }
    if any(protocol.get(key) is not value for key, value in required.items()):
        raise ValueError("protocol safety or authorization flag mismatch")
    role_sets = [set(protocol["roles"][name]) for name in (
        "object_fit_subjects",
        "object_calibration_and_selection_subjects",
        "strict_cache_and_merger_evaluation_subjects",
    )]
    if any(a & b for index, a in enumerate(role_sets) for b in role_sets[index + 1:]):
        raise ValueError("subject role overlap")
    paths = {}
    for name, binding in protocol["accepted_inputs"].items():
        relative = binding["path"]
        normalized = relative.rstrip("/")
        if normalized in FORBIDDEN_EXACT_PATHS or "protected_final" in relative or "protected-final" in relative:
            raise ValueError(f"forbidden runtime input: {relative}")
        path = root / relative
        if sha256_file(path) != binding["sha256"]:
            raise ValueError(f"{name} input hash mismatch")
        paths[name] = path
    manifest = json.loads(paths["accepted_strict_cache_manifest"].read_text())
    unsigned = dict(manifest)
    declared = unsigned.pop("manifest_sha256", None)
    expected_declared = protocol["accepted_inputs"]["accepted_strict_cache_manifest"]["declared_manifest_sha256"]
    if declared != expected_declared or canonical_digest(unsigned) != declared:
        raise ValueError("accepted cache manifest declaration mismatch")
    if manifest.get("protected_final_included") is not False:
        raise ValueError("protected-final cache rejected")
    if manifest.get("scientific_provenance_eligible") is not True:
        raise ValueError("cache is not scientifically eligible")
    if manifest.get("rows") != 3357 or manifest.get("npz_sha256") != sha256_file(paths["accepted_strict_cache_npz"]):
        raise ValueError("accepted cache payload binding drift")
    return protocol, paths, manifest


def derive_row_metadata(sequence_index, row_count):
    recordings = np.empty(row_count, dtype="<U7")
    subjects = np.empty(row_count, dtype="<U3")
    coverage = np.zeros(row_count, dtype=np.int8)
    entries = sequence_index["splits"]["train"]
    for entry in entries:
        start, stop = int(entry["start"]), int(entry["stop"])
        if start < 0 or stop > row_count or stop <= start:
            raise ValueError("invalid sequence-index range")
        recordings[start:stop] = entry["recording"]
        subjects[start:stop] = entry["recording"].split("_", 1)[0]
        coverage[start:stop] += 1
    if not np.all(coverage == 1):
        raise ValueError("sequence-index coverage is not exact")
    return recordings, subjects, {entry["recording"]: entry for entry in entries}


def object_candidates(protocol):
    grid = protocol["object_expert"]["candidate_grid"]
    return [
        {"C": float(c_value), "class_weight": class_weight, "seed": int(seed)}
        for c_value in grid["C"]
        for class_weight in grid["class_weight"]
        for seed in grid["seed"]
    ]


def fit_object(features, labels, candidate, protocol):
    settings = protocol["object_expert"]["candidate_grid"]["pipeline"]
    maximum = settings["logistic_regression"]["max_iter"]
    model = Pipeline([
        ("scale", StandardScaler(**settings["standard_scaler"])),
        ("logistic", LogisticRegression(
            C=candidate["C"],
            class_weight=candidate["class_weight"],
            solver=settings["logistic_regression"]["solver"],
            penalty=settings["logistic_regression"]["penalty"],
            max_iter=maximum,
            tol=settings["logistic_regression"]["tol"],
            random_state=candidate["seed"],
        )),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    converged = converged and bool(np.all(model.named_steps["logistic"].n_iter_ < maximum))
    return model, converged


def object_predictions(model, features):
    local = model.predict(features).astype(np.int64)
    if not set(local).issubset(set(TARGET_IDS.tolist())):
        raise ValueError("object model emitted an unregistered class")
    return local


def target_metric_set(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    return {
        "rows": int(len(labels)),
        "target_accuracy": float(np.mean(labels == predictions)),
        "target_supported_macro_f1": float(supported_macro_f1(labels, predictions, TARGET_IDS)),
    }


def object_selection_key(candidate, metrics):
    return (
        metrics["target_accuracy"],
        metrics["target_supported_macro_f1"],
        metrics["worst_subject_target_accuracy"],
        -candidate["C"],
        candidate["class_weight"] is None,
        -candidate["seed"],
    )


def shuffled_within_recording(features, recordings, rows, seed=7):
    result = np.asarray(features).copy()
    generator = np.random.default_rng(seed)
    for recording in sorted(set(recordings[rows])):
        group = rows[recordings[rows] == recording]
        if len(group) > 1:
            result[group] = features[generator.permutation(group)]
    return result


def wrong_opposite_features(features, labels, rows):
    result = np.asarray(features).copy()
    mapping = {2: 3, 3: 2, 8: 9, 9: 8}
    for target, opposite in mapping.items():
        destination = rows[labels[rows] == target]
        source = rows[labels[rows] == opposite]
        if len(destination) and len(source):
            result[destination] = features[np.resize(source, len(destination))]
    return result


def write_pipeline(path, model, metadata):
    with Path(path).open("wb") as stream:
        pickle.dump({"metadata": metadata, "pipeline": model}, stream, protocol=4)


def finalize_manifest(directory, schema, protocol, extra=None):
    outputs = {
        path.name: sha256_file(path)
        for path in sorted(Path(directory).iterdir())
        if path.name != "manifest.json"
    }
    manifest = {
        "schema": schema,
        "schema_version": 1,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "outputs": outputs,
        "protected_final_accessed": False,
        **(extra or {}),
    }
    manifest["manifest_sha256"] = canonical_digest(manifest)
    (Path(directory) / "manifest.json").write_bytes(canonical_json(manifest))
    return manifest


def run_object(root, protocol, paths, output_directory):
    arrays = load_npz(paths["phase16_train"])
    required = {"rgb_features", "y"}
    if not required.issubset(arrays):
        raise ValueError("phase16 train schema missing object inputs")
    if arrays["rgb_features"].shape != (len(arrays["y"]), 768):
        raise ValueError("frozen DINO feature shape drift")
    sequence_index = json.loads(paths["phase16_sequence_index"].read_text())
    recordings, subjects, ranges = derive_row_metadata(sequence_index, len(arrays["y"]))
    labels = arrays["y"].astype(np.int64)
    target = np.isin(labels, TARGET_IDS)
    fit = np.flatnonzero(target & np.isin(subjects, FIT_SUBJECTS))
    calibration = np.flatnonzero(target & np.isin(subjects, CALIBRATION_SUBJECTS))
    held = np.flatnonzero(target & np.isin(subjects, HELD_SUBJECTS))
    if set(labels[fit]) != set(TARGET_IDS) or set(labels[calibration]) != set(TARGET_IDS):
        raise ValueError("missing target class in fit or calibration")
    results, selected, selected_model, selected_converged = [], None, None, False
    for candidate in object_candidates(protocol):
        model, converged = fit_object(arrays["rgb_features"][fit], labels[fit], candidate, protocol)
        predictions = object_predictions(model, arrays["rgb_features"][calibration])
        metrics = target_metric_set(labels[calibration], predictions)
        per_subject = {
            subject: target_metric_set(
                labels[calibration[subjects[calibration] == subject]],
                predictions[subjects[calibration] == subject],
            )
            for subject in CALIBRATION_SUBJECTS
        }
        metrics["worst_subject_target_accuracy"] = min(
            value["target_accuracy"] for value in per_subject.values()
        )
        row = {"candidate": candidate, "metrics": metrics, "per_subject": per_subject, "converged": converged}
        results.append(row)
        if selected is None or object_selection_key(candidate, metrics) > object_selection_key(
            selected["candidate"], selected["metrics"]
        ):
            selected, selected_model, selected_converged = row, model, converged
    ordered = object_predictions(selected_model, arrays["rgb_features"][calibration])
    shuffled_features = shuffled_within_recording(arrays["rgb_features"], recordings, calibration)
    shuffled = object_predictions(selected_model, shuffled_features[calibration])
    wrong_features = wrong_opposite_features(arrays["rgb_features"], labels, calibration)
    wrong = object_predictions(selected_model, wrong_features[calibration])
    ordered_metrics = target_metric_set(labels[calibration], ordered)
    shuffled_metrics = target_metric_set(labels[calibration], shuffled)
    wrong_metrics = target_metric_set(labels[calibration], wrong)
    per_subject = selected["per_subject"]
    gate_checks = {
        "target_accuracy_at_least_0.80": ordered_metrics["target_accuracy"] >= 0.80,
        "supported_macro_f1_at_least_0.75": ordered_metrics["target_supported_macro_f1"] >= 0.75,
        "each_subject_accuracy_at_least_0.65": all(v["target_accuracy"] >= 0.65 for v in per_subject.values()),
        "ordered_strictly_above_shuffled": ordered_metrics["target_accuracy"] > shuffled_metrics["target_accuracy"],
        "ordered_strictly_above_wrong_opposite": ordered_metrics["target_accuracy"] > wrong_metrics["target_accuracy"],
        "all_four_target_classes_present": set(labels[fit]) == set(TARGET_IDS) and set(labels[calibration]) == set(TARGET_IDS),
        "optimizer_converged": selected_converged,
    }
    gate_passed = all(gate_checks.values())
    refit_rows = np.concatenate((fit, calibration))
    refit_model, refit_converged = fit_object(
        arrays["rgb_features"][refit_rows], labels[refit_rows], selected["candidate"], protocol
    )
    if not refit_converged:
        gate_passed = False
        gate_checks["refit_optimizer_converged"] = False
    output_directory.mkdir(parents=False)
    write_pipeline(output_directory / "selected_pre_refit_pipeline.pkl", selected_model, {
        "candidate": selected["candidate"], "fit_subjects": list(FIT_SUBJECTS),
        "calibration_subjects": list(CALIBRATION_SUBJECTS), "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
    })
    write_pipeline(output_directory / "selected_refit_pipeline.pkl", refit_model, {
        "candidate": selected["candidate"], "fit_subjects": list(FIT_SUBJECTS + CALIBRATION_SUBJECTS),
        "excluded_subjects": list(HELD_SUBJECTS), "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
    })
    merger_base.deterministic_npz(output_directory / "calibration_predictions.npz", {
        "row_index": calibration,
        "label": labels[calibration],
        "subject": subjects[calibration],
        "recording": recordings[calibration],
        "ordered_prediction": ordered,
        "shuffled_prediction": shuffled,
        "wrong_opposite_prediction": wrong,
    })
    report = {
        "schema": "har_object_expert_retrain_report",
        "schema_version": 1,
        "status": "object_gate_passed" if gate_passed else "object_gate_failed",
        "selected_candidate": selected["candidate"],
        "candidate_count": len(results),
        "candidate_results": results,
        "influence_sets": {
            "fit_subjects": list(FIT_SUBJECTS),
            "calibration_and_selection_subjects": list(CALIBRATION_SUBJECTS),
            "held_excluded_subjects": list(HELD_SUBJECTS),
        },
        "row_counts": {"fit_target": len(fit), "calibration_target": len(calibration), "held_target_not_used": len(held)},
        "calibration_metrics": ordered_metrics,
        "calibration_per_subject": per_subject,
        "controls": {"within_recording_shuffled": shuffled_metrics, "wrong_object_opposite_target": wrong_metrics},
        "gate_checks": gate_checks,
        "gate_passed": gate_passed,
        "protected_final_accessed": False,
    }
    (output_directory / "report.json").write_bytes(canonical_json(report))
    finalize_manifest(output_directory, "har_object_expert_retrain_manifest", protocol, {
        "phase16_train_sha256": sha256_file(paths["phase16_train"]),
        "fit_subjects": list(FIT_SUBJECTS),
        "calibration_subjects": list(CALIBRATION_SUBJECTS),
        "held_excluded_subjects": list(HELD_SUBJECTS),
    })
    return report, refit_model, arrays, labels, recordings, subjects, ranges


def expanded_object_logits(model, features):
    decision = np.asarray(model.decision_function(features), dtype=np.float32)
    classes = model.named_steps["logistic"].classes_.astype(int)
    if decision.ndim != 2 or set(classes) != set(TARGET_IDS):
        raise ValueError("refit object class mapping drift")
    raw = np.zeros((len(features), 14), dtype=np.float32)
    calibrated = np.full((len(features), 14), -1.0e9, dtype=np.float32)
    raw[:, classes] = decision
    probabilities = model.predict_proba(features)
    calibrated[:, classes] = np.log(np.clip(probabilities, 1e-30, 1.0)).astype(np.float32)
    return raw, calibrated


def build_cache(root, protocol, paths, source_manifest, refit_model, train_arrays, labels, ranges, output_directory):
    source = load_npz(paths["accepted_strict_cache_npz"])
    if len(source["label"]) != protocol["cache"]["required_row_count"]:
        raise ValueError("strict cache row count drift")
    phase_rows = np.asarray([
        int(ranges[str(recording)]["start"]) + int(ordinal)
        for recording, ordinal in zip(source["recording"], source["causal_update_ordinal"])
    ], dtype=np.int64)
    if len(np.unique(phase_rows)) != len(phase_rows) or not np.array_equal(labels[phase_rows], source["label"]):
        raise ValueError("strict cache label or row mapping drift")
    for recording in sorted(set(source["recording"].astype(str))):
        rows = np.flatnonzero(source["recording"].astype(str) == recording)
        expected = int(ranges[recording]["stop"]) - int(ranges[recording]["start"])
        if len(rows) != expected or not np.array_equal(source["causal_update_ordinal"][rows], np.arange(expected)):
            raise ValueError("strict cache recording coverage or order drift")
    raw, calibrated = expanded_object_logits(refit_model, train_arrays["rgb_features"][phase_rows])
    updated = dict(source)
    updated["object_raw_logits"] = raw
    updated["object_calibrated_logits"] = calibrated
    output_directory.mkdir(parents=False)
    merger_base.deterministic_npz(output_directory / "expert_predictions.npz", updated)
    report = {
        "schema": "har_object_retrain_strict_cache_report",
        "schema_version": 1,
        "rows": len(phase_rows),
        "subjects": sorted(set(source["subject"].astype(str))),
        "recordings": sorted(set(source["recording"].astype(str))),
        "source_cache_sha256": sha256_file(paths["accepted_strict_cache_npz"]),
        "object_pipeline_sha256": sha256_file(root / protocol["object_output_directory"] / "selected_refit_pipeline.pkl"),
        "replaced_arrays": ["object_raw_logits", "object_calibrated_logits"],
        "preserved_other_arrays_bit_exact": all(
            np.array_equal(source[name], updated[name])
            for name in source if name not in {"object_raw_logits", "object_calibrated_logits"}
        ),
        "four_class_mapping": {str(class_id): int(class_id) for class_id in TARGET_IDS},
        "calibration_method": "multinomial_logistic_regression_predict_proba_log",
        "fit_subjects": list(FIT_SUBJECTS),
        "calibration_subjects": list(CALIBRATION_SUBJECTS),
        "P15_P16_excluded_from_object_fit_selection_and_gate": True,
        "protected_final_accessed": False,
        "user_merger_training_authorized": True,
    }
    (output_directory / "report.json").write_bytes(canonical_json(report))
    manifest = finalize_manifest(output_directory, "har_object_retrain_strict_cache_manifest", protocol, {
        "source_manifest_sha256": sha256_file(paths["accepted_strict_cache_manifest"]),
        "source_npz_sha256": sha256_file(paths["accepted_strict_cache_npz"]),
        "npz_sha256": sha256_file(output_directory / "expert_predictions.npz"),
        "rows": len(phase_rows),
        "continuous_rows": True,
        "protected_final_included": False,
        "scientific_provenance_eligible": True,
    })
    return updated, report, manifest


def metric_set(labels, probabilities, target_ids=TARGET_CLASS_IDS):
    labels = np.asarray(labels)
    predictions = np.asarray(probabilities).argmax(1)
    target = np.isin(labels, target_ids)
    if not target.any():
        raise ValueError("metrics require target rows")
    return {
        "rows": int(len(labels)),
        "overall_accuracy": float(np.mean(predictions == labels)),
        "overall_macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "target_rows": int(target.sum()),
        "target_accuracy": float(np.mean(predictions[target] == labels[target])),
        "target_supported_macro_f1": float(supported_macro_f1(labels[target], predictions[target], target_ids)),
    }


def translated_merger_protocol(protocol):
    source = protocol["merger"]
    return {
        "candidate_grid": {
            "logistic_regression_c": source["candidate_grid"]["C"],
            "target_class_weights": source["candidate_grid"]["target_class_weight"],
            "blend_strengths": source["candidate_grid"]["blend_strength"],
            "seeds": source["candidate_grid"]["seed"],
            "target_class_ids": source["target_class_ids"],
            "model": {
                "standard_scaler": source["candidate_grid"]["pipeline"]["standard_scaler"],
                **source["candidate_grid"]["pipeline"]["logistic_regression"],
            },
        },
        "selection": {"simplicity_order": source["simplicity_order"]},
        "directional_evaluations": [
            {
                "train_subject": item["fit_recordings"][0].split("_", 1)[0],
                "evaluation_subject": item["held_evaluation_subject"],
                "inner_fit_recordings": item["fit_recordings"],
                "inner_selection_recordings": item["selection_recordings"],
                "refit_recordings": item["refit_recordings"],
            }
            for item in source["directions"]
        ],
    }


def run_merger(protocol, cache_arrays, output_directory):
    merger_base.metric_set = metric_set
    merger_base.pooled_metrics = lambda labels, parts: metric_set(np.concatenate(labels), np.concatenate(parts))
    translated = translated_merger_protocol(protocol)
    data = {
        "label": cache_arrays["label"].astype(np.int64),
        "subject": cache_arrays["subject"].astype(str),
        "recording": cache_arrays["recording"].astype(str),
        "skeleton_raw_logits": cache_arrays["skeleton_raw_logits"].astype(np.float32),
        "object_raw_logits": cache_arrays["object_raw_logits"].astype(np.float32),
        "skeleton_probabilities": merger_base.softmax(cache_arrays["skeleton_calibrated_logits"]),
        "object_probabilities": merger_base.softmax(cache_arrays["object_calibrated_logits"]),
        "object_available": cache_arrays["object_available"].astype(bool),
        "object_fresh": cache_arrays["object_fresh"].astype(bool),
        "object_quality": cache_arrays["object_quality"].astype(np.float32),
    }
    data["object_valid"] = data["object_available"] & data["object_fresh"] & (data["object_quality"] > 0)
    data["causal_boundary_signal"] = merger_base.causal_boundary_signal(data["skeleton_probabilities"], data["recording"])
    output_directory.mkdir(parents=False)
    folds, pooled_labels, pooled_rows, chosen = [], [], [], []
    parts = {}
    for direction in translated["directional_evaluations"]:
        fit, select, refit, held = merger_base.directional_rows(data, direction)
        merged_choice, merged_grid = merger_base.select_candidate(data, fit, select, translated, MERGED_FEATURE_SETS)
        skeleton_choice, skeleton_grid = merger_base.select_candidate(data, fit, select, translated, ("skeleton_only_calibration_ablation",))
        object_choice, object_grid = merger_base.select_candidate(data, fit, select, translated, ("object_only_ablation",))
        model = merger_base.fit_candidate(data, refit, merged_choice, translated)
        skeleton_model = merger_base.fit_candidate(data, refit, skeleton_choice, translated)
        object_model = merger_base.fit_candidate(data, refit, object_choice, translated)
        skeleton = data["skeleton_probabilities"][held]
        obj = data["object_probabilities"][held]
        merged = merger_base.predict_candidate(model, merged_choice, data, held)
        factorized = merger_base.factorized_half(skeleton, obj)
        average = merger_base.full_probability_average(skeleton, obj)
        factorized[~data["object_valid"][held]] = skeleton[~data["object_valid"][held]]
        average[~data["object_valid"][held]] = skeleton[~data["object_valid"][held]]
        shuffled = merger_base.shuffled_within_recording(data["object_raw_logits"], data["recording"], held)
        wrong = merger_base.wrong_opposite_target_object(data, held)
        mean_object = np.broadcast_to(data["object_raw_logits"][refit].mean(0), data["object_raw_logits"].shape)
        methods = {
            "learned_full_class_merger": merged,
            "original_skeleton": skeleton,
            "new_target_object_expert": obj,
            "factorized_0.5": factorized,
            "full_probability_average": average,
            "skeleton_only_learned_calibration": merger_base.predict_candidate(skeleton_model, skeleton_choice, data, held),
            "object_only_learned_ablation": merger_base.predict_candidate(object_model, object_choice, data, held),
            "control_within_recording_shuffled_new_object_logits": merger_base.predict_candidate(model, merged_choice, data, held, object_logits=shuffled),
            "control_wrong_opposite_target": merger_base.predict_candidate(model, merged_choice, data, held, object_logits=wrong),
            "control_training_subject_mean_object": merger_base.predict_candidate(model, merged_choice, data, held, object_logits=mean_object),
            "control_missing": merger_base.predict_candidate(model, merged_choice, data, held, valid_override=np.zeros(len(held), bool)),
            "control_stale": merger_base.predict_candidate(model, merged_choice, data, held, valid_override=np.zeros(len(held), bool)),
        }
        if not np.array_equal(methods["control_missing"], skeleton) or not np.array_equal(methods["control_stale"], skeleton):
            raise AssertionError("missing/stale fallback is not bit-exact")
        fold_name = f"train_{direction['train_subject']}_eval_{direction['evaluation_subject']}"
        merger_base.write_pipeline(output_directory / f"{fold_name}.pkl", model, {
            "candidate": merged_choice, "direction": direction, "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        })
        folds.append({
            "fold": fold_name,
            "chosen_merged_candidate": merged_choice,
            "chosen_skeleton_ablation": skeleton_choice,
            "chosen_object_ablation": object_choice,
            "candidate_counts": {"merged": len(merged_grid), "skeleton": len(skeleton_grid), "object": len(object_grid)},
            "metrics": {name: metric_set(data["label"][held], probabilities) for name, probabilities in methods.items()},
        })
        for name, probabilities in methods.items():
            parts.setdefault(name, []).append(probabilities)
        pooled_labels.append(data["label"][held])
        pooled_rows.append(held)
        chosen.append(merged_choice)
    row_index = np.concatenate(pooled_rows)
    order = np.argsort(row_index)
    if not np.array_equal(np.sort(row_index), np.arange(len(data["label"]))):
        raise AssertionError("held predictions do not cover the cache exactly once")
    predictions = {
        "row_index": row_index[order],
        "label": np.concatenate(pooled_labels)[order],
        "subject": data["subject"][row_index][order],
        "recording": data["recording"][row_index][order],
    }
    for name, values in parts.items():
        predictions[f"{name}_probabilities"] = np.concatenate(values)[order]
    pooled = {name: metric_set(np.concatenate(pooled_labels), np.concatenate(values)) for name, values in parts.items()}
    baseline_names = [
        "original_skeleton", "new_target_object_expert", "factorized_0.5",
        "full_probability_average", "skeleton_only_learned_calibration", "object_only_learned_ablation",
    ]
    strongest = max(pooled[name]["target_accuracy"] for name in baseline_names)
    promotion = {
        "promotion": bool(chosen[0]["feature_set"] in MERGED_FEATURE_SETS and chosen[1]["feature_set"] in MERGED_FEATURE_SETS
                          and pooled["learned_full_class_merger"]["target_accuracy"] > strongest),
        "pooled_target_accuracy": pooled["learned_full_class_merger"]["target_accuracy"],
        "strongest_measured_baseline_target_accuracy": strongest,
        "strict_target_accuracy_gain": pooled["learned_full_class_merger"]["target_accuracy"] - strongest,
    }
    deployment_choice = merger_base.deployment_choice(chosen, translated)
    deployment_model = merger_base.fit_candidate(data, np.arange(len(data["label"])), deployment_choice, translated)
    merger_base.write_pipeline(output_directory / "deployment_development_candidate_without_external_test.pkl", deployment_model, {
        "candidate": deployment_choice, "training_subjects": ["P15", "P16"],
        "external_performance_claimed": False, "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
    })
    merger_base.deterministic_npz(output_directory / "cross_subject_predictions.npz", predictions)
    report = {
        "schema": "har_learned_merger_object_retrain_report",
        "schema_version": 1,
        "status": "training_completed",
        "folds": folds,
        "pooled_metrics": pooled,
        "promotion_decision": promotion,
        "deployment_development_candidate": deployment_choice,
        "target_supported_macro_f1_function": "har.target_fusion.supported_macro_f1",
        "protected_final_accessed": False,
    }
    (output_directory / "report.json").write_bytes(canonical_json(report))
    finalize_manifest(output_directory, "har_learned_merger_object_retrain_manifest", protocol, {
        "cache_npz_sha256": sha256_file(ROOT / protocol["cache"]["output_directory"] / "expert_predictions.npz"),
    })
    return report


def run(root, protocol_path):
    started = time.monotonic()
    root = Path(root)
    protocol, paths, source_manifest = verify_protocol_and_inputs(root, protocol_path)
    output_paths = [
        root / protocol["object_output_directory"],
        root / protocol["cache"]["output_directory"],
        root / protocol["merger"]["output_directory"],
    ]
    if any(path.exists() for path in output_paths):
        raise FileExistsError("every new output directory must be initially absent")
    object_report, refit_model, train_arrays, labels, recordings, subjects, ranges = run_object(
        root, protocol, paths, output_paths[0]
    )
    result = {"object": object_report, "cache_created": False, "merger_created": False}
    if not object_report["gate_passed"]:
        result["conclusion"] = "The preregistered object gate failed; the frozen DINO feature path itself must change."
        return result
    cache_arrays, cache_report, cache_manifest = build_cache(
        root, protocol, paths, source_manifest, refit_model, train_arrays, labels, ranges, output_paths[1]
    )
    merger_report = run_merger(protocol, cache_arrays, output_paths[2])
    merger_report["runtime_seconds"] = float(time.monotonic() - started)
    merger_report["peak_memory_mib"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    (output_paths[2] / "report.json").write_bytes(canonical_json(merger_report))
    finalize_manifest(output_paths[2], "har_learned_merger_object_retrain_manifest", protocol, {
        "cache_npz_sha256": sha256_file(output_paths[1] / "expert_predictions.npz"),
    })
    result.update({"cache_created": True, "merger_created": True, "cache": cache_report, "merger": merger_report})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/object_expert_retrain_single_reviewer_protocol_v1.json")
    arguments = parser.parse_args()
    result = run(arguments.root, arguments.protocol)
    print(json.dumps({
        "object_gate_passed": result["object"]["gate_passed"],
        "cache_created": result["cache_created"],
        "merger_created": result["merger_created"],
        "conclusion": result.get("conclusion"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
