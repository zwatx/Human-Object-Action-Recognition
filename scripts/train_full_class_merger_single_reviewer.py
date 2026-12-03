#!/usr/bin/env python3
"""Train the preregistered full-class merger with subject-disjoint evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
import sys
import time
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from har.reliability_fusion import factorized_fusion  # noqa: E402
from har.target_fusion import TARGET_CLASS_IDS, TARGET_FAMILIES  # noqa: E402

EXPECTED_PROTOCOL_SHA256 = "f443784b17141b09cd5d3aea54e9b942f205fe22a75b1bb60e09a2d3c8825ad8"
FORBIDDEN_FRAGMENTS = (
    "protected_final",
    "oof_prediction_cache_phase38_s0",
    "oof_prediction_cache_phase32_clean_s0/",
)
MERGED_FEATURE_SETS = ("merged_raw_logits", "merged_raw_logits_with_row_local_reliability")
ABLATION_FEATURE_SETS = ("skeleton_only_calibration_ablation", "object_only_ablation")


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def verify_inputs(root, protocol_path, expected_protocol_sha256=EXPECTED_PROTOCOL_SHA256):
    root, protocol_path = Path(root), Path(protocol_path)
    if sha256_file(protocol_path) != expected_protocol_sha256:
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    required = {
        "single_reviewer_waiver": True,
        "user_training_authorized": True,
        "development_training_authorized": True,
        "protected_final_accessed": False,
    }
    if any(protocol.get(key) is not value for key, value in required.items()):
        raise ValueError("protocol does not authorize this development run")
    paths = {}
    for name, binding in protocol["accepted_inputs"].items():
        relative = binding["path"]
        if any(fragment in relative for fragment in FORBIDDEN_FRAGMENTS):
            raise ValueError(f"forbidden input path: {relative}")
        path = root / relative
        if sha256_file(path) != binding["sha256"]:
            raise ValueError(f"{name} input hash mismatch")
        paths[name] = path
    manifest = json.loads(paths["expert_predictions_manifest"].read_text())
    unsigned = dict(manifest)
    declared = unsigned.pop("manifest_sha256", None)
    expected_declared = protocol["accepted_inputs"]["expert_predictions_manifest"]["declared_manifest_sha256"]
    if declared != expected_declared or canonical_digest(unsigned) != declared:
        raise ValueError("cache declared manifest hash mismatch")
    if manifest.get("protected_final_included") is not False:
        raise ValueError("protected-final cache rejected")
    if manifest.get("scientific_provenance_eligible") is not True:
        raise ValueError("rejected cache is not scientifically eligible")
    if manifest.get("npz_sha256") != protocol["accepted_inputs"]["expert_predictions_npz"]["sha256"]:
        raise ValueError("cache payload binding drifted")
    if manifest.get("rows") != 3357 or manifest.get("continuous_rows") is not True:
        raise ValueError("strict cache shape or continuity drifted")
    return paths, manifest, protocol


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: np.asarray(values[name]) for name in values.files}


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=1, keepdims=True)
    probabilities = np.exp(values)
    return (probabilities / probabilities.sum(axis=1, keepdims=True)).astype(np.float32)


def recording_groups(recordings, rows=None):
    recordings = np.asarray(recordings).astype(str)
    rows = np.arange(len(recordings)) if rows is None else np.asarray(rows, dtype=np.int64)
    return [(name, rows[recordings[rows] == name]) for name in sorted(set(recordings[rows]))]


def directional_rows(data, direction):
    train_subject = direction["train_subject"]
    evaluation_subject = direction["evaluation_subject"]
    fit = np.flatnonzero(np.isin(data["recording"], direction["inner_fit_recordings"]))
    select = np.flatnonzero(np.isin(data["recording"], direction["inner_selection_recordings"]))
    refit = np.flatnonzero(np.isin(data["recording"], direction["refit_recordings"]))
    held = np.flatnonzero(data["subject"] == evaluation_subject)
    if not len(fit) or not len(select) or not len(refit) or not len(held):
        raise ValueError("directional split contains an empty partition")
    if not np.all(data["subject"][np.concatenate((fit, select, refit))] == train_subject):
        raise ValueError("evaluation subject entered selection or training")
    if set(fit) & set(select) or set(refit) & set(held):
        raise ValueError("directional split is not disjoint")
    return fit, select, refit, held


def causal_boundary_signal(probabilities, recordings):
    result = np.zeros(len(probabilities), dtype=np.float32)
    for _, rows in recording_groups(recordings):
        if len(rows) > 1:
            result[rows[1:]] = 0.5 * np.abs(probabilities[rows[1:]] - probabilities[rows[:-1]]).sum(1)
    return np.clip(result, 0.0, 1.0)


def entropy(probabilities):
    values = np.clip(probabilities, 1e-12, 1.0)
    return (-values * np.log(values)).sum(1)


def feature_matrix(data, feature_set, object_logits=None):
    obj_logits = data["object_raw_logits"] if object_logits is None else np.asarray(object_logits)
    if feature_set == "skeleton_only_calibration_ablation":
        return data["skeleton_raw_logits"]
    if feature_set == "object_only_ablation":
        return obj_logits
    base = [data["skeleton_raw_logits"], obj_logits]
    if feature_set == "merged_raw_logits_with_row_local_reliability":
        object_probabilities = softmax(obj_logits)
        summaries = np.column_stack((
            data["skeleton_probabilities"].max(1),
            entropy(data["skeleton_probabilities"]),
            object_probabilities.max(1),
            entropy(object_probabilities),
            data["object_available"].astype(np.float32),
            data["object_fresh"].astype(np.float32),
            data["object_quality"].astype(np.float32),
            data["causal_boundary_signal"],
        ))
        base.append(summaries.astype(np.float32))
    elif feature_set != "merged_raw_logits":
        raise ValueError(f"unknown feature set: {feature_set}")
    return np.concatenate(base, axis=1)


def enumerate_candidates(protocol, feature_sets):
    grid = protocol["candidate_grid"]
    candidates = []
    for feature_set in feature_sets:
        for c_value in grid["logistic_regression_c"]:
            for target_weight in grid["target_class_weights"]:
                for blend_strength in grid["blend_strengths"]:
                    for seed in grid["seeds"]:
                        candidates.append({
                            "feature_set": feature_set,
                            "c": float(c_value),
                            "target_class_weight": float(target_weight),
                            "blend_strength": float(blend_strength),
                            "seed": int(seed),
                        })
    return candidates


def fit_candidate(data, rows, candidate, protocol):
    settings = protocol["candidate_grid"]["model"]
    model = Pipeline([
        ("scale", StandardScaler(
            with_mean=settings["standard_scaler"]["with_mean"],
            with_std=settings["standard_scaler"]["with_std"],
        )),
        ("logistic", LogisticRegression(
            C=candidate["c"],
            penalty=settings["penalty"],
            solver=settings["solver"],
            max_iter=settings["max_iter"],
            tol=settings["tol"],
            random_state=candidate["seed"],
        )),
    ])
    labels = data["label"][rows]
    target = np.isin(labels, protocol["candidate_grid"]["target_class_ids"])
    weights = np.where(target, candidate["target_class_weight"], 1.0)
    model.fit(feature_matrix(data, candidate["feature_set"])[rows], labels, logistic__sample_weight=weights)
    return model


def expanded_probabilities(model, features, class_count):
    probabilities = np.zeros((len(features), class_count), dtype=np.float64)
    probabilities[:, model.named_steps["logistic"].classes_.astype(int)] = model.predict_proba(features)
    return probabilities.astype(np.float32)


def predict_candidate(model, candidate, data, rows, object_logits=None, valid_override=None):
    features = feature_matrix(data, candidate["feature_set"], object_logits=object_logits)[rows]
    learned = expanded_probabilities(model, features, data["skeleton_probabilities"].shape[1])
    skeleton = data["skeleton_probabilities"][rows]
    probabilities = (
        (1.0 - candidate["blend_strength"]) * skeleton
        + candidate["blend_strength"] * learned
    ).astype(np.float32)
    valid = data["object_valid"][rows] if valid_override is None else np.asarray(valid_override, dtype=bool)
    if candidate["feature_set"] != "skeleton_only_calibration_ablation":
        probabilities[~valid] = skeleton[~valid]
    return probabilities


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
        "target_supported_macro_f1": float(
            f1_score(labels[target], predictions[target], average="macro", zero_division=0)
        ),
    }


def candidate_tie_key(candidate, metrics, protocol):
    simplicity = protocol["selection"]["simplicity_order"].index(candidate["feature_set"])
    return (
        metrics["target_accuracy"],
        metrics["target_supported_macro_f1"],
        metrics["overall_accuracy"],
        metrics["overall_macro_f1"],
        -simplicity,
        -candidate["c"],
        -candidate["target_class_weight"],
        -candidate["blend_strength"],
        -candidate["seed"],
    )


def select_candidate(data, fit_rows, selection_rows, protocol, feature_sets):
    results = []
    best = None
    best_key = None
    for candidate in enumerate_candidates(protocol, feature_sets):
        model = fit_candidate(data, fit_rows, candidate, protocol)
        probabilities = predict_candidate(model, candidate, data, selection_rows)
        metrics = metric_set(data["label"][selection_rows], probabilities)
        key = candidate_tie_key(candidate, metrics, protocol)
        results.append({"candidate": candidate, "metrics": metrics})
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best, results


def factorized_half(skeleton, obj):
    import torch
    with torch.no_grad():
        return factorized_fusion(
            torch.from_numpy(skeleton), torch.from_numpy(obj), TARGET_FAMILIES, 0.5
        ).numpy()


def full_probability_average(skeleton, obj):
    return (0.5 * skeleton + 0.5 * obj).astype(np.float32)


def shuffled_within_recording(values, recordings, rows):
    result = np.asarray(values).copy()
    for _, group in recording_groups(recordings, rows):
        if len(group) > 1:
            result[group] = values[np.roll(group, 1)]
    return result


def wrong_opposite_target_object(data, rows):
    result = data["object_raw_logits"].copy()
    labels = data["label"]
    for first, second in TARGET_FAMILIES:
        for target, opposite in ((first, second), (second, first)):
            destination = rows[labels[rows] == target]
            source = rows[labels[rows] == opposite]
            if len(destination) and len(source):
                result[destination] = data["object_raw_logits"][np.resize(source, len(destination))]
    return result


def deterministic_npz(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            payload = BytesIO()
            np.lib.format.write_array(payload, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload.getvalue())


def write_pipeline(path, model, metadata):
    with Path(path).open("wb") as stream:
        pickle.dump({"metadata": metadata, "pipeline": model}, stream, protocol=4)


def pooled_metrics(labels, probability_parts):
    return metric_set(np.concatenate(labels), np.concatenate(probability_parts))


def promotion_policy(merged, baselines, candidate):
    strongest = max(value["target_accuracy"] for value in baselines.values())
    return {
        "promotion": bool(
            candidate["feature_set"] in MERGED_FEATURE_SETS
            and merged["target_accuracy"] > strongest
        ),
        "candidate_consumes_both_experts": candidate["feature_set"] in MERGED_FEATURE_SETS,
        "pooled_target_accuracy": merged["target_accuracy"],
        "strongest_measured_baseline_target_accuracy": strongest,
        "strict_target_accuracy_gain": float(merged["target_accuracy"] - strongest),
        "overall_accuracy_tradeoff_vs_skeleton": float(
            merged["overall_accuracy"] - baselines["original_skeleton_probabilities"]["overall_accuracy"]
        ),
        "rule": "merged pooled target accuracy must be strictly greater than every measured baseline",
    }


def deployment_choice(chosen, protocol):
    serialized = [json.dumps(value, sort_keys=True) for value in chosen]
    counts = Counter(serialized)
    maximum = max(counts.values())
    tied = [json.loads(value) for value, count in counts.items() if count == maximum]
    dummy = {
        "target_accuracy": 0.0,
        "target_supported_macro_f1": 0.0,
        "overall_accuracy": 0.0,
        "overall_macro_f1": 0.0,
    }
    return max(tied, key=lambda candidate: candidate_tie_key(candidate, dummy, protocol))


def run(root, protocol_path, output_directory):
    started = time.monotonic()
    root, output_directory = Path(root), Path(output_directory)
    if output_directory.exists():
        raise FileExistsError("output directory must be initially absent")
    paths, manifest, protocol = verify_inputs(root, protocol_path)
    arrays = load_npz(paths["expert_predictions_npz"])
    first = load_npz(paths["first_learned_factorized_predictions"])
    if set(np.unique(arrays["subject"].astype(str))) != {"P15", "P16"}:
        raise ValueError("accepted cache must contain exactly P15/P16")
    if not np.array_equal(first["row_index"], np.arange(len(arrays["label"]))):
        raise ValueError("first learned baseline row alignment drifted")
    for name in ("label", "subject", "recording"):
        if not np.array_equal(first[name].astype(str), arrays[name].astype(str)):
            raise ValueError(f"first learned baseline {name} alignment drifted")
    data = {
        "label": arrays["label"].astype(np.int64),
        "subject": arrays["subject"].astype(str),
        "recording": arrays["recording"].astype(str),
        "skeleton_raw_logits": arrays["skeleton_raw_logits"].astype(np.float32),
        "object_raw_logits": arrays["object_raw_logits"].astype(np.float32),
        "skeleton_probabilities": softmax(arrays["skeleton_calibrated_logits"]),
        "object_probabilities": softmax(arrays["object_calibrated_logits"]),
        "object_available": arrays["object_available"].astype(bool),
        "object_fresh": arrays["object_fresh"].astype(bool),
        "object_quality": arrays["object_quality"].astype(np.float32),
    }
    data["object_valid"] = (
        data["object_available"] & data["object_fresh"] & (data["object_quality"] > 0)
    )
    data["causal_boundary_signal"] = causal_boundary_signal(
        data["skeleton_probabilities"], data["recording"]
    )
    output_directory.mkdir(parents=False)
    folds = []
    prediction_parts = {}
    pooled_labels = []
    pooled_rows = []
    chosen_merged = []
    for direction in protocol["directional_evaluations"]:
        fit_rows, selection_rows, refit_rows, held_rows = directional_rows(data, direction)
        chosen, selection_grid = select_candidate(
            data, fit_rows, selection_rows, protocol, MERGED_FEATURE_SETS
        )
        skeleton_choice, skeleton_grid = select_candidate(
            data, fit_rows, selection_rows, protocol, ("skeleton_only_calibration_ablation",)
        )
        object_choice, object_grid = select_candidate(
            data, fit_rows, selection_rows, protocol, ("object_only_ablation",)
        )
        model = fit_candidate(data, refit_rows, chosen, protocol)
        skeleton_model = fit_candidate(data, refit_rows, skeleton_choice, protocol)
        object_model = fit_candidate(data, refit_rows, object_choice, protocol)
        merged = predict_candidate(model, chosen, data, held_rows)
        skeleton_ablation = predict_candidate(
            skeleton_model, skeleton_choice, data, held_rows
        )
        object_ablation = predict_candidate(object_model, object_choice, data, held_rows)
        skeleton = data["skeleton_probabilities"][held_rows]
        obj = data["object_probabilities"][held_rows]
        factorized = factorized_half(skeleton, obj)
        factorized[~data["object_valid"][held_rows]] = skeleton[~data["object_valid"][held_rows]]
        average = full_probability_average(skeleton, obj)
        average[~data["object_valid"][held_rows]] = skeleton[~data["object_valid"][held_rows]]
        first_learned = first["learned_probabilities"][held_rows]
        shuffled = shuffled_within_recording(
            data["object_raw_logits"], data["recording"], held_rows
        )
        wrong = wrong_opposite_target_object(data, held_rows)
        mean_object = np.broadcast_to(
            data["object_raw_logits"][refit_rows].mean(0), data["object_raw_logits"].shape
        )
        controls = {
            "within_recording_shuffled_object_features": predict_candidate(
                model, chosen, data, held_rows, object_logits=shuffled
            ),
            "wrong_opposite_target_object_features_where_defined": predict_candidate(
                model, chosen, data, held_rows, object_logits=wrong
            ),
            "object_logits_replaced_by_training_subject_mean": predict_candidate(
                model, chosen, data, held_rows, object_logits=mean_object
            ),
            "missing_object": predict_candidate(
                model, chosen, data, held_rows, valid_override=np.zeros(len(held_rows), bool)
            ),
            "stale_object": predict_candidate(
                model, chosen, data, held_rows, valid_override=np.zeros(len(held_rows), bool)
            ),
        }
        if not np.array_equal(controls["missing_object"], skeleton):
            raise AssertionError("missing-object fallback is not exact")
        if not np.array_equal(controls["stale_object"], skeleton):
            raise AssertionError("stale-object fallback is not exact")
        methods = {
            "learned_full_class_merger": merged,
            "original_skeleton_probabilities": skeleton,
            "factorized_0.5_merge": factorized,
            "full_probability_average": average,
            "immutable_first_learned_factorized_stacker": first_learned,
            "skeleton_only_learned_calibration_ablation": skeleton_ablation,
            "object_only_learned_ablation": object_ablation,
            **{f"control_{name}": value for name, value in controls.items()},
        }
        labels = data["label"][held_rows]
        fold_metrics = {name: metric_set(labels, value) for name, value in methods.items()}
        fold_name = f"train_{direction['train_subject']}_eval_{direction['evaluation_subject']}"
        write_pipeline(
            output_directory / f"{fold_name}.pkl",
            model,
            {"candidate": chosen, "direction": direction, "protocol_sha256": EXPECTED_PROTOCOL_SHA256},
        )
        folds.append({
            "fold": fold_name,
            "train_subject": direction["train_subject"],
            "evaluation_subject": direction["evaluation_subject"],
            "evaluation_subject_used_for_selection_or_training": False,
            "chosen_merged_candidate": chosen,
            "chosen_skeleton_ablation": skeleton_choice,
            "chosen_object_ablation": object_choice,
            "inner_selection_metrics": next(
                row["metrics"] for row in selection_grid if row["candidate"] == chosen
            ),
            "candidate_counts": {
                "merged": len(selection_grid),
                "skeleton_ablation": len(skeleton_grid),
                "object_ablation": len(object_grid),
            },
            "metrics": fold_metrics,
        })
        for name, value in methods.items():
            prediction_parts.setdefault(name, []).append(value)
        pooled_labels.append(labels)
        pooled_rows.append(held_rows)
        chosen_merged.append(chosen)
    row_index = np.concatenate(pooled_rows)
    order = np.argsort(row_index)
    if not np.array_equal(np.sort(row_index), np.arange(len(data["label"]))):
        raise AssertionError("held predictions do not cover each row exactly once")
    predictions = {
        "row_index": row_index[order],
        "label": np.concatenate(pooled_labels)[order],
        "subject": data["subject"][row_index][order],
        "recording": data["recording"][row_index][order],
    }
    for name, parts in prediction_parts.items():
        predictions[f"{name}_probabilities"] = np.concatenate(parts)[order]
    pooled = {
        name: pooled_metrics(pooled_labels, parts)
        for name, parts in prediction_parts.items()
    }
    baseline_names = protocol["baselines"]
    baselines = {name: pooled[name] for name in baseline_names}
    deployment_candidate = deployment_choice(chosen_merged, protocol)
    deployment_model = fit_candidate(
        data, np.arange(len(data["label"])), deployment_candidate, protocol
    )
    write_pipeline(
        output_directory / "deployment_development_candidate_without_external_test.pkl",
        deployment_model,
        {
            "candidate": deployment_candidate,
            "status": "deployment_development_candidate_without_external_test",
            "training_subjects": ["P15", "P16"],
            "external_performance_claimed": False,
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        },
    )
    deterministic_npz(output_directory / "cross_subject_predictions.npz", predictions)
    protocol_binding = {
        "schema": "har_full_class_merger_protocol_binding",
        "schema_version": 1,
        "protocol_path": str(Path(protocol_path).relative_to(root)),
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "accepted_inputs": protocol["accepted_inputs"],
        "protected_final_accessed": False,
    }
    (output_directory / "protocol_binding.json").write_bytes(canonical_json(protocol_binding))
    report = {
        "schema": "har_full_class_merger_single_reviewer_report",
        "schema_version": 1,
        "status": "training_completed",
        "evidence_scope": protocol["evidence_scope"],
        "strict_cache": {
            "continuous_rows": int(len(data["label"])),
            "subjects": ["P15", "P16"],
            "recordings": sorted(set(data["recording"])),
        },
        "known_evidence": {
            "registered_factorized_stacker_pooled_target_accuracy": 0.6346938775510204,
            "registered_factorized_stacker_changed_held_argmax_rows": 0,
            "registered_factorized_stacker_promoted": False,
            "factorized_0.5_merge_pooled_target_accuracy": 0.6020408163265306,
            "raw_cache_skeleton_overall_accuracy": 0.6899016979445934,
            "raw_cache_skeleton_target_accuracy": 0.6346938775510204,
            "raw_cache_object_overall_accuracy": 0.05212987786714328,
            "raw_cache_object_target_accuracy": 0.35714285714285715,
            "rgb_checkpoint_limitation": (
                "The frozen RGB checkpoint is an implementation-smoke artifact and its "
                "upstream target probe stopped; this is not confirmatory or final evidence."
            ),
            "object_top1_collapse": "mostly classes 3 and 8",
        },
        "folds": folds,
        "pooled": pooled,
        "promotion_decision": promotion_policy(
            pooled["learned_full_class_merger"], baselines, deployment_candidate
        ),
        "deployment": {
            "candidate": deployment_candidate,
            "selection_rule": protocol["stopping_and_convergence"]["deployment_rule"],
            "status": "deployment_development_candidate_without_external_test",
            "external_performance_claimed": False,
        },
        "protected_final_accessed": False,
        "runtime_seconds": float(time.monotonic() - started),
        "peak_memory_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
    }
    (output_directory / "report.json").write_bytes(canonical_json(report))
    outputs = {
        path.name: sha256_file(path)
        for path in sorted(output_directory.iterdir())
        if path.name != "manifest.json"
    }
    output_manifest = {
        "schema": "har_full_class_merger_output_manifest",
        "schema_version": 1,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "inputs": {
            name: binding["sha256"] for name, binding in protocol["accepted_inputs"].items()
        },
        "outputs": outputs,
        "protected_final_accessed": False,
    }
    output_manifest["manifest_sha256"] = canonical_digest(output_manifest)
    (output_directory / "manifest.json").write_bytes(canonical_json(output_manifest))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "configs/full_class_merger_single_reviewer_protocol_v1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/full_class_merger_single_reviewer_20260731",
    )
    arguments = parser.parse_args()
    report = run(arguments.root, arguments.protocol, arguments.output)
    print(json.dumps({
        "promotion_decision": report["promotion_decision"],
        "runtime_seconds": report["runtime_seconds"],
        "peak_memory_mib": report["peak_memory_mib"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
