#!/usr/bin/env python3
"""Run the immutable single-reviewer three-expert result-arbiter protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
import sys
import time
import warnings
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from har.target_fusion import supported_macro_f1  # noqa: E402

EXPECTED_PROTOCOL_SHA256 = "ba36041c21e1d8f1b4779d119ca6cc5f5e39d66504da2adbe5517e15f9da3f0f"
TARGET_IDS = np.asarray([2, 3, 8, 9], dtype=np.int64)
CLASS_COUNT = 14
FORBIDDEN_FRAGMENTS = ("protected_final", "protected-final", "oof_prediction_cache_phase38", "phase32_clean_s0/")
AUTHORIZATION_ONLY = {
    "primary_observation_authorization_only",
    "observation_evidence_authorization_only",
}
METHODS = (
    "strict_causal_skeleton",
    "full_context_skeleton",
    "auxiliary_object_target_action_expert",
    "full_probability_average",
    "factorized_half",
    "skeleton_only_learned_calibration_ablation",
    "selected_arbiter",
    "selected_arbiter_object_missing",
    "selected_arbiter_object_stale",
    "selected_arbiter_object_shuffled",
    "selected_arbiter_strict_missing",
    "selected_arbiter_full_context_missing",
    "either_skeleton_oracle",
)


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


def verify_protocol_and_inputs(root, protocol_path, expected_protocol_sha256=EXPECTED_PROTOCOL_SHA256):
    """Verify every byte binding and role before any NPZ or pickle is opened."""
    root, protocol_path = Path(root), Path(protocol_path)
    if sha256_file(protocol_path) != expected_protocol_sha256:
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    required = {
        "immutable_preregistration": True,
        "sole_reviewer_waiver": True,
        "training_authorized": True,
        "merger_training_authorized": True,
        "protected_final_accessed": False,
    }
    if any(protocol.get(name) is not expected for name, expected in required.items()):
        raise ValueError("protocol authorization or safety role mismatch")
    if protocol["run_policy"] != {
        "one_shot": True,
        "relaunch_or_post_held_tuning": False,
        "output_directory": "outputs/result_arbiter_single_reviewer_20260731",
    }:
        raise ValueError("one-shot run policy mismatch")
    paths = {}
    for name, binding in protocol["accepted_inputs"].items():
        relative = binding["path"]
        if any(fragment in relative for fragment in FORBIDDEN_FRAGMENTS):
            raise ValueError(f"forbidden input path: {relative}")
        if name in AUTHORIZATION_ONLY and "prohibited_from_model_input" not in binding["role"]:
            raise ValueError("authorization-only role mismatch")
        path = root / relative
        if sha256_file(path) != binding["sha256"]:
            raise ValueError(f"{name} input hash mismatch")
        paths[name] = path
    manifest = json.loads(paths["strict_cache_manifest"].read_text())
    unsigned = dict(manifest)
    declared = unsigned.pop("manifest_sha256", None)
    expected_declared = protocol["accepted_inputs"]["strict_cache_manifest"]["declared_manifest_sha256"]
    if declared != expected_declared or canonical_digest(unsigned) != declared:
        raise ValueError("strict cache canonical manifest hash mismatch")
    if manifest.get("scientific_provenance_eligible") is not True:
        raise ValueError("strict cache is not scientifically eligible")
    if manifest.get("protected_final_included") is not False:
        raise ValueError("strict cache includes protected-final data")
    if manifest.get("rows") != 3357 or manifest.get("npz_sha256") != sha256_file(paths["strict_cache_npz"]):
        raise ValueError("strict cache payload binding mismatch")
    object_report = json.loads(paths["object_report"].read_text())
    if object_report["calibration_metrics"]["target_accuracy"] != 0.5353535353535354:
        raise ValueError("object failed-gate provenance mismatch")
    return protocol, paths


def load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: np.asarray(values[name]) for name in values.files}


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return (values / values.sum(axis=1, keepdims=True)).astype(np.float32)


def entropy(probabilities):
    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    return (-values * np.log(values)).sum(1).astype(np.float32)


def margin(probabilities):
    ordered = np.sort(np.asarray(probabilities), axis=1)
    return (ordered[:, -1] - ordered[:, -2]).astype(np.float32)


def temperature_fit(logits, labels, bounds):
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)

    def loss(log_temperature):
        probabilities = softmax(logits / np.exp(log_temperature)).astype(np.float64)
        return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())

    result = minimize_scalar(loss, bounds=tuple(np.log(bounds)), method="bounded", options={"xatol": 1e-10})
    if not result.success:
        raise RuntimeError("full-context temperature optimization did not converge")
    return float(np.exp(result.x))


def exact_row_mapping(cache, sequence_index, phase_labels, expected_rows=3357):
    entries = {entry["recording"]: entry for entry in sequence_index["splits"]["train"]}
    recordings = cache["recording"].astype(str)
    subjects = cache["subject"].astype(str)
    ordinals = cache["causal_update_ordinal"].astype(np.int64)
    if len(recordings) != expected_rows or set(subjects) != {"P15", "P16"}:
        raise ValueError(f"mapping requires exactly {expected_rows:,} P15/P16 rows")
    mapped = np.empty(len(recordings), dtype=np.int64)
    for index, (recording, ordinal) in enumerate(zip(recordings, ordinals)):
        entry = entries.get(recording)
        if entry is None or recording.split("_", 1)[0] != subjects[index]:
            raise ValueError("mapping recording or subject mismatch")
        length = int(entry["stop"]) - int(entry["start"])
        if ordinal < 0 or ordinal >= length:
            raise ValueError("mapping crosses recording boundary")
        mapped[index] = int(entry["start"]) + int(ordinal)
    if len(np.unique(mapped)) != len(mapped):
        raise ValueError("duplicate mapped row")
    for recording in sorted(set(recordings)):
        rows = np.flatnonzero(recordings == recording)
        expected = int(entries[recording]["stop"]) - int(entries[recording]["start"])
        if len(rows) != expected or not np.array_equal(ordinals[rows], np.arange(expected)):
            raise ValueError("recording coverage or ordinal order mismatch")
        if not np.array_equal(mapped[rows], np.arange(entries[recording]["start"], entries[recording]["stop"])):
            raise ValueError("mapped recording order mismatch")
    if not np.array_equal(np.asarray(phase_labels)[mapped], cache["label"]):
        raise ValueError("mapped labels do not match bit-for-bit")
    return mapped


def expanded_object_probabilities(model, features):
    local = model.predict_proba(features)
    classes = model.named_steps["logistic"].classes_.astype(np.int64)
    if set(classes.tolist()) != set(TARGET_IDS.tolist()):
        raise ValueError("object pipeline classes are not exactly 2,3,8,9")
    probabilities = np.zeros((len(features), CLASS_COUNT), dtype=np.float32)
    probabilities[:, classes] = local.astype(np.float32)
    return probabilities


def expanded_object_logits(probabilities):
    result = np.full(np.asarray(probabilities).shape, np.log(1e-12), dtype=np.float32)
    result[:, TARGET_IDS] = np.log(np.clip(probabilities[:, TARGET_IDS], 1e-12, 1.0))
    return result


def metric_set(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(probabilities).argmax(1)
    target = np.isin(labels, TARGET_IDS)
    return {
        "rows": int(len(labels)),
        "overall_accuracy": float(np.mean(predictions == labels)),
        "overall_macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "target_rows": int(target.sum()),
        "target_accuracy": float(np.mean(predictions[target] == labels[target])),
        "target_supported_macro_f1": float(supported_macro_f1(labels[target], predictions[target], TARGET_IDS)),
    }


def reliability_scalars(strict, full, obj, object_available):
    available = np.asarray(object_available, dtype=np.float32)
    return np.column_stack((
        strict.max(1), margin(strict), entropy(strict),
        full.max(1), margin(full), entropy(full),
        obj[:, TARGET_IDS].max(1), entropy(obj[:, TARGET_IDS]),
        available, available, available,
    )).astype(np.float32)


def selector_features(strict, full, obj, object_available, use_object):
    strict_top = strict.argmax(1)
    full_top = full.argmax(1)
    one_hot_strict = np.eye(CLASS_COUNT, dtype=np.float32)[strict_top]
    one_hot_full = np.eye(CLASS_COUNT, dtype=np.float32)[full_top]
    common = [
        strict, full,
        reliability_scalars(strict, full, obj, object_available)[:, :6],
        one_hot_strict, one_hot_full,
        (strict_top == full_top).astype(np.float32)[:, None],
    ]
    if use_object:
        common.extend((
            obj[:, TARGET_IDS],
            reliability_scalars(strict, full, obj, object_available)[:, 6:],
        ))
    return np.concatenate(common, axis=1).astype(np.float32)


def stacker_features(strict_logits, full_logits, strict, full, obj, object_available, use_object):
    pieces = [strict_logits, full_logits, reliability_scalars(strict, full, obj, object_available)[:, :6]]
    if use_object:
        pieces.extend((expanded_object_logits(obj), reliability_scalars(strict, full, obj, object_available)[:, 6:]))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def assert_feature_contract(feature_names):
    forbidden = {"label", "subject", "recording", "ordinal", "row", "qa", "alias", "future"}
    if any(any(token in name.lower() for token in forbidden) for name in feature_names):
        raise ValueError("metadata, QA, target, or future field entered feature matrix")


def selector_target(labels, strict, full):
    labels = np.asarray(labels)
    return ((strict.argmax(1) == labels) & (full.argmax(1) != labels)).astype(np.int64)


def fit_logistic(features, labels, candidate, sample_weight=None):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(
            C=candidate["C"],
            class_weight=candidate.get("class_weight"),
            penalty="l2",
            solver="lbfgs",
            max_iter=3000,
            tol=1e-8,
            random_state=candidate["seed"],
        )),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels, logistic__sample_weight=sample_weight)
    maximum = model.named_steps["logistic"].max_iter
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    converged = converged and bool(np.all(model.named_steps["logistic"].n_iter_ < maximum))
    return model, converged


def deterministic_arbitration(strict, full, obj, object_available, threshold, object_threshold):
    strict_top, full_top = strict.argmax(1), full.argmax(1)
    override = (strict_top != full_top) & ((margin(strict) - margin(full)) > threshold)
    if object_threshold is not None:
        object_top = TARGET_IDS[obj[:, TARGET_IDS].argmax(1)]
        object_confidence = obj[:, TARGET_IDS].max(1)
        override &= (
            np.asarray(object_available, dtype=bool)
            & (object_top == strict_top)
            & (object_confidence >= object_threshold)
        )
    result = full.copy()
    result[override] = strict[override]
    return result


def enumerate_candidates(protocol):
    families = protocol["candidate_families"]
    result = []
    deterministic = families["deterministic_arbitration"]
    for threshold in deterministic["margin_difference_thresholds"]:
        result.append({"family": "deterministic", "threshold": threshold, "object_threshold": None, "object_use": False, "C": 0.0, "seed": 7})
        for object_threshold in deterministic["object_veto_confidence_thresholds"]:
            result.append({"family": "deterministic", "threshold": threshold, "object_threshold": object_threshold, "object_use": True, "C": 0.0, "seed": 7})
    selector = families["learned_binary_selector"]
    for use_object in selector["object_feature_use"]:
        for c_value in selector["C"]:
            for class_weight in selector["class_weight"]:
                for threshold in selector["override_probability_threshold"]:
                    result.append({
                        "family": "selector", "C": c_value, "class_weight": class_weight,
                        "override_threshold": threshold, "object_use": use_object, "seed": 7,
                    })
    stacker = families["full_class_stacker"]
    for use_object in stacker["object_feature_use"]:
        for c_value in stacker["C"]:
            for target_weight in stacker["target_class_weight"]:
                result.append({
                    "family": "stacker", "C": c_value, "target_weight": target_weight,
                    "object_use": use_object, "seed": 7,
                })
    return result


def candidate_key(candidate, metrics):
    family_rank = {"deterministic": 2, "selector": 1, "stacker": 0}[candidate["family"]]
    multi = metrics.get("true_multi_expert_use", candidate["family"] == "stacker")
    threshold_or_weight = candidate.get("override_threshold", candidate.get("threshold", -candidate.get("target_weight", 1.0)))
    return (
        metrics["target_accuracy"],
        metrics["overall_accuracy"],
        metrics["target_supported_macro_f1"],
        metrics["overall_macro_f1"],
        multi,
        family_rank,
        -candidate.get("C", 0.0),
        threshold_or_weight,
        not candidate["object_use"],
        -candidate["seed"],
    )


def candidate_inputs(data, rows, candidate, object_mode="ordered"):
    strict, full = data["strict"][rows], data["full"][rows]
    obj = data["object"][rows]
    available = np.ones(len(rows), dtype=bool)
    if object_mode in {"missing", "stale"}:
        obj = np.zeros_like(obj)
        available[:] = False
    elif object_mode == "shuffled":
        obj = data["object_shuffled"][rows]
    return strict, full, obj, available


def fit_candidate(data, rows, candidate):
    if candidate["family"] == "deterministic":
        return None, True
    strict, full, obj, available = candidate_inputs(data, rows, candidate)
    if candidate["family"] == "selector":
        features = selector_features(strict, full, obj, available, candidate["object_use"])
        targets = selector_target(data["label"][rows], strict, full)
        return fit_logistic(features, targets, candidate)
    features = stacker_features(
        data["strict_logits"][rows], data["full_logits"][rows], strict, full, obj, available,
        candidate["object_use"],
    )
    weights = np.where(np.isin(data["label"][rows], TARGET_IDS), candidate["target_weight"], 1.0)
    return fit_logistic(features, data["label"][rows], candidate, weights)


def predict_candidate(model, data, rows, candidate, object_mode="ordered", strict_missing=False, full_missing=False):
    strict, full, obj, available = candidate_inputs(data, rows, candidate, object_mode)
    if strict_missing:
        return full.copy()
    if full_missing:
        return strict.copy()
    if candidate["family"] == "deterministic":
        return deterministic_arbitration(
            strict, full, obj, available, candidate["threshold"],
            candidate["object_threshold"] if candidate["object_use"] else None,
        )
    if candidate["family"] == "selector":
        features = selector_features(strict, full, obj, available, candidate["object_use"])
        override = model.predict_proba(features)[:, 1] >= candidate["override_threshold"]
        result = full.copy()
        result[override] = strict[override]
        return result
    features = stacker_features(
        data["strict_logits"][rows], data["full_logits"][rows], strict, full, obj, available,
        candidate["object_use"],
    )
    result = np.zeros((len(rows), CLASS_COUNT), dtype=np.float32)
    classes = model.named_steps["logistic"].classes_.astype(np.int64)
    result[:, classes] = model.predict_proba(features).astype(np.float32)
    return result


def directional_rows(data, direction):
    recordings = data["recording"]
    fit = np.flatnonzero(np.isin(recordings, direction["fit_recordings"]))
    select = np.flatnonzero(np.isin(recordings, direction["selection_recordings"]))
    refit = np.flatnonzero(np.isin(recordings, direction["refit_recordings"]))
    held = np.flatnonzero(data["subject"] == direction["evaluation_subject"])
    if any(len(rows) == 0 for rows in (fit, select, refit, held)):
        raise ValueError("empty directional partition")
    if set(fit) & set(select) or set(refit) & set(held):
        raise ValueError("directional partitions overlap")
    if direction["evaluation_subject"] in set(data["subject"][np.concatenate((fit, select, refit))]):
        raise ValueError("evaluated subject entered fit, selection, calibration, or refit")
    return fit, select, refit, held


def shuffled_within_recording(values, recordings, seed=7):
    result = np.asarray(values).copy()
    generator = np.random.default_rng(seed)
    for recording in sorted(set(np.asarray(recordings).astype(str))):
        rows = np.flatnonzero(np.asarray(recordings).astype(str) == recording)
        result[rows] = values[generator.permutation(rows)]
    return result


def factorized_half(strict, full):
    product = np.sqrt(np.asarray(strict, dtype=np.float64) * np.asarray(full, dtype=np.float64))
    product /= product.sum(1, keepdims=True)
    return product.astype(np.float32)


def oracle_probabilities(labels, strict, full):
    result = full.copy()
    strict_correct = strict.argmax(1) == labels
    full_wrong = full.argmax(1) != labels
    result[strict_correct & full_wrong] = strict[strict_correct & full_wrong]
    return result


def selection_for_direction(data, fit, select, protocol):
    results, best, best_key = [], None, None
    for candidate in enumerate_candidates(protocol):
        model, converged = fit_candidate(data, fit, candidate)
        probabilities = predict_candidate(model, data, select, candidate)
        metrics = metric_set(data["label"][select], probabilities)
        predictions = probabilities.argmax(1)
        strict_predictions = data["strict"][select].argmax(1)
        full_predictions = data["full"][select].argmax(1)
        metrics["true_multi_expert_use"] = candidate["family"] == "stacker" or bool(
            np.any((predictions == strict_predictions) & (strict_predictions != full_predictions))
            and np.any((predictions == full_predictions) & (strict_predictions != full_predictions))
        )
        key = candidate_key(candidate, metrics)
        results.append({"candidate": candidate, "converged": converged, "metrics": metrics})
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best, results


def select_skeleton_ablation(data, fit, select):
    results, best, best_key = [], None, None
    for c_value in (0.01, 0.1, 1.0, 10.0):
        for target_weight in (1.0, 2.0, 4.0):
            candidate = {
                "family": "skeleton_only_learned_calibration_ablation",
                "C": c_value,
                "target_weight": target_weight,
                "seed": 7,
            }
            weights = np.where(np.isin(data["label"][fit], TARGET_IDS), target_weight, 1.0)
            model, converged = fit_logistic(
                data["strict_logits"][fit], data["label"][fit], candidate, weights
            )
            probabilities = np.zeros((len(select), CLASS_COUNT), np.float32)
            classes = model.named_steps["logistic"].classes_.astype(np.int64)
            probabilities[:, classes] = model.predict_proba(data["strict_logits"][select]).astype(np.float32)
            metrics = metric_set(data["label"][select], probabilities)
            key = (
                metrics["target_accuracy"], metrics["overall_accuracy"],
                metrics["target_supported_macro_f1"], metrics["overall_macro_f1"],
                -c_value, -target_weight, -candidate["seed"],
            )
            results.append({"candidate": candidate, "converged": converged, "metrics": metrics})
            if best_key is None or key > best_key:
                best, best_key = candidate, key
    return best, results


def fit_skeleton_ablation(data, rows, candidate):
    weights = np.where(np.isin(data["label"][rows], TARGET_IDS), candidate["target_weight"], 1.0)
    return fit_logistic(data["strict_logits"][rows], data["label"][rows], candidate, weights)


def predict_skeleton_ablation(model, data, rows):
    probabilities = np.zeros((len(rows), CLASS_COUNT), np.float32)
    classes = model.named_steps["logistic"].classes_.astype(np.int64)
    probabilities[:, classes] = model.predict_proba(data["strict_logits"][rows]).astype(np.float32)
    return probabilities


def deterministic_npz(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            buffer = BytesIO()
            np.lib.format.write_array(buffer, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def finalize_manifest(output_directory, report):
    outputs = {
        path.name: sha256_file(path)
        for path in sorted(Path(output_directory).iterdir())
        if path.name != "manifest.json"
    }
    manifest = {
        "schema": "har_result_arbiter_outputs",
        "schema_version": 1,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "outputs": outputs,
        "promotion": report["promotion"],
        "sole_reviewer_waiver": True,
        "protected_final_accessed": False,
    }
    manifest["manifest_sha256"] = canonical_digest(manifest)
    (Path(output_directory) / "manifest.json").write_bytes(canonical_json(manifest))
    return manifest


def promotion_decision(pooled, per_subject, fallback_checks, converged):
    selected = pooled["selected_arbiter"]
    baseline_names = (
        "strict_causal_skeleton", "full_context_skeleton", "auxiliary_object_target_action_expert",
        "full_probability_average", "factorized_half", "skeleton_only_learned_calibration_ablation",
    )
    reasons = {
        "target_above_registered_full_context": selected["target_accuracy"] > 0.8183673469387756,
        "target_above_every_non_oracle_baseline": all(
            selected["target_accuracy"] > pooled[name]["target_accuracy"] for name in baseline_names
        ),
        "overall_floor": selected["overall_accuracy"] >= 0.8452278820375335,
        "both_subject_target_floor": all(
            metrics["selected_arbiter"]["target_accuracy"] >= 0.80 for metrics in per_subject.values()
        ),
        "shuffled_not_better": pooled["selected_arbiter_object_shuffled"]["target_accuracy"] <= selected["target_accuracy"],
        "exact_fallbacks": all(fallback_checks.values()),
        "all_selected_and_final_optimizers_converged": converged,
    }
    return {"promoted": all(reasons.values()), "conditions": reasons}


def prepare_data(paths, protocol):
    # All byte/role checks have completed before these NPZ and pickle opens.
    phase = load_npz(paths["phase16_train"])
    cache = load_npz(paths["strict_cache_npz"])
    sequence_index = json.loads(paths["phase16_sequence_index"].read_text())
    mapped = exact_row_mapping(cache, sequence_index, phase["y"])
    with paths["object_refit_pipeline"].open("rb") as stream:
        object_payload = pickle.load(stream)
    if object_payload["metadata"]["protocol_sha256"] != "0b2daee50925ec1778a18c38d05190066b0320de492011ecda9c6ab74f61458e":
        raise ValueError("object model protocol binding mismatch")
    strict = softmax(cache["skeleton_calibrated_logits"])
    obj = expanded_object_probabilities(object_payload["pipeline"], phase["rgb_features"][mapped])
    return {
        "label": cache["label"].astype(np.int64),
        "subject": cache["subject"].astype(str),
        "recording": cache["recording"].astype(str),
        "ordinal": cache["causal_update_ordinal"].astype(np.int64),
        "phase_row": mapped,
        "strict": strict,
        "strict_logits": cache["skeleton_calibrated_logits"].astype(np.float32),
        "full_raw_logits": phase["skeleton_logits"][mapped].astype(np.float32),
        "object": obj,
        "object_shuffled": shuffled_within_recording(obj, cache["recording"]),
    }


def run(root, protocol_path, output_directory):
    started = time.perf_counter()
    protocol, paths = verify_protocol_and_inputs(root, protocol_path)
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError("one-shot output directory already exists")
    data = prepare_data(paths, protocol)
    output_directory.mkdir(parents=True)
    fold_reports, fold_models, predictions = [], [], []
    all_selected_converged = True
    for fold_index, direction in enumerate(protocol["directions"]):
        fit, select, refit, held = directional_rows(data, direction)
        selection_temperature = temperature_fit(
            data["full_raw_logits"][fit], data["label"][fit],
            protocol["full_context_calibration"]["bounds"],
        )
        data["full_logits"] = (data["full_raw_logits"] / selection_temperature).astype(np.float32)
        data["full"] = softmax(data["full_logits"])
        selected, candidate_results = selection_for_direction(data, fit, select, protocol)
        ablation_selected, ablation_results = select_skeleton_ablation(data, fit, select)
        refit_temperature = temperature_fit(
            data["full_raw_logits"][refit], data["label"][refit],
            protocol["full_context_calibration"]["bounds"],
        )
        data["full_logits"] = (data["full_raw_logits"] / refit_temperature).astype(np.float32)
        data["full"] = softmax(data["full_logits"])
        model, converged = fit_candidate(data, refit, selected)
        ablation_model, ablation_converged = fit_skeleton_ablation(data, refit, ablation_selected)
        all_selected_converged &= converged and ablation_converged
        fold_path = output_directory / f"fold_{fold_index}_{direction['evaluation_subject']}.pkl"
        with fold_path.open("wb") as stream:
            pickle.dump({
                "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                "direction": direction,
                "selection_full_context_temperature": selection_temperature,
                "refit_full_context_temperature": refit_temperature,
                "candidate": selected,
                "model": model,
                "skeleton_only_ablation_candidate": ablation_selected,
                "skeleton_only_ablation_model": ablation_model,
                "converged": converged,
                "external_performance_claimed": False,
            }, stream, protocol=4)
        ordered = predict_candidate(model, data, held, selected)
        object_missing = predict_candidate(model, data, held, selected, object_mode="missing")
        object_stale = predict_candidate(model, data, held, selected, object_mode="stale")
        methods = {
            "strict_causal_skeleton": data["strict"][held],
            "full_context_skeleton": data["full"][held],
            "auxiliary_object_target_action_expert": data["object"][held],
            "full_probability_average": (0.5 * data["strict"][held] + 0.5 * data["full"][held]).astype(np.float32),
            "factorized_half": factorized_half(data["strict"][held], data["full"][held]),
            "skeleton_only_learned_calibration_ablation": predict_skeleton_ablation(
                ablation_model, data, held
            ),
            "selected_arbiter": ordered,
            "selected_arbiter_object_missing": object_missing,
            "selected_arbiter_object_stale": object_stale,
            "selected_arbiter_object_shuffled": predict_candidate(model, data, held, selected, object_mode="shuffled"),
            "selected_arbiter_strict_missing": predict_candidate(model, data, held, selected, strict_missing=True),
            "selected_arbiter_full_context_missing": predict_candidate(model, data, held, selected, full_missing=True),
            "either_skeleton_oracle": oracle_probabilities(data["label"][held], data["strict"][held], data["full"][held]),
        }
        predictions.append((held, methods))
        fold_metrics = {name: metric_set(data["label"][held], value) for name, value in methods.items()}
        fold_reports.append({
            "direction": direction,
            "selection_full_context_temperature": selection_temperature,
            "refit_full_context_temperature": refit_temperature,
            "selected_candidate": selected,
            "selected_optimizer_converged": converged,
            "skeleton_only_ablation_selected_candidate": ablation_selected,
            "skeleton_only_ablation_optimizer_converged": ablation_converged,
            "candidate_count": len(candidate_results),
            "candidate_results": candidate_results,
            "skeleton_only_ablation_candidate_results": ablation_results,
            "metrics": fold_metrics,
        })
        fold_models.append((selected, model))
    order = np.concatenate([item[0] for item in predictions])
    sorted_position = np.argsort(order)
    arrays = {
        "label": data["label"][order][sorted_position],
        "subject": data["subject"][order][sorted_position],
        "recording": data["recording"][order][sorted_position],
        "causal_update_ordinal": data["ordinal"][order][sorted_position],
        "phase16_row_index": data["phase_row"][order][sorted_position],
    }
    for method in METHODS:
        arrays[f"{method}_probabilities"] = np.concatenate([item[1][method] for item in predictions])[sorted_position]
    deterministic_npz(output_directory / "cross_subject_predictions.npz", arrays)
    pooled = {method: metric_set(arrays["label"], arrays[f"{method}_probabilities"]) for method in METHODS}
    per_subject = {}
    for subject in ("P15", "P16"):
        rows = arrays["subject"] == subject
        per_subject[subject] = {
            method: metric_set(arrays["label"][rows], arrays[f"{method}_probabilities"][rows])
            for method in METHODS
        }
    fallback_checks = {
        "object_missing_equals_stale": np.array_equal(
            arrays["selected_arbiter_object_missing_probabilities"],
            arrays["selected_arbiter_object_stale_probabilities"],
        ),
        "strict_missing_equals_full_context": np.array_equal(
            arrays["selected_arbiter_strict_missing_probabilities"],
            arrays["full_context_skeleton_probabilities"],
        ),
        "full_context_missing_equals_strict": np.array_equal(
            arrays["selected_arbiter_full_context_missing_probabilities"],
            arrays["strict_causal_skeleton_probabilities"],
        ),
    }
    promotion = promotion_decision(pooled, per_subject, fallback_checks, all_selected_converged)
    report = {
        "schema": "har_result_arbiter_report",
        "schema_version": 1,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "rows": len(arrays["label"]),
        "folds": fold_reports,
        "pooled_metrics": pooled,
        "per_subject_metrics": per_subject,
        "fallback_checks": fallback_checks,
        "promotion": promotion,
        "retained_development_baseline": None if promotion["promoted"] else "full_context_skeleton",
        "oracle_status": "unattainable_label_based_diagnostic_not_a_model",
        "object_expert_status": "failed_standalone_gate_auxiliary_only",
        "known_development_evidence": protocol["known_development_evidence"],
        "evidence_limitations": protocol["evidence_limitations"],
        "sole_reviewer_waiver": True,
        "protected_final_accessed": False,
        "external_performance_claimed": False,
        "runtime_seconds": float(time.perf_counter() - started),
        "peak_memory_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    if promotion["promoted"]:
        counts = Counter(canonical_json(candidate).decode() for candidate, _ in fold_models)
        modal_json = max(counts, key=lambda item: (counts[item], item))
        modal = json.loads(modal_json)
        all_rows = np.arange(len(data["label"]))
        modal_model, converged = fit_candidate(data, all_rows, modal)
        if not converged:
            raise RuntimeError("deployment refit did not converge")
        with (output_directory / "deployment_development_candidate_without_external_test.pkl").open("wb") as stream:
            pickle.dump({
                "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                "candidate": modal,
                "model": modal_model,
                "external_performance_claimed": False,
            }, stream, protocol=4)
        report["deployment_candidate"] = modal
    (output_directory / "report.json").write_bytes(canonical_json(report))
    finalize_manifest(output_directory, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/result_arbiter_single_reviewer_protocol_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/result_arbiter_single_reviewer_20260731")
    args = parser.parse_args()
    report = run(args.root, args.protocol, args.output)
    print(json.dumps({
        "promotion": report["promotion"],
        "runtime_seconds": report["runtime_seconds"],
        "peak_memory_kib": report["peak_memory_kib"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
