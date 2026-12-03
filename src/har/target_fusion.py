"""Metrics and controls for the bounded four-action fusion benchmark."""

from __future__ import annotations

import numpy as np


TARGET_CLASS_IDS = (2, 3, 8, 9)
TARGET_FAMILIES = ((2, 8), (3, 9))

PROMOTION_POLICY_VERSION = 2
DEFAULT_PROMOTION_POLICY = {
    "version": PROMOTION_POLICY_VERSION,
    "weights": {
        "event_accuracy": 0.30,
        "event_macro_f1": 0.25,
        "worst_subject_macro_f1": 0.15,
        "f1_at_50": 0.15,
        "edit": 0.10,
        "inverse_background_fp": 0.05,
    },
    "required": {
        "event_accuracy": 0.80,
        "event_macro_f1": 0.75,
        "event_macro_f1_gain": 0.05,
        "quality_gain": 0.02,
        "bootstrap_promote": 0.90,
        "bootstrap_review": 0.70,
    },
    "material_regressions": {
        "event_accuracy": -0.03,
        "event_macro_f1": -0.03,
        "worst_subject_macro_f1": -0.05,
        "f1_at_50": -0.03,
        "edit": -3.0,
        "background_fp": 0.03,
    },
    "noise_bands": {
        "event_accuracy": {"lower": -0.015, "upper": 0.015},
        "event_macro_f1": {"lower": -0.015, "upper": 0.015},
        "worst_subject_macro_f1": {"lower": -0.02, "upper": 0.0},
        "f1_at_50": {"lower": -0.015, "upper": 0.02},
        "edit": {"lower": -1.5, "upper": 1.0},
        "background_fp": {"lower": 0.0, "upper": 0.015},
    },
}


def weighted_quality(metrics, policy=DEFAULT_PROMOTION_POLICY):
    weights = policy["weights"]
    values = {
        "event_accuracy": metrics["event_accuracy"],
        "event_macro_f1": metrics["event_macro_f1"],
        "worst_subject_macro_f1": metrics["worst_subject_macro_f1"],
        "f1_at_50": metrics["f1_at_50"],
        "edit": metrics["edit"] / 100.0,
        "inverse_background_fp": 1.0 - metrics["background_fp"],
    }
    return float(sum(weights[name] * values[name] for name in weights))


def promotion_decision(
    baseline,
    candidate,
    *,
    contracts,
    bootstrap_probability,
    policy=DEFAULT_PROMOTION_POLICY,
):
    """Return Promote, Review, or Stop under versioned hard and weighted rules."""

    required_contracts = {
        "provenance",
        "no_leakage",
        "causal",
        "exact_fallback",
        "controls",
        "protected_final_excluded",
    }
    if set(contracts) != required_contracts or any(
        type(contracts[name]) is not bool for name in contracts
    ):
        raise ValueError("promotion hard-contract evidence is incomplete")
    baseline_quality = weighted_quality(baseline, policy)
    candidate_quality = weighted_quality(candidate, policy)
    deltas = {name: candidate[name] - baseline[name] for name in (
        "event_accuracy", "event_macro_f1", "worst_subject_macro_f1",
        "f1_at_50", "edit", "background_fp"
    )}
    regressions = policy["material_regressions"]
    material = (
        any(deltas[name] <= limit for name, limit in regressions.items() if name != "background_fp")
        or deltas["background_fp"] >= regressions["background_fp"]
        or min(candidate["per_class_f1"]) < 0.60
        or min(candidate["per_subject_accuracy"]) < 0.65
    )
    hard_failures = sorted(name for name, passed in contracts.items() if not passed)
    required = policy["required"]
    target_reached = (
        candidate["event_accuracy"] >= required["event_accuracy"]
        and candidate["event_macro_f1"] >= required["event_macro_f1"]
    )
    primary_gain = deltas["event_macro_f1"] >= required["event_macro_f1_gain"]
    primary = target_reached or primary_gain
    noise_bands = policy["noise_bands"]
    secondary_metrics_within_noise_band = sorted(
        name
        for name in (
            "worst_subject_macro_f1",
            "f1_at_50",
            "edit",
            "background_fp",
        )
        if noise_bands[name]["lower"] <= deltas[name] < noise_bands[name]["upper"]
    )
    quality_gain = candidate_quality - baseline_quality
    if hard_failures or material or quality_gain < 0 or not primary:
        decision = "Stop"
    elif (
        quality_gain >= required["quality_gain"]
        and bootstrap_probability >= required["bootstrap_promote"]
    ):
        decision = "Promote"
    elif bootstrap_probability >= required["bootstrap_review"]:
        decision = "Review"
    else:
        decision = "Stop"
    return {
        "policy": policy,
        "decision": decision,
        "hard_failures": hard_failures,
        "material_regression": material,
        "baseline_quality": baseline_quality,
        "candidate_quality": candidate_quality,
        "quality_gain": float(quality_gain),
        "deltas": {key: float(value) for key, value in deltas.items()},
        "target_reached": target_reached,
        "primary_gain": primary_gain,
        "secondary_metrics_within_noise_band": secondary_metrics_within_noise_band,
        "bootstrap_probability": float(bootstrap_probability),
        "protected_final_evaluated": False,
    }


def supported_macro_f1(labels, predictions, class_ids=TARGET_CLASS_IDS):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape or labels.ndim != 1:
        raise ValueError("labels and predictions must be aligned vectors")
    scores = []
    for class_id in class_ids:
        selected = labels == class_id
        if not selected.any():
            continue
        true_positive = int(np.count_nonzero(selected & (predictions == class_id)))
        false_positive = int(np.count_nonzero(~selected & (predictions == class_id)))
        false_negative = int(selected.sum()) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else None


def target_metrics(labels, predictions, subjects):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    subjects = np.asarray(subjects)
    if labels.shape != predictions.shape or subjects.shape != labels.shape:
        raise ValueError("target metric inputs must align")
    selected = np.isin(labels, TARGET_CLASS_IDS)
    target_labels, target_predictions = labels[selected], predictions[selected]
    target_subjects = subjects[selected]
    if not len(target_labels):
        raise ValueError("target metrics require supported rows")

    per_class = {}
    for class_id in TARGET_CLASS_IDS:
        current = target_labels == class_id
        per_class[str(class_id)] = {
            "updates": int(current.sum()),
            "recall": float(np.mean(target_predictions[current] == class_id))
            if current.any()
            else None,
        }
    family_confusion = {}
    for family in TARGET_FAMILIES:
        current = np.isin(target_labels, family)
        confused = current & np.isin(target_predictions, family) & (
            target_predictions != target_labels
        )
        family_confusion["-".join(map(str, family))] = {
            "updates": int(current.sum()),
            "errors": int(confused.sum()),
            "rate": float(confused.sum() / current.sum()) if current.any() else None,
        }
    by_subject = {}
    for subject in sorted(set(target_subjects.tolist())):
        current = target_subjects == subject
        by_subject[str(subject)] = {
            "updates": int(current.sum()),
            "accuracy": float(np.mean(target_labels[current] == target_predictions[current])),
            "macro_f1": supported_macro_f1(
                target_labels[current], target_predictions[current]
            ),
        }
    return {
        "updates": int(len(target_labels)),
        "accuracy": float(np.mean(target_labels == target_predictions)),
        "macro_f1": supported_macro_f1(target_labels, target_predictions),
        "per_class": per_class,
        "family_confusion": family_confusion,
        "by_subject": by_subject,
    }


def wrong_object_features(features, labels, subjects, indices):
    """Swap target rows with the opposite object inside the same verb family."""

    features = np.asarray(features)
    labels = np.asarray(labels, dtype=np.int64)
    subjects = np.asarray(subjects)
    indices = np.asarray(indices, dtype=np.int64)
    if len(features) != len(labels) or subjects.shape != labels.shape:
        raise ValueError("wrong-object arrays must align")
    if np.any(indices < 0) or np.any(indices >= len(labels)):
        raise ValueError("wrong-object indices are out of bounds")
    swapped = features.copy()
    source_indices = np.full(len(labels), -1, dtype=np.int64)
    for family in TARGET_FAMILIES:
        for target, opposite in (family, family[::-1]):
            destination = indices[labels[indices] == target]
            if not len(destination):
                continue
            for subject in sorted(set(subjects[destination].tolist())):
                current = destination[subjects[destination] == subject]
                candidates = indices[
                    (labels[indices] == opposite) & (subjects[indices] == subject)
                ]
                if not len(candidates):
                    candidates = indices[labels[indices] == opposite]
                if not len(candidates):
                    raise ValueError(
                        f"wrong-object control lacks opposite class {opposite}"
                    )
                chosen = np.resize(candidates, len(current))
                swapped[current] = features[chosen]
                source_indices[current] = chosen
    target_indices = indices[np.isin(labels[indices], TARGET_CLASS_IDS)]
    if np.any(source_indices[target_indices] < 0):
        raise ValueError("wrong-object control left target rows unchanged")
    return swapped, source_indices


def _relative_reduction(baseline, candidate):
    if baseline is None or candidate is None:
        return None
    if baseline == 0:
        return 0.0 if candidate == 0 else -1.0
    return float((baseline - candidate) / baseline)


def target_fusion_gate(reports, *, missing_exact):
    required = {
        "skeleton",
        "rgb",
        "late_concat",
        "factorized",
        "wrong_object",
        "missing",
    }
    if set(reports) != required:
        raise ValueError(f"fusion reports must be exactly {sorted(required)}")
    skeleton = reports["skeleton"]
    factorized = reports["factorized"]
    wrong = reports["wrong_object"]
    target_delta = factorized["target"]["macro_f1"] - skeleton["target"]["macro_f1"]
    subject_deltas = {
        subject: factorized["target"]["by_subject"][subject]["macro_f1"]
        - skeleton["target"]["by_subject"][subject]["macro_f1"]
        for subject in skeleton["target"]["by_subject"]
    }
    confusion_reductions = {
        family: _relative_reduction(
            skeleton["target"]["family_confusion"][family]["rate"],
            factorized["target"]["family_confusion"][family]["rate"],
        )
        for family in skeleton["target"]["family_confusion"]
    }
    global_macro_delta = (
        factorized["stream"]["frame_macro_f1"]
        - skeleton["stream"]["frame_macro_f1"]
    )
    edit_delta = factorized["stream"]["edit_score"] - skeleton["stream"]["edit_score"]
    control_delta = (
        factorized["target"]["macro_f1"] - wrong["target"]["macro_f1"]
    )
    checks = {
        "target_macro_f1_at_least_plus_0_05": target_delta >= 0.05,
        "each_family_confusion_reduction_at_least_20_percent": all(
            value is not None and value >= 0.20 for value in confusion_reductions.values()
        ),
        "both_calibration_subjects_nonnegative": len(subject_deltas) == 2
        and all(value >= 0.0 for value in subject_deltas.values()),
        "all_class_macro_f1_no_worse_than_minus_0_02": global_macro_delta >= -0.02,
        "edit_no_worse_than_minus_2": edit_delta >= -2.0,
        "ordered_beats_wrong_object": control_delta > 0.0,
        "missing_rgb_exact_skeleton": bool(missing_exact),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "deltas": {
            "target_macro_f1": float(target_delta),
            "target_macro_f1_vs_wrong_object": float(control_delta),
            "all_class_frame_macro_f1": float(global_macro_delta),
            "edit_score": float(edit_delta),
            "subject_macro_f1": {key: float(value) for key, value in subject_deltas.items()},
            "family_confusion_relative_reduction": confusion_reductions,
        },
        "decision": "permit_three_seed_hpc_confirmation"
        if all(checks.values())
        else "stop_target_fusion_at_local_screen",
    }
