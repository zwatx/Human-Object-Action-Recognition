"""Support-conditioned metrics for the frozen InHARD structured contract."""

from __future__ import annotations

import numpy as np

from .stream_reporting import calibration_metrics
from .structured_contract import (
    aggregate_component_probabilities,
    eligible_tuple_mask,
    validate_contract,
)


def _aligned_vectors(*values):
    arrays = [np.asarray(value) for value in values]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("metric inputs must be one-dimensional")
    if len({len(array) for array in arrays}) > 1:
        raise ValueError("metric inputs must align")
    return arrays


def _macro_f1(labels, predictions, class_ids=None):
    labels, predictions = _aligned_vectors(labels, predictions)
    if not len(labels):
        return None
    if class_ids is None:
        class_ids = sorted(set(labels.tolist()))
    scores = []
    supported = []
    for class_id in class_ids:
        support = int(np.count_nonzero(labels == class_id))
        if not support:
            continue
        true_positive = int(
            np.count_nonzero((labels == class_id) & (predictions == class_id))
        )
        false_positive = int(
            np.count_nonzero((labels != class_id) & (predictions == class_id))
        )
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
        supported.append(class_id)
    return float(np.mean(scores)) if scores else None


def support_conditioned_tuple_metrics(
    labels, predictions, recordings, contract: dict
) -> dict:
    """Score only discriminative Take/Put tuples, excluding fixed/null fields."""

    validate_contract(contract)
    labels, predictions, recordings = _aligned_vectors(labels, predictions, recordings)
    mask = eligible_tuple_mask(labels, contract)
    eligible_labels = labels[mask].astype(np.int64, copy=False)
    eligible_predictions = predictions[mask].astype(np.int64, copy=False)
    eligible_recordings = recordings[mask]
    supported_classes = sorted(set(eligible_labels.tolist()))
    pooled = {
        "updates": int(mask.sum()),
        "classes_with_support": supported_classes,
        "accuracy": float(np.mean(eligible_labels == eligible_predictions))
        if len(eligible_labels)
        else None,
        "macro_f1": _macro_f1(
            eligible_labels,
            eligible_predictions,
            contract["evaluation"]["learned_tuple_class_ids"],
        ),
    }

    rows = []
    for recording in sorted(set(eligible_recordings.tolist())):
        selected = eligible_recordings == recording
        rec_labels = eligible_labels[selected]
        rec_predictions = eligible_predictions[selected]
        rows.append(
            {
                "recording": str(recording),
                "updates": int(selected.sum()),
                "classes_with_support": sorted(set(rec_labels.tolist())),
                "accuracy": float(np.mean(rec_labels == rec_predictions)),
                "macro_f1": _macro_f1(rec_labels, rec_predictions),
            }
        )
    recording_macro = {
        "eligible_recordings": len(rows),
        "excluded_empty_recordings": int(len(set(recordings.tolist())) - len(rows)),
        "accuracy": float(np.mean([row["accuracy"] for row in rows])) if rows else None,
        "macro_f1": float(np.mean([row["macro_f1"] for row in rows])) if rows else None,
        "rows": rows,
    }
    return {"pooled": pooled, "recording_macro": recording_macro}


def structured_component_metrics(
    labels, predictions, recordings, contract: dict
) -> dict:
    validate_contract(contract)
    labels, predictions, recordings = _aligned_vectors(labels, predictions, recordings)
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(
        predictions.dtype, np.integer
    ):
        raise ValueError("class labels and predictions must be integer arrays")
    if len(labels) and (
        labels.min() < 0
        or predictions.min() < 0
        or labels.max() >= 14
        or predictions.max() >= 14
    ):
        raise ValueError("class labels or predictions are outside the contract")

    rows = contract["meta_classes"]
    verbs = np.asarray(
        [row["fields"]["verb_family"]["value"] for row in rows], dtype=object
    )
    objects = np.asarray(
        [row["fields"]["object_class"]["value"] for row in rows], dtype=object
    )
    true_verbs, predicted_verbs = verbs[labels], verbs[predictions]
    action = labels != 13
    verb_values = sorted(set(true_verbs[action].tolist()))
    verb = {
        "updates": int(action.sum()),
        "values_with_support": verb_values,
        "accuracy": float(np.mean(true_verbs[action] == predicted_verbs[action]))
        if action.any()
        else None,
        "macro_f1": _macro_f1(
            true_verbs[action], predicted_verbs[action], verb_values
        ),
    }

    object_mask = eligible_tuple_mask(labels, contract)
    correct_verb = object_mask & (true_verbs == predicted_verbs)
    object_correct = objects[labels] == objects[predictions]
    object_diagnostic = {
        "eligible_updates": int(object_mask.sum()),
        "correct_verb_updates": int(correct_verb.sum()),
        "verb_recall": float(correct_verb.sum() / object_mask.sum())
        if object_mask.any()
        else None,
        "object_accuracy_given_correct_verb": float(object_correct[correct_verb].mean())
        if correct_verb.any()
        else None,
    }
    return {
        "verb": verb,
        "decomposed_meta_action_tuple": support_conditioned_tuple_metrics(
            labels, predictions, recordings, contract
        ),
        "object_diagnostic": object_diagnostic,
        "excluded_fields": contract["evaluation"]["excluded_from_learned_tuple"],
    }


def structured_calibration_metrics(probabilities, labels, contract: dict) -> dict:
    """Calibrate learned components without treating fixed object values as evidence."""

    validate_contract(contract)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    (labels,) = _aligned_vectors(labels)
    if probabilities.shape != (len(labels), 14):
        raise ValueError("probabilities and labels must align with 14 meta classes")
    aggregate = aggregate_component_probabilities(probabilities, contract)
    rows = contract["meta_classes"]

    action = labels != 13
    verb_values = aggregate["verb_values"]
    verb_index = {value: index for index, value in enumerate(verb_values)}
    verb_targets = np.asarray(
        [verb_index[rows[int(label)]["fields"]["verb_family"]["value"]] for label in labels],
        dtype=np.int64,
    )
    verb = calibration_metrics(
        aggregate["verb_probabilities"][action], verb_targets[action]
    )

    eligible = eligible_tuple_mask(labels, contract)
    object_values = aggregate["object_values"]
    object_index = {value: index for index, value in enumerate(object_values)}
    eligible_ids = contract["evaluation"]["learned_tuple_class_ids"]
    object_probabilities = np.zeros((int(eligible.sum()), len(object_values)))
    object_targets = np.empty(int(eligible.sum()), dtype=np.int64)
    for output_index, sample_index in enumerate(np.flatnonzero(eligible)):
        true_verb = rows[int(labels[sample_index])]["fields"]["verb_family"]["value"]
        family_ids = [
            class_id
            for class_id in eligible_ids
            if rows[class_id]["fields"]["verb_family"]["value"] == true_verb
        ]
        mass = float(probabilities[sample_index, family_ids].sum())
        if mass <= 0:
            raise ValueError("object calibration has zero probability in the true verb family")
        for class_id in family_ids:
            value = rows[class_id]["fields"]["object_class"]["value"]
            object_probabilities[output_index, object_index[value]] += (
                probabilities[sample_index, class_id] / mass
            )
        target_value = rows[int(labels[sample_index])]["fields"]["object_class"]["value"]
        object_targets[output_index] = object_index[target_value]
    objects = calibration_metrics(object_probabilities, object_targets)
    return {"verb": verb, "object_given_ground_truth_verb": objects}


def selective_tuple_metrics(labels, predictions, confidence, contract: dict) -> dict:
    """Risk/coverage summary where abstention always reduces effective correctness."""

    validate_contract(contract)
    labels, predictions, confidence = _aligned_vectors(labels, predictions, confidence)
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("confidence must be finite and between zero and one")
    mask = eligible_tuple_mask(labels, contract)
    correct = (labels[mask] == predictions[mask]).astype(np.float64)
    scores = confidence[mask].astype(np.float64)
    if not len(correct):
        return {
            "eligible_updates": 0,
            "aurc": None,
            "curve": [],
            "thresholds": [],
        }
    order = np.argsort(-scores, kind="stable")
    ordered_correct = correct[order]
    cumulative_risk = 1.0 - np.cumsum(ordered_correct) / np.arange(1, len(correct) + 1)
    curve = [
        {
            "coverage": float((index + 1) / len(correct)),
            "risk": float(cumulative_risk[index]),
        }
        for index in range(len(correct))
    ]
    thresholds = []
    for threshold in (0.5, 0.7, 0.9):
        accepted = scores >= threshold
        thresholds.append(
            {
                "threshold": threshold,
                "accepted": int(accepted.sum()),
                "coverage": float(accepted.mean()),
                "selective_accuracy": float(correct[accepted].mean())
                if accepted.any()
                else None,
                "effective_correctness": float(correct[accepted].sum() / len(correct)),
            }
        )
    return {
        "eligible_updates": int(len(correct)),
        "aurc": float(cumulative_risk.mean()),
        "curve": curve,
        "thresholds": thresholds,
    }
