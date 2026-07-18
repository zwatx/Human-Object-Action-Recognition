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
