"""Bounded frozen-feature target-action probe for the Phase 21 RGB cache.

The probe deliberately has no checkpoint-selection step.  It fits a fixed
regularized linear classifier on fit-role target updates and reports its one
calibration-role evaluation beside deterministic negative controls.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from .evaluate import object_identity_metrics
from .local_rgb import canonical_array_digest
from .local_rgb_expert import (
    CONTROL_SEED as PHASE21_CONTROL_SEED,
    TRANSFORM_CONTRACT,
    LocalRGBDatasetData,
    build_arm_features,
    fit_normalization,
)
from .protocol import CALIBRATION_SUBJECTS, FIT_SUBJECTS, protocol_partitions


ARTIFACT_VERSION = 1
CONTROL_SEED = 380002
TARGET_CLASS_IDS = (2, 3, 8, 9)
VERB_FAMILIES = {
    "take": (2, 8),
    "put_down": (3, 9),
}
CLASS_TO_FAMILY = {
    class_id: family
    for family, class_ids in VERB_FAMILIES.items()
    for class_id in class_ids
}
CLASS_NAMES = {
    2: "take_screwdriver",
    3: "put_down_screwdriver",
    8: "take_component",
    9: "put_down_component",
}


@dataclass(frozen=True)
class ProbeRows:
    """Target update rows and their frozen role/recording membership."""

    fit: np.ndarray
    calibration: np.ndarray
    recordings: np.ndarray
    availability: np.ndarray


def _seed(*parts: object) -> int:
    source = "\0".join((str(CONTROL_SEED), *(str(part) for part in parts)))
    return int.from_bytes(hashlib.sha256(source.encode("utf-8")).digest()[:8], "little")


def target_probe_rows(dataset: LocalRGBDatasetData) -> ProbeRows:
    """Select only available target updates, retaining all recording boundaries."""

    partitions = protocol_partitions(dataset.sequence_index)
    if set(partitions["fit"]["subjects"]) != set(FIT_SUBJECTS) or set(
        partitions["calibration"]["subjects"]
    ) != set(CALIBRATION_SUBJECTS):
        raise ValueError("target probe subject roles drifted")
    labels = np.asarray(dataset.labels, dtype=np.int64)
    availability = np.asarray(dataset.availability, dtype=bool)
    if labels.shape != availability.shape:
        raise ValueError("target probe labels and availability do not align")
    target = np.isin(labels, TARGET_CLASS_IDS)
    fit = np.asarray(partitions["fit"]["indices"], dtype=np.int64)
    calibration = np.asarray(partitions["calibration"]["indices"], dtype=np.int64)
    fit = fit[target[fit] & availability[fit]]
    calibration = calibration[target[calibration] & availability[calibration]]
    if not len(fit) or not len(calibration):
        raise ValueError("target probe needs available target rows in fit and calibration")
    expected = set(TARGET_CLASS_IDS)
    for role, indices in (("fit", fit), ("calibration", calibration)):
        support = set(labels[indices].tolist())
        if support != expected:
            raise ValueError(
                f"target {role} rows lack classes {sorted(expected - support)}"
            )
    recordings = recording_vector(dataset)
    if not set(np.unique(recordings[fit])).issubset(
        {row["recording"] for row in partitions["fit"]["sequences"]}
    ):
        raise ValueError("target fit rows crossed the frozen recording role")
    if not set(np.unique(recordings[calibration])).issubset(
        {row["recording"] for row in partitions["calibration"]["sequences"]}
    ):
        raise ValueError("target calibration rows crossed the frozen recording role")
    return ProbeRows(
        fit=fit,
        calibration=calibration,
        recordings=recordings,
        availability=availability,
    )


def recording_vector(dataset: LocalRGBDatasetData) -> np.ndarray:
    """Return the exact source recording for every cache update."""

    output = np.full(len(dataset.labels), "", dtype="U16")
    cursor = 0
    for recording in dataset.recordings:
        if (
            recording.start != cursor
            or recording.stop <= recording.start
            or recording.stop > len(output)
        ):
            raise ValueError("target probe recording boundaries are not contiguous")
        output[recording.start : recording.stop] = recording.recording
        cursor = recording.stop
    if cursor != len(output) or not np.all(output != ""):
        raise ValueError("target probe recording boundaries do not cover all rows")
    return output


def temporal_shuffle_within_recording(
    features: np.ndarray, dataset: LocalRGBDatasetData
) -> tuple[np.ndarray, np.ndarray]:
    """Permute feature rows only inside each complete source recording."""

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) != len(dataset.labels):
        raise ValueError("temporal control features do not align with source rows")
    shuffled = features.copy()
    source_rows = np.arange(len(features), dtype=np.int64)
    for recording in dataset.recordings:
        rows = np.arange(recording.start, recording.stop, dtype=np.int64)
        if len(rows) > 1:
            order = np.random.default_rng(_seed("temporal", recording.recording)).permutation(rows)
            shuffled[rows] = features[order]
            source_rows[rows] = order
    return shuffled, source_rows


def wrong_object_labels(labels: np.ndarray) -> np.ndarray:
    """Swap screwdriver/component labels while preserving the Take/Put family."""

    labels = np.asarray(labels, dtype=np.int64)
    output = labels.copy()
    swaps = {2: 8, 8: 2, 3: 9, 9: 3}
    for source, destination in swaps.items():
        output[labels == source] = destination
    if not np.isin(output, TARGET_CLASS_IDS).all():
        raise ValueError("wrong-object control received a non-target class")
    if any(
        CLASS_TO_FAMILY[int(left)] != CLASS_TO_FAMILY[int(right)]
        for left, right in zip(labels, output)
    ):
        raise ValueError("wrong-object control changed a verb family")
    return output


def _fit_and_predict(
    features: np.ndarray,
    labels: np.ndarray,
    rows: ProbeRows,
    *,
    fit_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Fit one fixed linear probe using fit rows only, then predict calibration."""

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if features.ndim != 2 or labels.shape != (len(features),):
        raise ValueError("linear probe features and labels do not align")
    train_labels = (
        labels[rows.fit]
        if fit_labels is None
        else np.asarray(fit_labels, dtype=np.int64)
    )
    if train_labels.shape != (len(rows.fit),) or not np.isin(
        train_labels, TARGET_CLASS_IDS
    ).all():
        raise ValueError("linear probe fit labels must be the four frozen target classes")
    normalized, mean, std = fit_normalization(features, rows.fit)
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        random_state=CONTROL_SEED,
        solver="lbfgs",
    )
    model.fit(normalized[rows.fit], train_labels)
    if not np.array_equal(
        np.asarray(model.classes_, dtype=np.int64), np.asarray(TARGET_CLASS_IDS)
    ):
        raise ValueError("linear probe fit lost a frozen target class")
    predictions = model.predict(normalized[rows.calibration]).astype(np.int64, copy=False)
    iterations = np.asarray(model.n_iter_, dtype=np.int64)
    return predictions, {
        "kind": "sklearn_logistic_regression_multinomial_linear_probe",
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 500,
        "solver": "lbfgs",
        "random_state": CONTROL_SEED,
        "iterations": iterations.tolist(),
        "converged": bool(np.all(iterations < 500)),
        "classes_sha256": canonical_array_digest(
            np.asarray(model.classes_, dtype=np.int64)
        ),
        "coefficient_sha256": canonical_array_digest(
            np.asarray(model.coef_, dtype=np.float64)
        ),
        "intercept_sha256": canonical_array_digest(
            np.asarray(model.intercept_, dtype=np.float64)
        ),
        "fit_normalization": {
            "fit_rows": int(len(rows.fit)),
            "mean_sha256": canonical_array_digest(mean),
            "std_sha256": canonical_array_digest(std),
        },
    }


def target_metrics(labels: np.ndarray, predictions: np.ndarray, recordings: np.ndarray) -> dict:
    """Report target-only identity metrics with explicit per-class and subject rows."""

    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    recordings = np.asarray(recordings)
    if labels.shape != predictions.shape or labels.shape != recordings.shape:
        raise ValueError("target probe metric inputs do not align")
    if (
        not len(labels)
        or not np.isin(labels, TARGET_CLASS_IDS).all()
        or not np.isin(predictions, TARGET_CLASS_IDS).all()
    ):
        raise ValueError("target probe metrics require only the four target classes")
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=TARGET_CLASS_IDS, zero_division=0
    )
    macro_f1 = float(np.mean(f1))
    local_labels = np.searchsorted(TARGET_CLASS_IDS, labels)
    local_predictions = np.searchsorted(TARGET_CLASS_IDS, predictions)
    identity = object_identity_metrics(
        local_labels,
        local_predictions,
        [CLASS_NAMES[class_id] for class_id in TARGET_CLASS_IDS],
        groups={
            "take": [CLASS_NAMES[2], CLASS_NAMES[8]],
            "put_down": [CLASS_NAMES[3], CLASS_NAMES[9]],
        },
    )["pooled"]
    per_class = {
        str(class_id): {
            "name": CLASS_NAMES[class_id],
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, class_id in enumerate(TARGET_CLASS_IDS)
    }
    by_subject = {}
    for subject in sorted(CALIBRATION_SUBJECTS):
        selected = np.char.startswith(recordings.astype("U16"), subject)
        if not selected.any():
            raise ValueError(f"target calibration data is missing {subject}")
        _, _, subject_f1, subject_support = precision_recall_fscore_support(
            labels[selected], predictions[selected], labels=TARGET_CLASS_IDS, zero_division=0
        )
        subject_identity = object_identity_metrics(
            np.searchsorted(TARGET_CLASS_IDS, labels[selected]),
            np.searchsorted(TARGET_CLASS_IDS, predictions[selected]),
            [CLASS_NAMES[class_id] for class_id in TARGET_CLASS_IDS],
            groups={
                "take": [CLASS_NAMES[2], CLASS_NAMES[8]],
                "put_down": [CLASS_NAMES[3], CLASS_NAMES[9]],
            },
        )["pooled"]
        by_subject[subject] = {
            "updates": int(selected.sum()),
            "target_macro_f1": float(np.mean(subject_f1)),
            "accuracy": float(np.mean(labels[selected] == predictions[selected])),
            "object_accuracy_given_correct_verb": subject_identity[
                "object_acc_given_verb"
            ],
            "same_family_confusion_rate": subject_identity[
                "object_confusion_rate"
            ],
            "cross_verb_rate": subject_identity["cross_verb_rate"],
            "per_class_support": {
                str(class_id): int(subject_support[index])
                for index, class_id in enumerate(TARGET_CLASS_IDS)
            },
        }
    return {
        "updates": int(len(labels)),
        "target_macro_f1": macro_f1,
        "accuracy": float(np.mean(labels == predictions)),
        "object_accuracy_given_correct_verb": identity["object_acc_given_verb"],
        "same_family_confusion_rate": identity["object_confusion_rate"],
        "cross_verb_rate": identity["cross_verb_rate"],
        "per_class": per_class,
        "by_subject": by_subject,
    }


def coverage_metrics(dataset: LocalRGBDatasetData, rows: ProbeRows) -> dict:
    labels = np.asarray(dataset.labels, dtype=np.int64)
    target = np.isin(labels, TARGET_CLASS_IDS)
    output = {"all_target_updates": int(target.sum()), "by_role": {}}
    partitions = protocol_partitions(dataset.sequence_index)
    for role in ("fit", "calibration"):
        role_rows = np.asarray(partitions[role]["indices"], dtype=np.int64)
        role_target = role_rows[target[role_rows]]
        available = dataset.availability[role_target]
        output["by_role"][role] = {
            "all_updates": int(len(role_rows)),
            "target_updates": int(len(role_target)),
            "available_target_updates": int(available.sum()),
            "target_coverage": float(len(role_target) / len(role_rows)) if len(role_rows) else 0.0,
            "available_target_coverage": float(available.mean()) if len(available) else 0.0,
            "available_target_updates_by_class": {
                str(class_id): int(
                    np.count_nonzero(
                        (labels[role_target] == class_id) & available
                    )
                )
                for class_id in TARGET_CLASS_IDS
            },
        }
    output["fit_rows_used"] = int(len(rows.fit))
    output["calibration_rows_used"] = int(len(rows.calibration))
    return output


def _condition(
    name: str,
    features: np.ndarray,
    dataset: LocalRGBDatasetData,
    rows: ProbeRows,
    *,
    fit_labels: np.ndarray | None = None,
    is_control: bool,
    semantics: str,
) -> tuple[dict, np.ndarray]:
    predictions, model = _fit_and_predict(features, dataset.labels, rows, fit_labels=fit_labels)
    metrics = target_metrics(
        dataset.labels[rows.calibration],
        predictions,
        rows.recordings[rows.calibration],
    )
    return {
        "name": name,
        "is_control": is_control,
        "semantics": semantics,
        "feature_sha256": canonical_array_digest(features),
        "fit_feature_sha256": canonical_array_digest(features[rows.fit]),
        "calibration_feature_sha256": canonical_array_digest(
            features[rows.calibration]
        ),
        "model": model,
        "metrics": metrics,
    }, predictions


def run_target_probe(dataset: LocalRGBDatasetData) -> tuple[dict, dict[str, np.ndarray]]:
    """Run B2 entirely on fit/calibration target rows and return JSON-safe evidence."""

    rows = target_probe_rows(dataset)
    ordered, _ = build_arm_features(dataset, "ordered_grid_position")
    temporal, temporal_sources = temporal_shuffle_within_recording(ordered, dataset)
    spatial, _ = build_arm_features(dataset, "relative_cell_permutation")
    local_cls, _ = build_arm_features(dataset, "ordered_cls")
    swapped = wrong_object_labels(dataset.labels[rows.fit])
    conditions: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    definitions = (
        ("ordered", ordered, None, False, "causal_two_slot_localized_grid_and_applied_center"),
        (
            "temporal_shuffle",
            temporal,
            None,
            True,
            "same_feature_rows_permuted_only_within_complete_recording",
        ),
        ("spatial_permutation", spatial, None, True, "fixed_per_recording_3x3_cell_permutation"),
        (
            "wrong_object",
            ordered,
            swapped,
            True,
            "fit_labels_swapped_within_true_take_or_put_down_family",
        ),
        (
            "localized_cls",
            local_cls,
            None,
            True,
            "two_slot_localized_crop_cls_without_grid_or_position",
        ),
    )
    for name, features, fit_labels, is_control, semantics in definitions:
        conditions[name], predictions[name] = _condition(
            name,
            features,
            dataset,
            rows,
            fit_labels=fit_labels,
            is_control=is_control,
            semantics=semantics,
        )

    control_names = [name for name, value in conditions.items() if value["is_control"]]
    strongest = max(control_names, key=lambda name: conditions[name]["metrics"]["target_macro_f1"])
    by_subject = {}
    for subject in sorted(CALIBRATION_SUBJECTS):
        subject_controls = {
            name: conditions[name]["metrics"]["by_subject"][subject]["target_macro_f1"]
            for name in control_names
        }
        best_name = max(subject_controls, key=subject_controls.get)
        ordered_f1 = conditions["ordered"]["metrics"]["by_subject"][subject]["target_macro_f1"]
        by_subject[subject] = {
            "ordered_target_macro_f1": ordered_f1,
            "strongest_control": best_name,
            "strongest_control_target_macro_f1": subject_controls[best_name],
            "evidence_vs_strongest_control": ordered_f1 - subject_controls[best_name],
        }
    family_semantics = bool(
        np.array_equal(
            np.asarray(
                [
                    CLASS_TO_FAMILY[int(value)]
                    for value in dataset.labels[rows.fit]
                ],
                dtype="U8",
            ),
            np.asarray([CLASS_TO_FAMILY[int(value)] for value in swapped], dtype="U8"),
        )
        and all(np.isin(value, TARGET_CLASS_IDS).all() for value in predictions.values())
    )
    ordered_f1 = conditions["ordered"]["metrics"]["target_macro_f1"]
    strongest_f1 = conditions[strongest]["metrics"]["target_macro_f1"]
    gate_checks = {
        "ordered_strictly_beats_strongest_supported_control": ordered_f1 > strongest_f1,
        "nonnegative_evidence_on_both_calibration_subjects": all(
            row["evidence_vs_strongest_control"] >= 0.0 for row in by_subject.values()
        ),
        "target_verb_family_semantics_preserved": family_semantics,
        "temporal_shuffle_stays_within_recording_boundaries": all(
            rows.recordings[index] == rows.recordings[source]
            for index, source in enumerate(temporal_sources)
        ),
        "all_linear_probes_converged": all(
            condition["model"]["converged"] for condition in conditions.values()
        ),
    }
    passed = sum(gate_checks.values())
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": "phase38_target_action_frozen_feature_probe",
        "target_class_ids": list(TARGET_CLASS_IDS),
        "target_classes": {str(key): value for key, value in CLASS_NAMES.items()},
        "protocol": {
            "fit_subjects": sorted(FIT_SUBJECTS),
            "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            "selection_used_for_fit_checkpoint_or_threshold": False,
            "protected_final_used_for_fit_checkpoint_or_threshold": False,
            "checkpoint_selection": "none_fixed_linear_probe",
            "threshold_selection": "none_argmax_only",
            "calibration_role_use": "evaluation_only_no_model_or_threshold_selection",
            "fit_indices_sha256": canonical_array_digest(rows.fit),
            "calibration_indices_sha256": canonical_array_digest(rows.calibration),
            "calibration_labels_sha256": canonical_array_digest(
                dataset.labels[rows.calibration]
            ),
            "calibration_recordings_sha256": canonical_array_digest(
                rows.recordings[rows.calibration]
            ),
        },
        "feature_contract": {
            "ordered": TRANSFORM_CONTRACT["ordered_grid_position"],
            "spatial_permutation": TRANSFORM_CONTRACT["relative_cell_permutation"],
            "benchmark_cls": {
                "supported": True,
                "condition": "localized_cls",
                "contract": TRANSFORM_CONTRACT["ordered_cls"],
                "scope": "Phase 21 localized hand-adjacent crop CLS",
            },
            "global_cls": {
                "supported": False,
                "reason": (
                    "Phase 21 cache contains causal hand-adjacent crop CLS/grid "
                    "features, not a full-frame global CLS artifact."
                ),
            },
        },
        "coverage": coverage_metrics(dataset, rows),
        "controls": {
            "temporal_seed": CONTROL_SEED,
            "phase21_spatial_seed": PHASE21_CONTROL_SEED,
            "temporal_source_rows_sha256": canonical_array_digest(temporal_sources),
            "wrong_object_fit_labels_sha256": canonical_array_digest(swapped),
            "wrong_object_preserves_verb_family": family_semantics,
        },
        "conditions": conditions,
        "gate": {
            "strongest_supported_control": strongest,
            "ordered_target_macro_f1": ordered_f1,
            "strongest_control_target_macro_f1": strongest_f1,
            "ordered_minus_strongest_control": ordered_f1 - strongest_f1,
            "by_subject": by_subject,
            "checks": {
                **gate_checks,
                "passed": passed,
                "failed": len(gate_checks) - passed,
                "total": len(gate_checks),
            },
            "decision": (
                "continue_to_target_fusion_screen"
                if passed == len(gate_checks)
                else "stop_before_target_fusion_screen"
            ),
        },
    }
    return report, predictions
