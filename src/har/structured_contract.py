"""Strict structured-label contract helpers for InHARD.

The contract deliberately separates the 13-class model ontology from the
fine-grained source annotations.  Decomposing a predicted meta-action into a
verb and object does not make the object an independently learned target.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


ARTIFACT_VERSION = 1
CONTRACT_ID = "inhard_structured_label_v1"
SUPPORT_LEVELS = frozenset({"direct", "derived", "ambiguous", "unsupported"})
FIELD_KEYS = frozenset({"value", "support", "learned", "scored", "provenance"})
CONTRACT_KEYS = frozenset(
    {
        "artifact_version",
        "contract_id",
        "scope",
        "source_facts",
        "sources",
        "fixed_fields",
        "meta_classes",
        "fine_labels",
        "evaluation",
    }
)
META_KEYS = frozenset({"id", "meta_num", "label", "fields"})
FINE_KEYS = frozenset(
    {
        "source_label",
        "operation_id",
        "verb_family",
        "object_class",
        "task_step",
        "participants",
        "meta_annotations",
        "meta_mapping",
    }
)
META_ANNOTATION_KEYS = frozenset({"id", "meta_num", "label", "rows"})
OPERATION_PATTERN = re.compile(r"^\[(OP\d{3})\]\s+(.+)$")


class ContractError(ValueError):
    """A structured-label contract violated its frozen schema."""


def load_contract(path: str | Path) -> dict:
    contract = json.loads(Path(path).read_text())
    validate_contract(contract)
    return contract


def _validate_field(field: object, location: str) -> None:
    if not isinstance(field, dict) or set(field) != FIELD_KEYS:
        raise ContractError(f"{location}: field schema drifted")
    if not isinstance(field["value"], str) or not field["value"]:
        raise ContractError(f"{location}: value must be a non-empty string")
    if field["support"] not in SUPPORT_LEVELS:
        raise ContractError(f"{location}: invalid support level")
    if not isinstance(field["learned"], bool) or not isinstance(field["scored"], bool):
        raise ContractError(f"{location}: learned/scored flags must be boolean")
    if not isinstance(field["provenance"], str) or not field["provenance"]:
        raise ContractError(f"{location}: provenance must be non-empty")
    if field["scored"] and not field["learned"]:
        raise ContractError(f"{location}: an unlearned field cannot be scored")
    if field["scored"] and field["support"] in {"ambiguous", "unsupported"}:
        raise ContractError(f"{location}: ambiguous/unsupported fields cannot be scored")


def validate_contract(contract: object) -> None:
    if not isinstance(contract, dict) or set(contract) != CONTRACT_KEYS:
        raise ContractError("contract top-level schema drifted")
    if contract["artifact_version"] != ARTIFACT_VERSION:
        raise ContractError("contract artifact version drifted")
    if contract["contract_id"] != CONTRACT_ID:
        raise ContractError("contract id drifted")

    scope = contract["scope"]
    expected_scope = {
        "protocol_id",
        "development_roles",
        "excluded_final_subjects",
        "protected_final_arrays_opened",
        "protected_final_media_opened",
    }
    if not isinstance(scope, dict) or set(scope) != expected_scope:
        raise ContractError("scope schema drifted")
    if scope["protocol_id"] != "inhard_subject_dev_v1":
        raise ContractError("protocol id drifted")
    if scope["development_roles"] != ["fit", "calibration", "selection"]:
        raise ContractError("development roles drifted")
    if scope["excluded_final_subjects"] != ["P02", "P05", "P06", "P07"]:
        raise ContractError("protected-final subject set drifted")
    if scope["protected_final_arrays_opened"] is not False or scope[
        "protected_final_media_opened"
    ] is not False:
        raise ContractError("protected-final contract was violated")

    facts = contract["source_facts"]
    expected_facts = {
        "development_rows",
        "fine_labels",
        "meta_classes",
        "operations",
        "fine_labels_with_ambiguous_meta_mapping",
    }
    if not isinstance(facts, dict) or set(facts) != expected_facts:
        raise ContractError("source facts schema drifted")
    if facts != {
        "development_rows": 3589,
        "fine_labels": 102,
        "meta_classes": 13,
        "operations": 7,
        "fine_labels_with_ambiguous_meta_mapping": 21,
    }:
        raise ContractError("registered InHARD source facts drifted")

    sources = contract["sources"]
    if not isinstance(sources, list) or len(sources) != 3:
        raise ContractError("source provenance must contain exactly three files")
    for source in sources:
        if (
            not isinstance(source, dict)
            or set(source) != {"path", "bytes", "sha256"}
            or not isinstance(source["path"], str)
            or not isinstance(source["bytes"], int)
            or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
        ):
            raise ContractError("source provenance row drifted")
    if [source["path"] for source in sources] != [
        "data/InHARD/Online/InHARD.csv",
        "data/InHARD/Online/Labels/Annotation_specs/Annotation_specs.xml",
        "data/processed_xsubject/classes.json",
    ]:
        raise ContractError("source provenance paths drifted")

    fixed = contract["fixed_fields"]
    if set(fixed) != {"actor_role"}:
        raise ContractError("fixed field set drifted")
    _validate_field(fixed["actor_role"], "fixed_fields.actor_role")
    if fixed["actor_role"]["value"] != "worker" or fixed["actor_role"]["learned"]:
        raise ContractError("actor role must remain fixed and unlearned")

    meta_rows = contract["meta_classes"]
    if not isinstance(meta_rows, list) or len(meta_rows) != 14:
        raise ContractError("meta class map must contain 13 actions plus background")
    if [row.get("id") for row in meta_rows] != list(range(14)):
        raise ContractError("meta class ids must be contiguous and ordered")
    meta_by_num = {}
    for row in meta_rows:
        if not isinstance(row, dict) or set(row) != META_KEYS:
            raise ContractError("meta class schema drifted")
        if set(row["fields"]) != {"verb_family", "object_class", "task_step"}:
            raise ContractError(f"meta class {row['id']}: field set drifted")
        for name, field in row["fields"].items():
            _validate_field(field, f"meta_classes[{row['id']}].{name}")
        if row["meta_num"] >= 0:
            if row["meta_num"] in meta_by_num:
                raise ContractError("duplicate meta class number")
            meta_by_num[row["meta_num"]] = row
    if set(meta_by_num) != set(range(2, 15)):
        raise ContractError("meta class numbers drifted")
    background = meta_rows[13]
    if (
        background["meta_num"] != -1
        or background["label"] != "background"
        or background["fields"]["verb_family"]["value"] != "none"
        or background["fields"]["object_class"]["value"] != "none"
    ):
        raise ContractError("background none semantics drifted")
    for class_id in (4, 5):
        if meta_rows[class_id]["fields"]["object_class"]["value"] != "unknown":
            raise ContractError("unsupported picking objects must remain unknown")
    if any(
        not meta_rows[class_id]["fields"]["verb_family"]["scored"]
        for class_id in range(13)
    ) or meta_rows[13]["fields"]["verb_family"]["scored"]:
        raise ContractError("non-background verb scoring contract drifted")

    fine_rows = contract["fine_labels"]
    if not isinstance(fine_rows, list) or len(fine_rows) != 102:
        raise ContractError("fine-label map must contain exactly 102 labels")
    labels = set()
    ambiguous = 0
    annotation_rows = 0
    operations = set()
    fine_verbs = set()
    for row in fine_rows:
        if not isinstance(row, dict) or set(row) != FINE_KEYS:
            raise ContractError("fine-label schema drifted")
        label = row["source_label"]
        match = OPERATION_PATTERN.fullmatch(label) if isinstance(label, str) else None
        if not match or match.group(1) != row["operation_id"]:
            raise ContractError(f"fine label operation linkage drifted: {label!r}")
        if label in labels:
            raise ContractError(f"duplicate fine label: {label}")
        labels.add(label)
        operations.add(row["operation_id"])
        _validate_field(row["verb_family"], f"fine_labels[{label}].verb_family")
        _validate_field(row["object_class"], f"fine_labels[{label}].object_class")
        _validate_field(row["task_step"], f"fine_labels[{label}].task_step")
        fine_verbs.add(row["verb_family"]["value"])
        if row["task_step"]["support"] != "unsupported" or row["task_step"]["value"] != "unknown":
            raise ContractError("InHARD task steps must remain unsupported")
        if not isinstance(row["participants"], list) or not row["participants"]:
            raise ContractError(f"{label}: participant evidence is missing")
        for participant in row["participants"]:
            if (
                not isinstance(participant, dict)
                or set(participant) != {"text", "support"}
                or not isinstance(participant["text"], str)
                or not participant["text"]
                or participant["support"] not in {"direct", "ambiguous"}
            ):
                raise ContractError(f"{label}: participant schema drifted")
        annotations = row["meta_annotations"]
        if not isinstance(annotations, list) or not annotations:
            raise ContractError(f"{label}: meta annotations are missing")
        annotation_nums = []
        for annotation in annotations:
            if not isinstance(annotation, dict) or set(annotation) != META_ANNOTATION_KEYS:
                raise ContractError(f"{label}: meta annotation schema drifted")
            expected = meta_by_num.get(annotation["meta_num"])
            if (
                expected is None
                or expected["id"] != annotation["id"]
                or expected["label"] != annotation["label"]
                or not isinstance(annotation["rows"], int)
                or annotation["rows"] <= 0
            ):
                raise ContractError(f"{label}: invalid meta annotation linkage")
            annotation_nums.append(annotation["meta_num"])
            annotation_rows += annotation["rows"]
        if annotation_nums != sorted(set(annotation_nums)):
            raise ContractError(f"{label}: meta annotations must be unique and ordered")
        expected_mapping = "deterministic" if len(annotations) == 1 else "ambiguous"
        if row["meta_mapping"] != expected_mapping:
            raise ContractError(f"{label}: meta mapping status drifted")
        ambiguous += int(expected_mapping == "ambiguous")
    if ambiguous != facts["fine_labels_with_ambiguous_meta_mapping"]:
        raise ContractError("ambiguous fine-label mapping count drifted")
    if annotation_rows != facts["development_rows"]:
        raise ContractError("fine-label annotation rows do not cover development data")
    if operations != {f"OP0{value}0" for value in range(1, 8)}:
        raise ContractError("fine-label operation set drifted")
    if fine_verbs != {"catch", "consult", "place", "put_down", "screw", "take", "turn"}:
        raise ContractError("fine-label verb set drifted")

    evaluation = contract["evaluation"]
    expected_evaluation = {
        "learned_tuple_class_ids",
        "excluded_from_learned_tuple",
        "primary_metrics",
        "diagnostic_metrics",
        "aggregation",
        "abstention",
    }
    if not isinstance(evaluation, dict) or set(evaluation) != expected_evaluation:
        raise ContractError("evaluation schema drifted")
    eligible = evaluation["learned_tuple_class_ids"]
    if eligible != [2, 3, 6, 7, 8, 9, 11, 12]:
        raise ContractError("discriminative Take/Put tuple slice drifted")
    for class_id in eligible:
        fields = meta_rows[class_id]["fields"]
        if not fields["verb_family"]["scored"] or not fields["object_class"]["scored"]:
            raise ContractError("eligible tuple contains an unscored component")
    excluded = evaluation["excluded_from_learned_tuple"]
    if set(excluded) != {
        "actor_role",
        "background_none",
        "unknown",
        "fixed_with_verb",
        "operation_metadata",
        "unsupported_task_step",
    }:
        raise ContractError("learned tuple exclusions drifted")
    if evaluation["primary_metrics"] != [
        "verb_macro_f1_non_background",
        "decomposed_meta_action_tuple_macro_f1",
        "decomposed_meta_action_tuple_accuracy",
        "effective_correctness_at_frozen_coverage",
    ] or evaluation["diagnostic_metrics"] != [
        "object_accuracy_given_correct_verb",
        "verb_brier_nll_ece",
        "object_brier_nll_ece_given_ground_truth_verb",
        "abstention_aurc",
    ]:
        raise ContractError("registered metric set drifted")
    if not isinstance(evaluation["aggregation"], str) or not isinstance(
        evaluation["abstention"], str
    ):
        raise ContractError("evaluation policy text drifted")


def _meta_index(contract: dict) -> dict[int, dict]:
    return {int(row["id"]): row for row in contract["meta_classes"]}


def map_meta_class(contract: dict, class_id: int) -> dict:
    validate_contract(contract)
    try:
        return _meta_index(contract)[int(class_id)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"unknown meta class id: {class_id!r}") from exc


def map_source_annotation(
    contract: dict, source_label: str, *, meta_num: int | None = None
) -> dict:
    validate_contract(contract)
    matches = [row for row in contract["fine_labels"] if row["source_label"] == source_label]
    if len(matches) != 1:
        raise ContractError(f"unknown or duplicate source label: {source_label!r}")
    row = matches[0]
    if meta_num is not None and int(meta_num) not in {
        annotation["meta_num"] for annotation in row["meta_annotations"]
    }:
        raise ContractError(
            f"{source_label!r} has no registered annotation for meta class {meta_num}"
        )
    return row


def eligible_tuple_mask(labels, contract: dict) -> np.ndarray:
    validate_contract(contract)
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return np.isin(labels, contract["evaluation"]["learned_tuple_class_ids"])


def aggregate_component_probabilities(probabilities, contract: dict) -> dict:
    """Aggregate meta-class probabilities into honest component distributions."""

    validate_contract(contract)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 14:
        raise ValueError("meta probabilities must have shape (N, 14)")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("meta probabilities must be finite and nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("meta probabilities must sum to one")

    rows = contract["meta_classes"]
    verb_values = sorted({row["fields"]["verb_family"]["value"] for row in rows})
    object_values = sorted(
        {
            rows[class_id]["fields"]["object_class"]["value"]
            for class_id in contract["evaluation"]["learned_tuple_class_ids"]
        }
    )
    verb = np.zeros((len(probabilities), len(verb_values)), dtype=np.float64)
    objects = np.zeros((len(probabilities), len(object_values)), dtype=np.float64)
    verb_index = {value: index for index, value in enumerate(verb_values)}
    object_index = {value: index for index, value in enumerate(object_values)}
    eligible = set(contract["evaluation"]["learned_tuple_class_ids"])
    for row in rows:
        class_id = row["id"]
        verb[:, verb_index[row["fields"]["verb_family"]["value"]]] += probabilities[
            :, class_id
        ]
        if class_id in eligible:
            objects[:, object_index[row["fields"]["object_class"]["value"]]] += probabilities[
                :, class_id
            ]
    object_mass = objects.sum(axis=1)
    normalized_objects = np.divide(
        objects,
        object_mass[:, None],
        out=np.zeros_like(objects),
        where=object_mass[:, None] > 0,
    )
    return {
        "verb_values": verb_values,
        "verb_probabilities": verb,
        "object_values": object_values,
        "object_probabilities": normalized_objects,
        "object_supported_mass": object_mass,
    }
