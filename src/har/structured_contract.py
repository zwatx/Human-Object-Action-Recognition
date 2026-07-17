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
