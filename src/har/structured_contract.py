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
