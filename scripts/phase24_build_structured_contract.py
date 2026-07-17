#!/usr/bin/env python3
"""Build the frozen R5 structured-label contract from development annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
)
from har.structured_contract import CONTRACT_ID, validate_contract


ARTIFACT_VERSION = 1
VERB_PREFIXES = (
    ("Put down ", "put_down"),
    ("Catch ", "catch"),
    ("Consult ", "consult"),
    ("Place ", "place"),
    ("Screw ", "screw"),
    ("Take ", "take"),
    ("Turn ", "turn"),
)
META_SEMANTICS = {
    0: ("consult", "sheets", False),
    1: ("turn", "sheets", False),
    2: ("take", "screwdriver", True),
    3: ("put_down", "screwdriver", True),
    4: ("pick", "unknown", False),
    5: ("pick", "unknown", False),
    6: ("take", "measuring_rod", True),
    7: ("put_down", "measuring_rod", True),
    8: ("take", "component", True),
    9: ("put_down", "component", True),
    10: ("assemble", "system", False),
    11: ("take", "subsystem", True),
    12: ("put_down", "subsystem", True),
    13: ("none", "none", False),
}
ELIGIBLE_TUPLES = [2, 3, 6, 7, 8, 9, 11, 12]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(root: Path, path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def field(value, support, learned, scored, provenance):
    return {
        "value": value,
        "support": support,
        "learned": learned,
        "scored": scored,
        "provenance": provenance,
    }


def normalize_object(value: str) -> str:
    value = re.sub(r"\s*\(x2\)\s*", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "unknown"


def parse_fine_label(label: str) -> tuple[str, str, str]:
    match = re.fullmatch(r"\[(OP\d{3})\]\s+(.+)", label)
    if not match:
        raise ValueError(f"invalid operation-qualified label: {label!r}")
    operation, action = match.groups()
    for prefix, verb in VERB_PREFIXES:
        if action.startswith(prefix):
            return operation, verb, action[len(prefix) :]
    raise ValueError(f"unsupported fine-label verb: {label!r}")


def build_contract(root: Path, csv_path: Path, classes_path: Path, specs_path: Path):
    dataframe = pd.read_csv(csv_path)
    development_subjects = set().union(
        FIT_SUBJECTS, CALIBRATION_SUBJECTS, SELECTION_SUBJECTS
    )
    development = dataframe[dataframe["Subject"].isin(development_subjects)].copy()
    if set(development["Subject"]) != development_subjects:
        raise ValueError("source CSV is missing a development subject")
    if any(subject in FINAL_SUBJECTS for subject in development["Subject"]):
        raise ValueError("development annotation rows include a protected-final subject")
    prefix = development["Action_label"].str.extract(r"^\[(OP\d{3})\]")[0]
    if not (prefix == development["Operation"]).all():
        raise ValueError("Action_label operation prefix disagrees with Operation")
    if not (development["File"].str[:3] == development["Subject"]).all():
        raise ValueError("recording and subject linkage drifted")

    source_classes = json.loads(classes_path.read_text())
    if len(source_classes) != 13:
        raise ValueError("expected exactly 13 prepared action classes")
    class_by_num = {int(row["meta_num"]): row for row in source_classes}
    if set(class_by_num) != set(range(2, 15)):
        raise ValueError("prepared meta class numbers drifted")
    meta_classes = []
    for row in source_classes + [{"id": 13, "meta_num": -1, "label": "background"}]:
        class_id = int(row["id"])
        verb, object_class, discriminative = META_SEMANTICS[class_id]
        if object_class == "unknown":
            object_support, object_provenance = "unsupported", "meta label omits object identity"
        elif object_class == "none":
            object_support, object_provenance = "direct", "background semantics"
        else:
            object_support = "derived"
            object_provenance = "deterministic decomposition of the annotated meta label"
        meta_classes.append(
            {
                "id": class_id,
                "meta_num": int(row["meta_num"]),
                "label": row["label"],
                "fields": {
                    "verb_family": field(
                        verb,
                        "derived" if class_id != 13 else "direct",
                        class_id != 13,
                        class_id != 13,
                        "deterministic decomposition of the annotated meta label",
                    ),
                    "object_class": field(
                        object_class,
                        object_support,
                        discriminative,
                        discriminative,
                        object_provenance,
                    ),
                    "task_step": field(
                        "unknown",
                        "unsupported",
                        False,
                        False,
                        "InHARD has no canonical procedure step or ordinal annotation",
                    ),
                },
            }
        )

    fine_labels = []
    for label, rows in development.groupby("Action_label", sort=True):
        operation, verb, remainder = parse_fine_label(label)
        if set(rows["Operation"]) != {operation}:
            raise ValueError(f"{label}: operation linkage drifted")
        multi_participant = verb in {"place", "screw"}
        object_class = "unknown" if multi_participant else normalize_object(remainder)
        object_support = "ambiguous" if multi_participant else "derived"
        annotations = []
        for meta_num, annotation_rows in rows.groupby("Meta_action_class_number", sort=True):
            source_class = class_by_num[int(meta_num)]
            labels = set(annotation_rows["Meta_action_label"])
            if labels != {source_class["label"]}:
                raise ValueError(f"{label}: meta label text drifted")
            annotations.append(
                {
                    "id": int(source_class["id"]),
                    "meta_num": int(meta_num),
                    "label": source_class["label"],
                    "rows": int(len(annotation_rows)),
                }
            )
        fine_labels.append(
            {
                "source_label": label,
                "operation_id": operation,
                "verb_family": field(
                    verb,
                    "derived",
                    False,
                    False,
                    "parsed from the exact Action_label text",
                ),
                "object_class": field(
                    object_class,
                    object_support,
                    False,
                    False,
                    (
                        "multiple participants are named; singular active-object role is not annotated"
                        if multi_participant
                        else "normalized lexical participant from the exact Action_label text"
                    ),
                ),
                "task_step": field(
                    "unknown",
                    "unsupported",
                    False,
                    False,
                    "Operation and action type do not define a canonical procedure step",
                ),
                "participants": [
                    {
                        "text": remainder,
                        "support": "ambiguous" if multi_participant else "direct",
                    }
                ],
                "meta_annotations": annotations,
                "meta_mapping": "deterministic" if len(annotations) == 1 else "ambiguous",
            }
        )

    ambiguous = sum(row["meta_mapping"] == "ambiguous" for row in fine_labels)
    contract = {
        "artifact_version": ARTIFACT_VERSION,
        "contract_id": CONTRACT_ID,
        "scope": {
            "protocol_id": PROTOCOL_ID,
            "development_roles": ["fit", "calibration", "selection"],
            "excluded_final_subjects": sorted(FINAL_SUBJECTS),
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
        },
        "source_facts": {
            "development_rows": int(len(development)),
            "fine_labels": len(fine_labels),
            "meta_classes": len(source_classes),
            "operations": int(development["Operation"].nunique()),
            "fine_labels_with_ambiguous_meta_mapping": ambiguous,
        },
        "sources": [
            source_record(root, path)
            for path in (csv_path, specs_path, classes_path)
        ],
        "fixed_fields": {
            "actor_role": field(
                "worker",
                "derived",
                False,
                False,
                "single active worker per InHARD recording; no actor assignment target",
            )
        },
        "meta_classes": meta_classes,
        "fine_labels": fine_labels,
        "evaluation": {
            "learned_tuple_class_ids": ELIGIBLE_TUPLES,
            "excluded_from_learned_tuple": [
                "actor_role",
                "background_none",
                "unknown",
                "fixed_with_verb",
                "operation_metadata",
                "unsupported_task_step",
            ],
            "primary_metrics": [
                "verb_macro_f1_non_background",
                "decomposed_meta_action_tuple_macro_f1",
                "decomposed_meta_action_tuple_accuracy",
                "effective_correctness_at_frozen_coverage",
            ],
            "diagnostic_metrics": [
                "object_accuracy_given_correct_verb",
                "verb_brier_nll_ece",
                "object_brier_nll_ece_given_ground_truth_verb",
                "abstention_aurc",
            ],
            "aggregation": "report pooled counts and an unweighted mean over recordings with eligible support; never coerce empty slices to zero",
            "abstention": "unknown on supported ground truth is an abstention that lowers coverage and effective correctness",
        },
    }
    validate_contract(contract)
    return contract


def canonical_json(value: dict) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def build_manifest(root: Path, contract_path: Path, contract: dict) -> dict:
    return {
        "artifact_version": ARTIFACT_VERSION,
        "phase": 24,
        "status": "complete_contract_frozen",
        "decision": "open_r6_progress_baselines",
        "contract": {
            "path": contract_path.resolve().relative_to(root.resolve()).as_posix(),
            "sha256": sha256_file(contract_path),
        },
        "counts": contract["source_facts"],
        "protocol": contract["scope"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--csv", default="data/InHARD/Online/InHARD.csv")
    parser.add_argument("--classes", default="data/processed_xsubject/classes.json")
    parser.add_argument(
        "--specs",
        default="data/InHARD/Online/Labels/Annotation_specs/Annotation_specs.xml",
    )
    parser.add_argument("--contract-out", default="docs/inhard_structured_contract_v1.json")
    parser.add_argument("--manifest-out", default="docs/phase24_results_manifest.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    contract_path = root / args.contract_out
    manifest_path = root / args.manifest_out
    contract = build_contract(root, root / args.csv, root / args.classes, root / args.specs)
    contract_text = canonical_json(contract)
    if args.check:
        if contract_path.read_text() != contract_text:
            raise SystemExit("structured contract differs from development annotations")
        expected_manifest = build_manifest(root, contract_path, contract)
        if manifest_path.read_text() != canonical_json(expected_manifest):
            raise SystemExit("Phase 24 manifest differs from the frozen contract")
        print("PASS: Phase 24 builder reproduces the frozen contract")
        return

    contract_path.write_text(contract_text)
    manifest = build_manifest(root, contract_path, contract)
    manifest_path.write_text(canonical_json(manifest))
    print(
        f"wrote {contract_path} ({contract['source_facts']['fine_labels']} fine labels, "
        f"{contract['source_facts']['fine_labels_with_ambiguous_meta_mapping']} ambiguous meta mappings)"
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
