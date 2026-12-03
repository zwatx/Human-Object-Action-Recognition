"""Development-only support contract for the frozen four-action benchmark."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .annotation_audit import exactly_one, sha256_file
from .evidence import atomic_write_json
from .protocol import FINAL_SUBJECTS, PROTOCOL_ID, protocol_partitions
from .structured_contract import CONTRACT_ID as STRUCTURED_LABEL_CONTRACT_ID


ARTIFACT_VERSION = 1
CONTRACT_ID = "inhard_target_action_support_v1"
TARGET_CLASSES = {
    2: "Take screwdriver",
    3: "Put down screwdriver",
    8: "Take component",
    9: "Put down component",
}
TARGET_META_CLASS_NUMBERS = {2: 4, 3: 5, 8: 10, 9: 11}
TARGET_PAIRS = {
    "take": (2, 8),
    "put_down": (3, 9),
}
REGISTERED_PAIR_SEGMENTS = {
    "take": {"fit": 516, "selection": 83},
    "put_down": {"fit": 448, "selection": 78},
}
DEVELOPMENT_ROLES = ("fit", "calibration", "selection")


def canonical_json(report: dict) -> str:
    """Serialize a target contract deterministically."""

    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def write_target_contract(report: dict, out: Path) -> None:
    """Atomically publish the JSON-only target contract."""

    atomic_write_json(Path(out), report)


def _source_rows(path: Path, allowed_recordings: set[str]) -> dict[int, dict[str, str]]:
    required = {
        "File",
        "Subject",
        "Action_label",
        "Meta_action_class_number",
        "Meta_action_label",
    }
    rows = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: target source columns are missing")
        for index, row in enumerate(reader):
            if row["File"] in allowed_recordings:
                rows[index] = row
    return rows


def _nested_counts():
    return {"segments": 0, "classes": Counter(), "source_labels": Counter()}


def _serialize_counts(values: dict) -> dict:
    return {
        "segments": int(values["segments"]),
        "classes": {str(key): int(values["classes"][key]) for key in sorted(values["classes"])},
        "source_labels": {
            key: int(values["source_labels"][key])
            for key in sorted(values["source_labels"])
        },
    }


def _input_record(path: Path) -> dict:
    return {
        "path": path.as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_target_contract(
    data: Path,
    data_root: Path,
    *,
    expected_pair_segments: dict | None = None,
    command: list[str] | None = None,
) -> dict:
    """Audit target support without opening arrays, streams, or media.

    The source CSV is read only to link development prepared segments to their
    fine-grained action labels.  Rows for protected-final recordings are never
    retained or included in the report.
    """

    data, data_root = Path(data), Path(data_root)
    index_path = data / "sequence_index.json"
    classes_path = data / "classes.json"
    csv_path = exactly_one(data_root, "**/InHARD.csv")
    index = json.loads(index_path.read_text())
    classes = json.loads(classes_path.read_text())
    class_by_id = {int(row["id"]): row for row in classes}
    missing = sorted(set(TARGET_CLASSES) - set(class_by_id))
    if missing:
        raise ValueError(f"target class ids are missing: {missing}")
    class_labels_match = all(
        str(class_by_id[class_id].get("label")) == label
        for class_id, label in TARGET_CLASSES.items()
    )
    target_meta_numbers_match = all(
        int(class_by_id[class_id].get("meta_num", -1)) == meta_num
        for class_id, meta_num in TARGET_META_CLASS_NUMBERS.items()
    )
    meta_to_class = {
        int(row["meta_num"]): int(row["id"])
        for row in classes
        if int(row.get("meta_num", -1)) >= 0
    }
    partitions = protocol_partitions(index)
    recording_roles = {
        sequence["recording"]: role
        for role in DEVELOPMENT_ROLES
        for sequence in partitions[role]["sequences"]
    }
    allowed_recordings = set(recording_roles)
    if any(recording[:3] in FINAL_SUBJECTS for recording in allowed_recordings):
        raise ValueError("development recording set contains a protected-final subject")
    source_rows = _source_rows(csv_path, allowed_recordings)

    by_role = {role: _nested_counts() for role in DEVELOPMENT_ROLES}
    by_subject = defaultdict(_nested_counts)
    by_recording = defaultdict(_nested_counts)
    by_class = {
        class_id: {role: _nested_counts() for role in DEVELOPMENT_ROLES}
        for class_id in TARGET_CLASSES
    }
    linked_csv_rows = set()
    linkage_issues = []

    for role in DEVELOPMENT_ROLES:
        for sequence in partitions[role]["sequences"]:
            recording = str(sequence["recording"])
            subject = recording[:3]
            for segment in sequence["segments"]:
                class_id = int(segment["class_id"])
                if class_id not in TARGET_CLASSES:
                    continue
                csv_row = int(segment["csv_row"])
                source = source_rows.get(csv_row)
                issue = None
                if source is None:
                    issue = "prepared_csv_row_missing_from_development_source"
                    source_label = "<missing>"
                else:
                    source_label = str(source["Action_label"])
                    source_class = meta_to_class.get(
                        int(source["Meta_action_class_number"])
                    )
                    if csv_row in linked_csv_rows:
                        issue = "duplicate_prepared_csv_row"
                    elif str(source["File"]) != recording:
                        issue = "source_recording_mismatch"
                    elif str(source["Subject"]) != subject:
                        issue = "source_subject_mismatch"
                    elif source_class != class_id:
                        issue = "source_class_mismatch"
                    elif str(source["Meta_action_label"]) != str(segment["label"]):
                        issue = "source_meta_label_mismatch"
                if issue is not None:
                    linkage_issues.append(
                        {
                            "csv_row": csv_row,
                            "recording": recording,
                            "class_id": class_id,
                            "reason": issue,
                        }
                    )
                linked_csv_rows.add(csv_row)
                for values in (
                    by_role[role],
                    by_subject[subject],
                    by_recording[recording],
                    by_class[class_id][role],
                ):
                    values["segments"] += 1
                    values["classes"][class_id] += 1
                    values["source_labels"][source_label] += 1

    source_target_rows = {
        row_index
        for row_index, row in source_rows.items()
        if meta_to_class.get(int(row["Meta_action_class_number"])) in TARGET_CLASSES
    }
    unprepared_source_rows = sorted(source_target_rows - linked_csv_rows)
    if unprepared_source_rows:
        linkage_issues.extend(
            {
                "csv_row": row_index,
                "recording": str(source_rows[row_index]["File"]),
                "class_id": int(
                    meta_to_class[int(source_rows[row_index]["Meta_action_class_number"])]
                ),
                "reason": "development_source_target_row_missing_from_prepared_segments",
            }
            for row_index in unprepared_source_rows
        )

    expected_pair_segments = expected_pair_segments or REGISTERED_PAIR_SEGMENTS
    observed_pair_segments = {
        pair: {
            role: int(sum(by_role[role]["classes"][class_id] for class_id in class_ids))
            for role in DEVELOPMENT_ROLES
        }
        for pair, class_ids in TARGET_PAIRS.items()
    }
    pair_mismatches = {
        pair: {
            role: {
                "expected": int(expected),
                "actual": observed_pair_segments[pair].get(role, 0),
            }
            for role, expected in expected_roles.items()
            if observed_pair_segments[pair].get(role, 0) != int(expected)
        }
        for pair, expected_roles in expected_pair_segments.items()
    }
    pair_mismatches = {pair: values for pair, values in pair_mismatches.items() if values}
    role_presence = {
        str(class_id): {
            role: by_class[class_id][role]["segments"] > 0
            for role in DEVELOPMENT_ROLES
        }
        for class_id in TARGET_CLASSES
    }
    source_linkage_complete = not linkage_issues and linked_csv_rows == source_target_rows
    no_final_subjects_used = not (
        set(by_subject) & set(FINAL_SUBJECTS)
        or any(recording[:3] in FINAL_SUBJECTS for recording in by_recording)
    )
    gates = {
        "target_class_ids_exact": set(TARGET_CLASSES) == {2, 3, 8, 9},
        "target_class_labels_match": class_labels_match,
        "target_meta_class_numbers_match": target_meta_numbers_match,
        "development_roles_only": no_final_subjects_used,
        "source_linkage_complete": source_linkage_complete,
        "all_target_classes_present_in_every_development_role": all(
            all(values.values()) for values in role_presence.values()
        ),
        "registered_pair_totals_reproduced": not pair_mismatches,
    }
    passed = all(gates.values())
    command = command or [
        "scripts/phase38_target_contract.py",
        "--data",
        str(data),
        "--data-root",
        str(data_root),
    ]
    return {
        "artifact_version": ARTIFACT_VERSION,
        "contract_id": CONTRACT_ID,
        "command": list(command),
        "scope": {
            "protocol_id": PROTOCOL_ID,
            "structured_label_contract_id": STRUCTURED_LABEL_CONTRACT_ID,
            "development_roles": list(DEVELOPMENT_ROLES),
            "excluded_final_subjects": sorted(FINAL_SUBJECTS),
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
            "pickle_opened": False,
            "source_csv_final_rows_retained": False,
        },
        "provenance": {
            "inputs": [_input_record(path) for path in (classes_path, index_path, csv_path)],
            "source_csv_rows_retained": len(source_rows),
        },
        "targets": {
            "class_ids": sorted(TARGET_CLASSES),
            "classes": [
                {
                    "class_id": class_id,
                    "meta_class_number": int(class_by_id[class_id]["meta_num"]),
                    "expected_meta_class_number": TARGET_META_CLASS_NUMBERS[class_id],
                    "label": TARGET_CLASSES[class_id],
                }
                for class_id in sorted(TARGET_CLASSES)
            ],
            "pairs": {
                name: {"class_ids": list(class_ids)}
                for name, class_ids in TARGET_PAIRS.items()
            },
        },
        "support": {
            "by_role": {role: _serialize_counts(by_role[role]) for role in DEVELOPMENT_ROLES},
            "by_class": {
                str(class_id): {
                    "label": TARGET_CLASSES[class_id],
                    "by_role": {
                        role: _serialize_counts(by_class[class_id][role])
                        for role in DEVELOPMENT_ROLES
                    },
                }
                for class_id in sorted(TARGET_CLASSES)
            },
            "by_subject": {
                subject: {
                    "role": next(
                        role for role in DEVELOPMENT_ROLES if subject in partitions[role]["subjects"]
                    ),
                    **_serialize_counts(values),
                }
                for subject, values in sorted(by_subject.items())
            },
            "by_recording": {
                recording: {
                    "subject": recording[:3],
                    "role": recording_roles[recording],
                    **_serialize_counts(values),
                }
                for recording, values in sorted(by_recording.items())
            },
            "source_label_presence_by_role": {
                label: {
                    role: int(by_role[role]["source_labels"][label])
                    for role in DEVELOPMENT_ROLES
                }
                for label in sorted(
                    set().union(
                        *(set(by_role[role]["source_labels"]) for role in DEVELOPMENT_ROLES)
                    )
                )
            },
        },
        "gate": {
            "registered_pair_segments": expected_pair_segments,
            "observed_pair_segments": observed_pair_segments,
            "pair_mismatches": pair_mismatches,
            "role_presence_by_class": role_presence,
            "source_linkage_issues": sorted(
                linkage_issues,
                key=lambda row: (row["csv_row"], row["reason"]),
            ),
            "checks": gates,
            "passed": passed,
            "decision": (
                "pass_freeze_four_coarse_target_classes"
                if passed
                else "stop_do_not_run_target_benchmarks"
            ),
        },
    }
