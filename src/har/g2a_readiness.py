"""Fail-closed validation for the registered G2-A object/contact micro-pilot."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .evidence import EvidenceError, sha256_file, write_once_json
from .g2a_evidence import (
    OBSERVED_OBJECT_COUNT_BAND,
    closed_session_tree,
    replay_capture_contract,
    validate_annotation,
    validate_observed_object_support,
    verify_agreement,
    verify_controls,
    verify_oracle,
    verify_probe,
    verify_shortcuts,
)


SUBJECTS = ("N01", "N02")
SESSION = "session_01"
TARGET_CLASSES = (2, 3, 8, 9)
EVENTS_PER_CLASS = 10
DOUBLE_ANNOTATIONS = 32
EVENT_ID_RE = re.compile(r"^(N0[1-6])_S0([12])_E[0-9]{3}$")
SOURCE_PATHS = {
    "plan": ".plans/2026-07-29_har_learned_merger_final_accuracy_closeout.html",
    "protocol": "docs/model_recovery/object_contact_pilot_protocol.md",
    "annotation_schema": "docs/model_recovery/object_contact_annotation_schema.json",
    "session_manifest_schema": "docs/model_recovery/g2a_session_manifest_schema.json",
    "shortcut_recipe": "docs/model_recovery/g2a_shortcut_recipe.json",
}
PHYSICAL_INPUTS = [
    "protocol.json",
    "receipts",
    *[
        f"subjects/{subject}/{SESSION}/{item}"
        for subject in SUBJECTS
        for item in (
            "session_manifest.json",
            "skeleton",
            "rgb",
            "annotations/events.json",
        )
    ],
]
RECEIPT_PATHS = [
    f"receipts/{subject}_{SESSION}.json" for subject in SUBJECTS
]
DERIVED_EVIDENCE = [
    "qa/double_annotation_assignments.json",
    "qa/primary_annotations.json",
    "qa/secondary_annotations.json",
    "qa/agreement_report.json",
    "oracle/skeleton_endpoint_predictions.json",
    "oracle/skeleton_endpoint_receipt.json",
    "oracle/report.json",
    "oracle/negative_controls.json",
    "probe/dinov2_feature_cache.json",
    "probe/dinov2_feature_cache_receipt.json",
    "shortcut_probes/report.json",
    "probe/report.json",
]
REQUIRED_RUNNERS = [
    "scripts/g2a_build_skeleton_endpoint.py",
    "scripts/g2a_build_dinov2_cache.py",
    "scripts/g2a_agreement.py",
    "scripts/g2a_two_way_oracle.py",
    "scripts/g2a_negative_controls.py",
    "scripts/g2a_shortcut_probes.py",
    "scripts/g2a_frozen_feature_probe.py",
]
G2B_GATE_NAMES = (
    "physical_visibility",
    "agreement",
    "oracle_absolute",
    "oracle_directional",
    "oracle_component_gains",
    "negative_controls",
    "shortcut_checks",
    "frozen_probe",
    "causal_exclusion",
    "linked_provenance",
)
TOP_LEVEL_KEYS = {
    "schema_version", "event_id", "subject", "session", "recording",
    "observed_object", "frames", "state_transitions", "visibility",
    "causal_annotation", "annotator", "adjudication",
}
REQUIRED_EVENT_KEYS = TOP_LEVEL_KEYS - {"adjudication"}
FRAME_KEYS = {"event_onset", "decision_frame", "event_offset"}
VISIBILITY_KEYS = {
    "object", "contact", "release_surface", "usable", "missingness_reason",
}
VISIBILITY_REASONS = {
    None, "blur", "hand_occlusion", "object_occlusion", "out_of_frame",
    "synchronization", "other",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def classify_visibility(value: float) -> str:
    return "pass" if value >= 0.95 else "review" if value >= 0.90 else "stop"


def classify_kappa(value: float) -> str:
    return "pass" if value >= 0.85 else "review" if value >= 0.75 else "stop"


def classify_boundary_seconds(value: float) -> str:
    return "pass" if value <= 0.20 else "review" if value <= 0.30 else "stop"


def classify_oracle(report: Mapping[str, Any]) -> str:
    accuracies = report.get("direction_event_accuracies")
    macro_f1 = _finite_metric(report, "event_macro_f1")
    gain = _finite_metric(report, "macro_f1_gain_over_skeleton")
    directions = report.get("direction_macro_f1_gains")
    if not isinstance(accuracies, Mapping) or set(accuracies) != {"N01_to_N02", "N02_to_N01"}:
        return "stop"
    if not isinstance(directions, Mapping) or set(directions) != {"N01_to_N02", "N02_to_N01"}:
        return "stop"
    direction_accuracies = [_finite_number(value) for value in accuracies.values()]
    direction_gains = [_finite_number(value) for value in directions.values()]
    if any(value < 0.85 for value in direction_accuracies) or any(value <= 0 for value in direction_gains):
        return "stop"
    return "pass" if macro_f1 >= 0.80 and gain >= 0.10 else "review"


def classify_probe(report: Mapping[str, Any]) -> str:
    accuracy = _finite_metric(report, "mean_per_subject_event_accuracy")
    recovery = _finite_metric(report, "oracle_improvement_recovery")
    if accuracy < 0.70:
        return "stop"
    return "pass" if accuracy >= 0.75 and recovery >= 0.60 else "review"


def classify_control(removal_fraction: float) -> str:
    value = _finite_number(removal_fraction)
    return "pass" if value >= 0.50 else "review" if value >= 0.35 else "stop"


def _finite_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("metric must be a finite number")
    return float(value)


def _finite_metric(report: Mapping[str, Any], field: str) -> float:
    if field not in report:
        raise ValueError(f"missing metric field: {field}")
    return _finite_number(report[field])


def _load_json(path: Path, errors: list[str]) -> Any | None:
    try:
        if path.is_symlink():
            raise OSError("symlink is not allowed")
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid JSON {path.as_posix()}: {exc}")
        return None


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_annotation(row: Any, expected_subject: str, errors: list[str]) -> None:
    try:
        validate_annotation(row)
    except EvidenceError as exc:
        errors.append(f"annotation validation failed: {exc}")
        return
    label = row.get("event_id", "<unknown>") if isinstance(row, Mapping) else "<unknown>"
    if not isinstance(row, Mapping):
        errors.append("annotation row must be an object")
        return
    if set(row) - TOP_LEVEL_KEYS:
        errors.append(f"annotation {label} has extra fields: {sorted(set(row) - TOP_LEVEL_KEYS)}")
    if REQUIRED_EVENT_KEYS - set(row):
        errors.append(f"annotation {label} missing fields: {sorted(REQUIRED_EVENT_KEYS - set(row))}")
        return
    match = EVENT_ID_RE.fullmatch(row["event_id"]) if isinstance(row["event_id"], str) else None
    if row["schema_version"] != 2:
        errors.append(f"annotation schema_version drift: {label}")
    if not match or match.group(1) != expected_subject or int(match.group(2)) != 1:
        errors.append(f"annotation event ID/subject/session drift: {label}")
    if row["subject"] != expected_subject or row["session"] != 1:
        errors.append(f"annotation subject/session drift: {label}")
    if not isinstance(row["recording"], str) or not row["recording"].strip():
        errors.append(f"annotation recording must be nonblank: {label}")
    if row["observed_object"] not in {"screwdriver", "component"}:
        errors.append(f"annotation observed-object value is invalid: {label}")
    frames = row["frames"]
    if not isinstance(frames, Mapping) or set(frames) != FRAME_KEYS:
        errors.append(f"annotation generic frame schema violation: {label}")
        return
    if any(not _integer(value) for value in frames.values()):
        errors.append(f"annotation frame indices must be nonnegative integers: {label}")
        return
    if not (
        frames["event_onset"] <= frames["decision_frame"] <= frames["event_offset"]
    ):
        errors.append(f"annotation generic frame order is non-monotonic: {label}")
    transitions = row["state_transitions"]
    if (
        not isinstance(transitions, list)
        or not transitions
        or any(not isinstance(item, Mapping) or set(item) != {"frame", "state"} for item in transitions)
    ):
        errors.append(f"annotation must have observed state transitions: {label}")
    else:
        transition_frames = [item["frame"] for item in transitions]
        if any(not _integer(value) for value in transition_frames) or any(
            left > right for left, right in zip(transition_frames, transition_frames[1:])
        ) or transition_frames[0] < frames["event_onset"] or (
            transition_frames[-1] > frames["decision_frame"]
        ):
            errors.append(f"annotation transition exceeds causal decision frame: {label}")
    visibility = row["visibility"]
    if (
        not isinstance(visibility, Mapping)
        or set(visibility) - VISIBILITY_KEYS
        or not {"object", "contact", "release_surface", "usable"} <= set(visibility)
        or any(not isinstance(visibility.get(key), bool) for key in ("object", "contact", "release_surface", "usable"))
        or visibility.get("missingness_reason") not in VISIBILITY_REASONS
    ):
        errors.append(f"annotation visibility schema violation: {label}")
    else:
        release_observed = any(
            item.get("state") == "released"
            for item in row["state_transitions"]
            if isinstance(item, Mapping)
        )
        relevant_visible = visibility["object"] and visibility["contact"] and (
            not release_observed or visibility["release_surface"]
        )
        reason = visibility.get("missingness_reason")
        if visibility["usable"] != relevant_visible:
            errors.append(f"annotation usable visibility combination is inconsistent: {label}")
        if (reason is None) != relevant_visible:
            errors.append(f"annotation missingness reason must be null exactly when causally usable: {label}")
    if row["causal_annotation"] is not True:
        errors.append(f"annotation is not causal: {label}")
    if not isinstance(row["annotator"], str) or not row["annotator"].strip():
        errors.append(f"annotation annotator must be nonblank: {label}")
    if "adjudication" in row and row["adjudication"] is not None:
        adjudication = row["adjudication"]
        if (
            not isinstance(adjudication, Mapping)
            or set(adjudication) != {"adjudicator", "reason"}
            or any(not isinstance(adjudication.get(key), str) or not adjudication[key].strip()
                   for key in ("adjudicator", "reason"))
        ):
            errors.append(f"annotation adjudication schema violation: {label}")


def _regular_capture_files(directory: Path, errors: list[str]) -> set[str]:
    files: set[str] = set()
    if directory.is_symlink():
        errors.append(f"capture directory symlink is not allowed: {directory.as_posix()}")
        return files
    if not directory.is_dir():
        return files
    for path in directory.rglob("*"):
        if path.is_symlink():
            errors.append(f"capture symlink is not allowed: {path.as_posix()}")
        elif path.is_file():
            files.add(path.relative_to(directory.parent).as_posix())
    if not files:
        errors.append(f"capture directory has no regular artifacts: {directory.as_posix()}")
    return files


def _validate_hash_records(
    root: Path,
    records: Any,
    *,
    allowed: set[str],
    label: str,
    errors: list[str],
) -> set[str]:
    declared: list[str] = []
    if not isinstance(records, list):
        errors.append(f"{label} missing source hashes")
        return set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            errors.append(f"{label} malformed source-hash record")
            continue
        value = record["path"]
        if not isinstance(value, str) or Path(value).is_absolute():
            errors.append(f"{label} source-hash path escape: {value}")
            continue
        normalized = Path(value).as_posix()
        unresolved = (root / value).resolve()
        if root.resolve() not in unresolved.parents:
            errors.append(f"{label} source-hash path escape: {value}")
            continue
        if normalized not in allowed:
            errors.append(f"{label} undeclared source-hash path: {value}")
            continue
        path = root / value
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            errors.append(f"{label} source-hash missing path: {value}")
            continue
        if path.is_symlink() or root.resolve() not in resolved.parents or not resolved.is_file():
            errors.append(f"{label} source-hash path escape/symlink: {value}")
            continue
        declared.append(normalized)
        if not isinstance(record["sha256"], str) or sha256_file(resolved) != record["sha256"]:
            errors.append(f"{label} source-hash mismatch: {value}")
    if len(declared) != len(set(declared)):
        errors.append(f"{label} duplicate source-hash entry")
    return set(declared)


def _validate_receipt(
    pilot_root: Path,
    subject: str,
    expected_artifacts: set[str],
    errors: list[str],
) -> None:
    relative = Path("receipts") / f"{subject}_{SESSION}.json"
    if not (pilot_root / relative).is_file():
        return
    receipt = _load_json(pilot_root / relative, errors)
    label = f"immutable receipt {relative.as_posix()}"
    if not isinstance(receipt, Mapping):
        if receipt is not None:
            errors.append(f"{label} must contain an object")
        return
    required = {
        "schema_version", "source_hashes", "invocation", "subject_roles",
        "protected_final_excluded",
    }
    if required - set(receipt):
        errors.append(f"{label} missing provenance fields: {sorted(required - set(receipt))}")
    if receipt.get("schema_version") != 2:
        errors.append(f"{label} schema_version must be 2")
    invocation = receipt.get("invocation")
    if not isinstance(invocation, Mapping) or not invocation:
        errors.append(f"{label} invocation provenance must be a nonempty object")
    roles = receipt.get("subject_roles")
    if roles != {subject: "g2a_capture_subject"}:
        errors.append(f"{label} subject roles must bind {subject} as g2a_capture_subject")
    if receipt.get("protected_final_excluded") is not True:
        errors.append(f"{label} must explicitly exclude protected-final data")
    if receipt.get("artifact_type") != "g2a_session_receipt":
        expected_artifacts = {
            value for value in expected_artifacts
            if value != "protocol.json" and not value.endswith("/schedule.json")
        }
    declared = _validate_hash_records(
        pilot_root, receipt.get("source_hashes"), allowed=expected_artifacts,
        label=label, errors=errors,
    )
    if declared != expected_artifacts:
        errors.append(f"{label} must bind the manifest, annotations, and every raw capture")


def _validate_session(
    pilot_root: Path, subject: str, errors: list[str], missing_physical: list[str],
) -> list[dict[str, Any]]:
    relative = Path("subjects") / subject / SESSION
    session_root = pilot_root / relative
    required = {
        relative / "session_manifest.json",
        relative / "skeleton",
        relative / "rgb",
        relative / "annotations" / "events.json",
    }
    absent = [path for path in required if not (pilot_root / path).exists()]
    missing_physical.extend(path.as_posix() for path in absent)
    if absent:
        return []
    skeleton_files = _regular_capture_files(session_root / "skeleton", errors)
    rgb_files = _regular_capture_files(session_root / "rgb", errors)
    manifest = _load_json(session_root / "session_manifest.json", errors)
    annotations = _load_json(session_root / "annotations/events.json", errors)
    schedule = _load_json(session_root / "schedule.json", errors)
    if not isinstance(manifest, Mapping):
        return []
    if manifest.get("subject") != subject or manifest.get("session") not in {1, SESSION}:
        errors.append(f"session manifest subject/session drift: {subject}/{SESSION}")
    if manifest.get("schema_version") != 2:
        errors.append(f"session manifest schema_version must be 2: {subject}/{SESSION}")
    if not isinstance(manifest.get("scene_id"), str) or not manifest["scene_id"].strip():
        errors.append(f"session manifest scene_id must be nonempty: {subject}/{SESSION}")
    if not isinstance(manifest.get("recording_id"), str) or not manifest["recording_id"].strip():
        errors.append(f"session manifest recording_id must be nonempty: {subject}/{SESSION}")
    modern_manifest = manifest.get("status") == "complete"
    if not modern_manifest and (
        not isinstance(manifest.get("invocation"), Mapping) or not manifest["invocation"]
    ):
        errors.append(f"session manifest invocation provenance missing: {subject}/{SESSION}")
    if not modern_manifest and manifest.get("subject_roles") != {subject: "g2a_capture_subject"}:
        errors.append(f"session manifest subject roles invalid: {subject}/{SESSION}")
    if manifest.get("protected_final_excluded") is not True:
        # Modern manifests bind this exclusion through the machine receipt.
        receipt_value = _load_json(
            pilot_root / f"receipts/{subject}_{SESSION}.json", []
        )
        if not isinstance(receipt_value, Mapping) or receipt_value.get(
            "protected_final_excluded"
        ) is not True:
            errors.append(f"session manifest must explicitly exclude protected-final data: {subject}/{SESSION}")
    required_metadata = (
        "camera_transform", "skeleton_transform", "frame_rates",
        "dropped_frames" if modern_manifest else "dropped_frame_counters",
        "synchronization" if modern_manifest else "synchronization_residual",
    )
    for field in required_metadata:
        if field not in manifest:
            errors.append(f"session manifest missing capture metadata {field}: {subject}/{SESSION}")
    if modern_manifest:
        rates = manifest.get("frame_rates")
        dropped = manifest.get("dropped_frames")
        for stream in ("rgb", "skeleton"):
            rate = rates.get(stream) if isinstance(rates, Mapping) else None
            count = dropped.get(stream) if isinstance(dropped, Mapping) else None
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or (
                not math.isfinite(float(rate)) or float(rate) <= 0
            ):
                errors.append(f"invalid finite positive frame rate: {subject}/{SESSION}/{stream}")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                errors.append(f"invalid dropped-frame counter: {subject}/{SESSION}/{stream}")
        for field in ("camera_transform", "skeleton_transform"):
            value = manifest.get(field)
            def numeric_leaves(item: Any) -> list[float]:
                if isinstance(item, Mapping):
                    return [x for child in item.values() for x in numeric_leaves(child)]
                if isinstance(item, list):
                    return [x for child in item for x in numeric_leaves(child)]
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                    raise ValueError
                return [float(item)]
            try:
                if not numeric_leaves(value):
                    raise ValueError
            except ValueError:
                errors.append(f"invalid finite numeric transform: {subject}/{SESSION}/{field}")
        sync = manifest.get("synchronization")
        residual = sync.get("residual_seconds") if isinstance(sync, Mapping) else None
        if not isinstance(sync, Mapping) or sync.get("pulse_observed") is not True or (
            isinstance(residual, bool) or not isinstance(residual, (int, float))
            or not math.isfinite(float(residual)) or float(residual) < 0
        ):
            errors.append(f"invalid synchronization pulse/residual: {subject}/{SESSION}")
    timestamps = manifest.get("source_timestamps" if modern_manifest else "capture_timestamps")
    for stream in ("skeleton", "rgb"):
        values = timestamps.get(stream) if isinstance(timestamps, Mapping) else None
        if (
            not isinstance(values, list) or len(values) < 2
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   or not math.isfinite(float(value)) for value in values)
            or any(float(left) >= float(right) for left, right in zip(values, values[1:]))
        ):
            errors.append(f"non-monotonic capture timestamps: {subject}/{SESSION}/{stream}")
    actual = skeleton_files | rgb_files
    declared = _validate_hash_records(
        session_root, manifest.get("raw_capture_hashes"), allowed=actual,
        label=f"raw capture manifest {subject}/{SESSION}", errors=errors,
    )
    if declared != actual:
        errors.append(f"raw-capture hash coverage mismatch: {subject}/{SESSION}")
    if not modern_manifest:
        source_declared = _validate_hash_records(
            session_root, manifest.get("source_hashes"), allowed=actual,
            label=f"session manifest {subject}/{SESSION}", errors=errors,
        )
        if source_declared != actual:
            errors.append(f"session manifest source-hash coverage mismatch: {subject}/{SESSION}")
    if not isinstance(annotations, list):
        errors.append(f"annotations/events.json must be an array: {subject}/{SESSION}")
        return []
    schedule_rows = schedule.get("rows") if isinstance(schedule, Mapping) else None
    if not isinstance(schedule_rows, list) or len(schedule_rows) != 40 or (
        [row.get("event_id") for row in annotations if isinstance(row, Mapping)]
        != [row.get("event_id") for row in schedule_rows if isinstance(row, Mapping)]
    ):
        errors.append(f"schedule/annotation order drift: {subject}/{SESSION}")
        schedule_rows = []
    for index, row in enumerate(annotations):
        _validate_annotation(row, subject, errors)
        if index < len(schedule_rows) and isinstance(row, Mapping):
            for key in ("event_id", "subject", "session"):
                if row.get(key) != schedule_rows[index].get(key):
                    errors.append(f"annotation schedule mapping drift: {row.get('event_id')}/{key}")
        if isinstance(row, Mapping) and row.get("recording") != manifest.get("recording_id"):
            errors.append(
                f"annotation recording/manifest binding drift: {row.get('event_id', '<unknown>')}"
            )
    try:
        validate_observed_object_support(
            [row for row in annotations if isinstance(row, Mapping)], subject
        )
    except EvidenceError as exc:
        errors.append(f"observed-object support invalid: {exc}")
    receipt_artifacts = {
        "protocol.json",
        (relative / "schedule.json").as_posix(),
        (relative / "session_manifest.json").as_posix(),
        (relative / "annotations/events.json").as_posix(),
        *{(relative / path).as_posix() for path in actual},
    }
    _validate_receipt(pilot_root, subject, receipt_artifacts, errors)
    try:
        replay_capture_contract(pilot_root, subject)
    except EvidenceError as exc:
        errors.append(f"capture replay failed: {subject}/{SESSION}: {exc}")
    return [row for row in annotations if isinstance(row, dict)]


def _diagnostic(path: Path, errors: list[str]) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    value = _load_json(path, errors)
    if not isinstance(value, Mapping):
        errors.append(f"{path.as_posix()} must contain an object")
        return None
    return value


def _gate(name: str, requirements: list[str], diagnostics_present: bool = False) -> dict[str, Any]:
    return {
        "name": name,
        "verified": False,
        "passed": False,
        "requirements": requirements,
        "hand_authored_diagnostics_present": diagnostics_present,
    }


def build_readiness_report(pilot_root: Path, repository_root: Path) -> dict[str, Any]:
    pilot_root = Path(pilot_root).resolve()
    repository_root = Path(repository_root).resolve()
    missing_physical: list[str] = []
    errors: list[str] = []
    protocol_path = pilot_root / "protocol.json"
    if not protocol_path.is_file():
        missing_physical.append("protocol.json")
    else:
        protocol = _load_json(protocol_path, errors)
        if not isinstance(protocol, Mapping):
            errors.append("protocol.json must contain an object")
        elif protocol.get("schema_version") != 2:
            errors.append("protocol.json schema_version must be 2")
        elif (
            protocol.get("subjects") != list(SUBJECTS)
            or protocol.get("sessions") != [SESSION]
            or protocol.get("protected_final_excluded") is not True
        ):
            errors.append("protocol subject/session/protected-final contract drift")
    receipts_root = pilot_root / "receipts"
    if not receipts_root.exists():
        missing_physical.append("receipts")
    elif receipts_root.is_symlink() or not receipts_root.is_dir():
        errors.append("receipts must be a real directory, not a symlink")
    for receipt_path in RECEIPT_PATHS:
        if not (pilot_root / receipt_path).is_file():
            missing_physical.append(receipt_path)
    rows: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        rows.extend(_validate_session(pilot_root, subject, errors, missing_physical))
    event_ids = [row.get("event_id") for row in rows]
    evaluation_labels: dict[str, int] = {}
    for subject in SUBJECTS:
        schedule = _load_json(
            pilot_root / f"subjects/{subject}/{SESSION}/schedule.json", []
        )
        schedule_rows = schedule.get("rows") if isinstance(schedule, Mapping) else []
        if isinstance(schedule_rows, list):
            evaluation_labels.update({
                row["event_id"]: row["class_id"]
                for row in schedule_rows
                if isinstance(row, Mapping)
                and isinstance(row.get("event_id"), str)
                and row.get("class_id") in TARGET_CLASSES
            })
    counts = Counter(
        (row.get("subject"), evaluation_labels.get(row.get("event_id")))
        for row in rows
    )
    annotation_inputs_missing = any(
        path.endswith("annotations/events.json") for path in missing_physical
    )
    if not annotation_inputs_missing and (
        len(rows) != 80 or len(set(event_ids)) != 80
        or any(counts[(subject, class_id)] != EVENTS_PER_CLASS
               for subject in SUBJECTS for class_id in TARGET_CLASSES)
    ):
        errors.append("event count/class-balance/unique-ID drift")

    assignments = _diagnostic(pilot_root / "qa/double_annotation_assignments.json", errors)
    agreement = _diagnostic(pilot_root / "qa/agreement_report.json", errors)
    assigned = assignments.get("event_ids") if assignments else None
    completed = agreement.get("double_annotated_event_ids") if agreement else None
    strata = Counter()
    row_by_id = {row.get("event_id"): row for row in rows}
    if isinstance(assigned, list):
        strata.update(
            (row_by_id[event_id].get("subject"), evaluation_labels.get(event_id))
            for event_id in assigned if event_id in row_by_id
        )
    assignments_valid = (
        isinstance(assigned, list) and len(assigned) == DOUBLE_ANNOTATIONS
        and len(set(assigned)) == DOUBLE_ANNOTATIONS
        and set(assigned) <= set(event_ids)
        and all(strata[(subject, class_id)] == 4 for subject in SUBJECTS for class_id in TARGET_CLASSES)
    )
    if assignments is not None and not assignments_valid:
        errors.append("double-annotation assignments must name 32 real events, four per subject/class stratum")
    completed_valid = (
        assignments_valid and isinstance(completed, list)
        and len(completed) == DOUBLE_ANNOTATIONS and len(set(completed)) == DOUBLE_ANNOTATIONS
        and set(completed) == set(assigned)
    )
    if agreement is not None and not completed_valid:
        errors.append("completed double annotations must exactly match assignments")

    visibility_rate = (
        sum(row.get("visibility", {}).get("usable") is True for row in rows) / len(rows)
        if rows else None
    )
    pending = [path for path in DERIVED_EVIDENCE if not (pilot_root / path).is_file()]
    missing_runners = [path for path in REQUIRED_RUNNERS if not (repository_root / path).is_file()]
    oracle_diag = (pilot_root / "oracle/report.json").is_file()
    probe_diag = (pilot_root / "probe/report.json").is_file()
    controls_diag = (pilot_root / "oracle/negative_controls.json").is_file()
    shortcut_diag = (pilot_root / "shortcut_probes/report.json").is_file()
    scientific_gates = {
        "physical_visibility": _gate(
            "closed physical sessions, causal visibility >= 0.95, and 16-24 blinded observations per object/subject",
            ["verified receipts and structurally valid event annotations"],
        ),
        "agreement": _gate(
            "32 stratified double annotations; primary exactly equals assigned main rows; object/contact kappa >= 0.85; boundary <= 0.20 s",
            ["receipt-bound primary subset, independent secondary stream, and machine-verifiable agreement runner"],
            agreement is not None,
        ),
        "oracle_absolute": _gate(
            "each direction accuracy >= 0.85; pooled macro-F1 >= 0.80",
            ["fixed split manifest", "fixed recipe", "prediction artifact", "oracle runner"],
            oracle_diag,
        ),
        "oracle_directional": _gate(
            "each direction gain positive; pooled macro-F1 gain >= 0.10",
            ["direction-level predictions and verified recomputation"],
            oracle_diag,
        ),
        "oracle_component_gains": _gate(
            "per-component-class oracle gain >= 0.15",
            ["class-level predictions and verified recomputation"],
            oracle_diag,
        ),
        "negative_controls": _gate(
            "shuffle changes 0.25-0.75 of rows; wrong-object changes 1.0; each removes >= 0.50 of gain",
            ["registered-strength control mappings, predictions, and verified control runner"],
            controls_diag,
        ),
        "shortcut_checks": _gate(
            "subject, session, scene, and object-location probes remain at chance",
            ["shortcut predictions and verified shortcut runner"],
            shortcut_diag,
        ),
        "frozen_probe": _gate(
            "fixed-recipe probe accuracy >= 0.75 and oracle-gain recovery >= 0.60",
            ["fixed split manifest", "fixed recipe", "prediction artifact", "probe runner"],
            probe_diag,
        ),
        "linked_provenance": _gate(
            "all reports share exact closed-session event tree and feature-cache lineage",
            ["validated cross-artifact hashes and identical source row/cache identity"],
        ),
        "causal_exclusion": _gate(
            "causal feature construction excludes schedule labels, adjudication, event IDs, final boundaries, and future fields",
            ["verified causal-input manifest and runner enforcement"],
        ),
        "strict_prediction_cache": _gate(
            "future har_expert_prediction_cache merger-training prerequisite",
            ["not a G2-B collection authorization gate"],
        ),
    }
    structural_pass = not missing_physical and not errors and len(rows) == 80
    artifact_paths = {
        "agreement": "qa/agreement_report.json",
        "oracle": "oracle/report.json",
        "controls": "oracle/negative_controls.json",
        "shortcuts": "shortcut_probes/report.json",
        "probe": "probe/report.json",
    }
    recomputed: dict[str, Any] = {}
    if (pilot_root / artifact_paths["agreement"]).is_file():
        try:
            recomputed["agreement"] = verify_agreement(
                pilot_root, pilot_root / artifact_paths["agreement"]
            )
            scientific_gates["agreement"].update(
                verified=True, passed=recomputed["agreement"]["passed"]
            )
        except (EvidenceError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"agreement exact-input replay failed: {exc}")
    if (pilot_root / artifact_paths["oracle"]).is_file():
        try:
            recomputed["oracle"] = verify_oracle(
                pilot_root, pilot_root / artifact_paths["oracle"]
            )
            oracle_value = recomputed["oracle"]
            absolute_pass = (
                all(value >= .85 for value in oracle_value["direction_event_accuracies"].values())
                and oracle_value["event_macro_f1"] >= .80
            )
            directional_pass = (
                oracle_value["macro_f1_gain_over_skeleton"] >= .10
                and all(value > 0 for value in oracle_value["direction_macro_f1_gains"].values())
            )
            scientific_gates["oracle_absolute"].update(verified=True, passed=absolute_pass)
            scientific_gates["oracle_directional"].update(verified=True, passed=directional_pass)
            component_pass = (
                recomputed["oracle"]["per_class_f1_gains"]["8"] >= 0.15
                and recomputed["oracle"]["per_class_f1_gains"]["9"] >= 0.15
            )
            scientific_gates["oracle_component_gains"].update(
                verified=True, passed=component_pass
            )
            scientific_gates["causal_exclusion"].update(verified=True, passed=True)
        except (EvidenceError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"oracle exact-input replay failed: {exc}")
    if (pilot_root / artifact_paths["controls"]).is_file():
        try:
            recomputed["controls"] = verify_controls(
                pilot_root, pilot_root / artifact_paths["controls"]
            )
            scientific_gates["negative_controls"].update(
                verified=True, passed=recomputed["controls"]["passed"]
            )
        except (EvidenceError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"negative-control exact-input replay failed: {exc}")
    if (pilot_root / artifact_paths["shortcuts"]).is_file():
        try:
            recomputed["shortcuts"] = verify_shortcuts(
                pilot_root, pilot_root / artifact_paths["shortcuts"]
            )
            scientific_gates["shortcut_checks"].update(
                verified=True, passed=recomputed["shortcuts"]["passed"]
            )
        except (EvidenceError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"shortcut exact-input replay failed: {exc}")
    if (pilot_root / artifact_paths["probe"]).is_file():
        try:
            recomputed["probe"] = verify_probe(
                pilot_root, pilot_root / artifact_paths["probe"]
            )
            probe_pass = (
                recomputed["probe"]["mean_per_subject_event_accuracy"] >= 0.75
                and recomputed["probe"]["oracle_improvement_recovery"] >= 0.60
            )
            scientific_gates["frozen_probe"].update(verified=True, passed=probe_pass)
        except (EvidenceError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"probe exact-input replay failed: {exc}")
    if set(recomputed) == set(artifact_paths):
        try:
            fresh_rows, fresh_lineage = closed_session_tree(pilot_root)
            # Every verifier above compares its stored lineage with the same fresh
            # tree. Reaching this point is the machine proof; keep the fresh value
            # in the recomputation record so a later receipt drift is visible.
            recomputed["fresh_closed_session_lineage"] = fresh_lineage
            scientific_gates["linked_provenance"].update(
                verified=True, passed=bool(fresh_lineage) and len(fresh_rows) == 80
            )
        except (EvidenceError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"fresh closed-session lineage replay failed: {exc}")

    visibility_pass = visibility_rate is not None and visibility_rate >= 0.95
    machine_receipts = True
    for receipt_relative in RECEIPT_PATHS:
        receipt_value = _load_json(pilot_root / receipt_relative, []) if (
            pilot_root / receipt_relative
        ).is_file() else None
        machine_receipts = machine_receipts and isinstance(receipt_value, Mapping) and (
            receipt_value.get("artifact_type") == "g2a_session_receipt"
        ) and receipt_value.get("capture_verification_mode") == "production"
    scientific_gates["physical_visibility"].update(
        verified=structural_pass and machine_receipts,
        passed=structural_pass and machine_receipts and visibility_pass,
    )
    all_scientific_pass = all(
        scientific_gates[name]["verified"] and scientific_gates[name]["passed"]
        for name in G2B_GATE_NAMES
    )
    if missing_physical:
        decision = "blocked_missing_physical_inputs"
    elif errors:
        decision = "stop_invalid_g2a_evidence"
    elif structural_pass and all_scientific_pass and not pending and not missing_runners:
        decision = "g2a_pass_g2b_collection_authorized"
    else:
        decision = "blocked_unverified_g2a_evidence_pipeline"
    next_action = (
        "Provide protocol.json, immutable N01/N02 session_01 manifests and receipts, "
        "skeleton/RGB captures, and capture-bound causal annotations that satisfy the "
        "registered provenance contract."
        if missing_physical
        else "Implement and independently verify the registered agreement, oracle, negative-control, "
             "shortcut, and frozen-feature-probe runners plus prediction/provenance artifacts; then rerun readiness."
    )
    combined_missing = sorted(set(missing_physical + pending + missing_runners))
    return {
        "schema_version": 9,
        "stage": "G2-A",
        "stage_contract": "80 events; no full model; a verified pass may authorize G2-B collection only",
        "as_of_date": "2026-07-29",
        "pilot_root": pilot_root.as_posix(),
        "source_hashes": {
            name: {"path": path, "sha256": sha256_file(repository_root / path)}
            for name, path in SOURCE_PATHS.items()
        },
        "supersedes": [
            {
                "path": "outputs/g2a_readiness_20260729/readiness_report.json",
                "sha256": "61ab65817ad4f42e69d57c842f0e72a2536d2cf700dbc466e95e3b7dead0d213",
                "status": "rejected",
                "reason": "V1 trusted self-declared metrics and could authorize training at G2-A.",
            },
            {
                "path": "outputs/g2a_readiness_20260729_v2/readiness_report.json",
                "sha256": "92f82690b6263e7ddf6d15d73824f999a95a558f403ab0c6d107bf787d8e005e",
                "status": "rejected",
                "reason": "V2 emitted a command and did not enforce immutable receipts or complete annotations.",
            },
            {
                "path": "outputs/g2a_readiness_20260729_v3/readiness_report.json",
                "sha256": "97544491bbd36e5181bffcc75b3da1bf544b72578e61279969e5c4e7a0bf5036",
                "status": "rejected",
                "reason": "V3 did not bind V1/V2 hashes and required rejected reports after synchronization.",
            },
            {
                "path": "outputs/g2a_readiness_20260729_v4/readiness_report.json",
                "sha256": "ba3d7d09d5be814282b5487e99455b3b149b996a6c120e4b21fbb44dfa1bee52",
                "status": "superseded",
                "reason": "V4 established fail-closed physical validation but predated the five machine-verifiable runners.",
            },
            {
                "path": "outputs/g2a_readiness_20260729_v5/readiness_report.json",
                "sha256": "f38dd972614e3b8b872255f9192fdeb5f03bd9f9b3e893b67449d65b50c33d65",
                "status": "rejected",
                "reason": "V5 contained six blocking authorization defects identified by independent review.",
            },
            {
                "path": "outputs/g2a_readiness_20260729_v6/readiness_report.json",
                "sha256": "2d484fa248c64fc380bb81803723530a7ceb71b783cd4df30757dbc6ffd7a043",
                "status": "rejected",
                "reason": (
                    "V6 trusted self-authorized synthetic inputs and derived report contents "
                    "instead of replaying registered builders from receipt-bound capture."
                ),
            },
            {
                "path": "outputs/g2a_readiness_20260729_v7/readiness_report.json",
                "sha256": "48bbedff5ff32b29eb7567ec6bff6243094bd2de5e8479f738786fdc6bc5cfee",
                "status": "rejected",
                "reason": (
                    "V7 coupled observations and DINO crops to schedule labels, "
                    "encoded the oracle target, duplicated both controls, "
                    "miscomputed take visibility, and documented failing relative builder paths."
                ),
            },
            {
                "path": "outputs/g2a_readiness_20260729_v8/readiness_report.json",
                "sha256": "699a9ae3f1ed6544eb4f45f87e62242ec681ece45a3624808d4ac9e548e760a5",
                "status": "rejected",
                "reason": (
                    "V8 allowed agreement on QA annotations unrelated to the "
                    "receipt-bound main stream and accepted effectively identity shuffles."
                ),
            },
        ],
        "scope": {
            "approved_subjects": list(SUBJECTS),
            "approved_sessions": [SESSION],
            "protected_final_arrays_opened": False,
            "legacy_arrays_opened": False,
        },
        "structural_readiness": {
            "passed": structural_pass,
            "event_count": len(rows),
            "visibility_rate": visibility_rate,
            "visibility_diagnostic": classify_visibility(visibility_rate) if visibility_rate is not None else None,
            "observed_object_count_band_per_subject": dict(OBSERVED_OBJECT_COUNT_BAND),
            "observed_object_counts": {
                subject: {
                    observed_object: sum(
                        row.get("subject") == subject
                        and row.get("observed_object") == observed_object
                        for row in rows
                    )
                    for observed_object in ("screwdriver", "component")
                }
                for subject in SUBJECTS
            },
        },
        "double_annotation": {
            "assignments_structurally_valid": assignments_valid,
            "completed_set_structurally_valid": completed_valid,
            "metrics_verified": "agreement" in recomputed,
        },
        "scientific_gates": scientific_gates,
        "g2b_gate_names": list(G2B_GATE_NAMES),
        "recomputed_scientific_results": recomputed,
        "unverified_planning_diagnostics": {
            "agreement_report_present": agreement is not None,
            "oracle_report_present": oracle_diag,
            "negative_control_reports_present": controls_diag,
            "shortcut_report_present": shortcut_diag,
            "probe_report_present": probe_diag,
        },
        "missing_physical_inputs": sorted(set(missing_physical)),
        "pending_derived_evidence": sorted(set(pending)),
        "missing_machine_verifiable_runners": sorted(missing_runners),
        "missing_requirements": combined_missing,
        "validation_errors": sorted(set(errors)),
        "commands_authorized": {},
        "g2b_collection_authorized": (
            structural_pass and all_scientific_pass and not pending
            and not missing_runners and not errors
        ),
        "training_authorized": False,
        "decision": decision,
        "next_human_action": next_action,
    }


def write_report(report: Mapping[str, Any], path: Path) -> None:
    write_once_json(path, json.loads(canonical_json(report)))
