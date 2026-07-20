"""Registered Phase 36 data-scale decision and capture contracts."""

from __future__ import annotations

from collections import Counter


MIN_NEW_SUBJECTS = 30
MAX_NEW_SUBJECTS = 50
MIN_RECORDINGS_PER_SUBJECT = 2


def data_scale_decision(phase32, phase33, phase34, phase35):
    """Choose the next resource only after every prerequisite is explicit."""

    if not phase32.get("passed"):
        return {
            "decision": "finish_clean_baseline",
            "capture_authorized": False,
            "protected_final_authorized": False,
        }
    if not phase33.get("passed"):
        return {
            "decision": "stop_dense_skeleton",
            "capture_authorized": False,
            "protected_final_authorized": False,
        }
    if not phase34.get("passed"):
        return {
            "decision": "improve_video_pretraining_before_capture",
            "capture_authorized": False,
            "protected_final_authorized": False,
        }
    if phase35.get("passed"):
        return {
            "decision": "freeze_for_protected_final",
            "capture_authorized": False,
            "protected_final_authorized": True,
        }
    return {
        "decision": "collect_30_to_50_new_subjects",
        "capture_authorized": True,
        "protected_final_authorized": False,
        "minimum_new_subjects": MIN_NEW_SUBJECTS,
        "maximum_new_subjects": MAX_NEW_SUBJECTS,
        "minimum_recordings_per_subject": MIN_RECORDINGS_PER_SUBJECT,
    }


def validate_capture_manifest(manifest):
    """Validate synchronized subject coverage before new data enters training."""

    subjects = manifest.get("subjects", [])
    identifiers = [row.get("subject_id") for row in subjects]
    if not MIN_NEW_SUBJECTS <= len(subjects) <= MAX_NEW_SUBJECTS:
        raise ValueError("capture requires 30 to 50 new subjects")
    if None in identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("capture subject ids must be present and unique")
    for subject in subjects:
        recordings = subject.get("recordings", [])
        if len(recordings) < MIN_RECORDINGS_PER_SUBJECT:
            raise ValueError("every subject needs at least two recordings")
        for recording in recordings:
            if not recording.get("skeleton_path") or not recording.get("rgb_path"):
                raise ValueError("every recording needs synchronized skeleton and RGB")
            if recording.get("annotation_status") != "frame_accurate_complete":
                raise ValueError("every recording needs frame-accurate annotations")
            if recording.get("consent_status") != "approved":
                raise ValueError("every recording needs approved consent")
    return {
        "subjects": len(subjects),
        "recordings": sum(len(row["recordings"]) for row in subjects),
    }


def prioritize_capture_classes(error_rows, limit=10):
    """Rank classes by mixed-window and object-confusion error counts."""

    counts = Counter()
    for row in error_rows:
        class_id = int(row["class_id"])
        counts[class_id] += int(row.get("mixed_window_errors", 0))
        counts[class_id] += int(row.get("object_confusion_errors", 0))
    return [class_id for class_id, _ in counts.most_common(limit)]
