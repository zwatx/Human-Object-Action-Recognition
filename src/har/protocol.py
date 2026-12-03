"""Frozen subject-disjoint development protocol for continuous InHARD."""

from __future__ import annotations

import numpy as np


PROTOCOL_ID = "inhard_subject_dev_v1"
CLEAN_PROTOCOL_ID = "inhard_subject_dev_v2"

FIT_SUBJECTS = frozenset(
    {"P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12"}
)
# Historical name retained for Phase 16 fusion callers.
FUSION_FIT_SUBJECTS = FIT_SUBJECTS
CALIBRATION_SUBJECTS = frozenset({"P13", "P14"})
SELECTION_SUBJECTS = frozenset({"P15", "P16"})
FINAL_SUBJECTS = frozenset({"P02", "P05", "P06", "P07"})

_TRAIN_ROLES = {
    "fit": FIT_SUBJECTS,
    "calibration": CALIBRATION_SUBJECTS,
    "selection": SELECTION_SUBJECTS,
}


def _validate_sequence_slices(sequences, split):
    """Require one contiguous, non-overlapping slice per complete recording."""

    cursor = 0
    recordings = set()
    for sequence in sequences:
        recording = sequence["recording"]
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if recording in recordings:
            raise ValueError(f"{split} contains duplicate recording {recording}")
        if start != cursor or stop <= start:
            raise ValueError(
                f"{split} recording slices are not contiguous at {recording}"
            )
        recordings.add(recording)
        cursor = stop


def validate_split_array_lengths(sequences, arrays, split):
    """Require every loaded array row to be covered by the indexed recordings."""

    _validate_sequence_slices(sequences, split)
    expected = int(sequences[-1]["stop"]) if sequences else 0
    lengths = [len(array) for array in arrays]
    if any(length != expected for length in lengths):
        raise ValueError(
            f"{split} indexed rows ({expected}) do not match array lengths {lengths}"
        )


def _partition_split(sequences, expected_subjects, split):
    _validate_sequence_slices(sequences, split)
    actual_subjects = {row["recording"][:3] for row in sequences}
    if actual_subjects != expected_subjects:
        missing = sorted(expected_subjects - actual_subjects)
        unexpected = sorted(actual_subjects - expected_subjects)
        raise ValueError(
            f"{split} subject contract drifted: missing={missing}, "
            f"unexpected={unexpected}"
        )
    return {
        role: {
            "subjects": subjects,
            "sequences": [
                row for row in sequences if row["recording"][:3] in subjects
            ],
            "indices": sequence_indices(sequences, subjects),
            "source_split": split,
        }
        for role, subjects in (
            _TRAIN_ROLES.items()
            if split == "train"
            else (("final", FINAL_SUBJECTS),)
        )
    }


def protocol_partitions(sequence_index):
    """Validate and partition the exact 8/2/2/4 subject protocol."""

    role_sets = [*_TRAIN_ROLES.values(), FINAL_SUBJECTS]
    if any(
        left & right
        for index, left in enumerate(role_sets)
        for right in role_sets[index + 1 :]
    ):
        raise ValueError("protocol subject roles overlap")
    splits = sequence_index.get("splits", {})
    if set(splits) != {"train", "val"}:
        raise ValueError("protocol requires exactly train and val sequence splits")
    partitions = _partition_split(
        splits["train"], set().union(*_TRAIN_ROLES.values()), "train"
    )
    if sequence_index.get("protected_final_redacted") is True:
        if splits["val"]:
            raise ValueError("redacted protocol must not list protected-final recordings")
        partitions["final"] = {
            "subjects": FINAL_SUBJECTS,
            "sequences": [],
            "indices": np.asarray([], dtype=np.int64),
            "source_split": "val",
        }
    else:
        partitions.update(_partition_split(splits["val"], FINAL_SUBJECTS, "val"))
    return partitions


def protocol_contract(sequence_index):
    """Return the serializable provenance contract stored with development runs."""

    partitions = protocol_partitions(sequence_index)
    return {
        "protocol_id": PROTOCOL_ID,
        "fit_subjects": sorted(FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "final_subjects": sorted(FINAL_SUBJECTS),
        "fit_recordings": [
            row["recording"] for row in partitions["fit"]["sequences"]
        ],
        "calibration_recordings": [
            row["recording"] for row in partitions["calibration"]["sequences"]
        ],
        "selection_recordings": [
            row["recording"] for row in partitions["selection"]["sequences"]
        ],
        "final_recordings": [
            row["recording"] for row in partitions["final"]["sequences"]
        ],
        "checkpoint_role": "selection",
        "final_used_for_training_or_checkpointing": False,
    }


def clean_protocol_contract(sequence_index):
    """Return the Phase 32 contract with calibration-only checkpointing."""

    contract = protocol_contract(sequence_index)
    contract.update(
        {
            "protocol_id": CLEAN_PROTOCOL_ID,
            "checkpoint_role": "calibration",
            "selection_used_for_training_or_checkpointing": False,
        }
    )
    return contract


def sequence_indices(sequences, subjects):
    """Return flattened row indices for complete recordings in ``subjects``."""

    subjects = frozenset(subjects)
    indices = []
    seen = set()
    for sequence in sequences:
        recording = sequence["recording"]
        subject = recording[:3]
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if stop <= start:
            raise ValueError(f"invalid sequence slice for {recording}")
        if subject in subjects:
            indices.extend(range(start, stop))
            seen.add(subject)
    missing = subjects - seen
    if missing:
        raise ValueError(f"subject fold is missing recordings for {sorted(missing)}")
    return np.asarray(indices, dtype=np.int64)


def candidate_fit_and_selection_indices(sequences):
    """Use only the frozen fit subjects; reserve P13/P14 and P15/P16."""

    fit = sequence_indices(sequences, FIT_SUBJECTS)
    selection = sequence_indices(sequences, SELECTION_SUBJECTS)
    if not len(fit) or not len(selection):
        raise ValueError("candidate fit and selection folds must both be non-empty")
    if np.intersect1d(fit, selection).size:
        raise ValueError("candidate fit and selection folds overlap")
    return fit, selection


def candidate_fit_and_selection_sequences(sequences):
    """Split complete training recordings using the frozen selection subjects."""

    fit = [row for row in sequences if row["recording"][:3] in FIT_SUBJECTS]
    selection = [row for row in sequences if row["recording"][:3] in SELECTION_SUBJECTS]
    fit_subjects = {row["recording"][:3] for row in fit}
    selection_subjects = {row["recording"][:3] for row in selection}
    if fit_subjects != FIT_SUBJECTS or selection_subjects != SELECTION_SUBJECTS:
        raise ValueError("candidate fit or selection sequence subjects are incomplete")
    return fit, selection
