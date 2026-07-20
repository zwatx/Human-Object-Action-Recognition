import unittest

import numpy as np

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    PROTOCOL_ID,
    SELECTION_SUBJECTS,
    candidate_fit_and_selection_indices,
    candidate_fit_and_selection_sequences,
    clean_protocol_contract,
    protocol_contract,
    protocol_partitions,
    sequence_indices,
    validate_split_array_lengths,
)


def sequence_index():
    train_subjects = [
        *sorted(FIT_SUBJECTS),
        *sorted(CALIBRATION_SUBJECTS),
        *sorted(SELECTION_SUBJECTS),
    ]
    train = []
    cursor = 0
    for subject in train_subjects:
        train.append(
            {"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 2}
        )
        cursor += 2
    val = []
    cursor = 0
    for subject in sorted(FINAL_SUBJECTS):
        val.append(
            {"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 3}
        )
        cursor += 3
    return {"splits": {"train": train, "val": val}}


class ProtocolTests(unittest.TestCase):
    def test_subject_folds_are_exact_disjoint_and_keep_complete_recordings(self):
        index = sequence_index()
        partitions = protocol_partitions(index)
        self.assertEqual(set(partitions), {"fit", "calibration", "selection", "final"})
        expected = {
            "fit": FIT_SUBJECTS,
            "calibration": CALIBRATION_SUBJECTS,
            "selection": SELECTION_SUBJECTS,
            "final": FINAL_SUBJECTS,
        }
        for role, subjects in expected.items():
            self.assertEqual(partitions[role]["subjects"], subjects)
            self.assertEqual(
                {row["recording"][:3] for row in partitions[role]["sequences"]},
                set(subjects),
            )
        train_indices = [
            partitions[role]["indices"]
            for role in ("fit", "calibration", "selection")
        ]
        np.testing.assert_array_equal(
            np.sort(np.concatenate(train_indices)),
            np.arange(2 * (len(FIT_SUBJECTS) + 4)),
        )
        self.assertFalse(set(train_indices[0]) & set(train_indices[1]))
        self.assertFalse(set(train_indices[0]) & set(train_indices[2]))
        self.assertFalse(set(train_indices[1]) & set(train_indices[2]))

        contract = protocol_contract(index)
        self.assertEqual(contract["protocol_id"], PROTOCOL_ID)
        self.assertEqual(contract["checkpoint_role"], "selection")
        self.assertFalse(contract["final_used_for_training_or_checkpointing"])

        clean = clean_protocol_contract(index)
        self.assertEqual(clean["protocol_id"], "inhard_subject_dev_v2")
        self.assertEqual(clean["checkpoint_role"], "calibration")
        self.assertFalse(clean["selection_used_for_training_or_checkpointing"])

    def test_candidate_fit_excludes_calibration_subjects(self):
        sequences = sequence_index()["splits"]["train"]
        fit, selection = candidate_fit_and_selection_indices(sequences)
        calibration = sequence_indices(sequences, CALIBRATION_SUBJECTS)
        self.assertFalse(set(fit) & set(calibration))
        self.assertFalse(set(selection) & set(calibration))
        fit_sequences, selection_sequences = candidate_fit_and_selection_sequences(
            sequences
        )
        self.assertEqual(
            {row["recording"][:3] for row in fit_sequences}, set(FIT_SUBJECTS)
        )
        self.assertEqual(
            {row["recording"][:3] for row in selection_sequences},
            set(SELECTION_SUBJECTS),
        )

    def test_protocol_rejects_missing_role_subject(self):
        index = sequence_index()
        index["splits"]["train"] = [
            row
            for row in index["splits"]["train"]
            if not row["recording"].startswith("P14_")
        ]
        # Rebase the remaining slices so the failure is specifically subject coverage.
        for offset, row in enumerate(index["splits"]["train"]):
            row["start"], row["stop"] = offset * 2, offset * 2 + 2
        with self.assertRaisesRegex(ValueError, "missing=\\['P14'\\]"):
            protocol_partitions(index)

    def test_sequence_indices_rejects_missing_subject(self):
        with self.assertRaisesRegex(ValueError, "missing recordings"):
            sequence_indices(
                [{"recording": "P01_R01", "start": 0, "stop": 2}],
                {"P01", "P03"},
            )

    def test_split_lengths_reject_trailing_or_mismatched_rows(self):
        sequences = sequence_index()["splits"]["train"]
        expected = sequences[-1]["stop"]
        validate_split_array_lengths(
            sequences, (np.zeros(expected), np.zeros(expected)), "train"
        )
        with self.assertRaisesRegex(ValueError, "do not match array lengths"):
            validate_split_array_lengths(
                sequences, (np.zeros(expected + 1), np.zeros(expected)), "train"
            )


if __name__ == "__main__":
    unittest.main()
