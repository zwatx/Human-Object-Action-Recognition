import unittest

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
)


def _sequences(subjects):
    rows = []
    for index, subject in enumerate(subjects):
        rows.append(
            {
                "recording": f"{subject}_R01",
                "start": index,
                "stop": index + 1,
                "stream": f"streams/{subject}_R01.npz",
            }
        )
    return rows


class RedactedProtocolTests(unittest.TestCase):
    def test_clean_protocol_accepts_explicitly_redacted_final_split(self):
        development = sorted(FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS)
        index = {
            "protected_final_redacted": True,
            "splits": {"train": _sequences(development), "val": []},
        }
        contract = clean_protocol_contract(index)
        self.assertEqual(contract["final_subjects"], sorted(FINAL_SUBJECTS))
        self.assertEqual(contract["final_recordings"], [])
        self.assertFalse(contract["final_used_for_training_or_checkpointing"])

    def test_redacted_contract_rejects_named_final_recordings(self):
        development = sorted(FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS)
        index = {
            "protected_final_redacted": True,
            "splits": {
                "train": _sequences(development),
                "val": _sequences(sorted(FINAL_SUBJECTS)),
            },
        }
        with self.assertRaisesRegex(ValueError, "must not list protected-final"):
            clean_protocol_contract(index)


if __name__ == "__main__":
    unittest.main()
