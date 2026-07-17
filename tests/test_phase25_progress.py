import copy
import unittest

from har.protocol import protocol_contract
from phase25_cache_progress import validate_clean_sources


class Phase25ProgressTests(unittest.TestCase):
    def _index(self):
        train_subjects = {
            "P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12",
            "P13", "P14", "P15", "P16",
        }
        final_subjects = {"P02", "P05", "P06", "P07"}
        cursor = 0
        train = []
        for subject in sorted(train_subjects):
            train.append({"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 1})
            cursor += 1
        cursor = 0
        val = []
        for subject in sorted(final_subjects):
            val.append({"recording": f"{subject}_R01", "start": cursor, "stop": cursor + 1})
            cursor += 1
        return {"artifact_version": 1, "splits": {"train": train, "val": val}}

    def test_clean_source_validation_rejects_final_cache_and_provenance_drift(self):
        index = self._index()
        contract = protocol_contract(index)
        embedding = {"protocol": contract, "final_split_cached": False}
        temporal = {"protocol": contract, "embedding_config": embedding}
        self.assertEqual(validate_clean_sources(embedding, temporal, index), contract)
        changed = copy.deepcopy(embedding)
        changed["final_split_cached"] = True
        with self.assertRaisesRegex(ValueError, "cached final"):
            validate_clean_sources(changed, temporal, index)
        changed_temporal = copy.deepcopy(temporal)
        changed_temporal["embedding_config"] = {"different": True}
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_clean_sources(embedding, changed_temporal, index)


if __name__ == "__main__":
    unittest.main()
