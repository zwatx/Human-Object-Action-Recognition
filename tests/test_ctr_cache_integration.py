import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import phase16_embed_updates
import phase17_cache_temporal_tokens
from har.graph import Graph
from har.model import STGCN
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
)


class AlternativeEncoderCacheIntegrationTests(unittest.TestCase):
    def test_alternative_checkpoint_loads_into_embedding_and_token_caches(self):
        for operator in ("ctr_dynamic", "block_spd"):
            with self.subTest(operator=operator):
                self._assert_cache_round_trip(operator)

    def _assert_cache_round_trip(self, operator):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            run = root / "run"
            embeddings = root / "embeddings"
            tokens = root / "tokens"
            data.mkdir()
            run.mkdir()

            parents = [-1, 0, 1, 2, 3]
            train_subjects = sorted(
                FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS
            )
            train_sequences = [
                {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
                for index, subject in enumerate(train_subjects)
            ]
            val_sequences = [
                {"recording": f"{subject}_R01", "start": index, "stop": index + 1}
                for index, subject in enumerate(sorted(FINAL_SUBJECTS))
            ]
            sequence_index = {
                "splits": {"train": train_sequences, "val": val_sequences}
            }
            (data / "sequence_index.json").write_text(json.dumps(sequence_index))
            (data / "parents.json").write_text(json.dumps({"parents": parents}))
            classes = [{"label": str(index)} for index in range(13)] + [
                {"label": "background"}
            ]
            (data / "classes.json").write_text(json.dumps(classes))
            (data / "phase16_config.json").write_text(
                json.dumps({"window": 45, "stride": 15})
            )
            generator = np.random.default_rng(3)
            np.savez_compressed(
                data / "train.npz",
                X=generator.normal(size=(len(train_subjects), 3, 45, 5)).astype(np.float32),
                y=np.arange(len(train_subjects), dtype=np.int64) % 14,
                boundary=np.zeros(len(train_subjects), dtype=np.float32),
            )

            model = STGCN(
                14, Graph(parents).A, spatial_operator=operator
            )
            config = {
                "data": str(data.resolve()),
                "parents_json": str(data / "parents.json"),
                "epochs": 1,
                "seed": 0,
                "spatial_operator": operator,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "protocol": protocol_contract(sequence_index),
            }
            (run / "config.json").write_text(json.dumps(config))
            (run / "history.json").write_text(json.dumps([{"epoch": 0}]))
            torch.save(model.state_dict(), run / "best.pt")

            with (
                patch.object(sys, "argv", [
                    "phase16_embed_updates.py", "--data", str(data),
                    "--run", str(run), "--out", str(embeddings),
                    "--development-protocol", "--batch-size", "16",
                ]),
                patch.object(phase16_embed_updates, "get_device", return_value=torch.device("cpu")),
            ):
                phase16_embed_updates.main()
            with (
                patch.object(sys, "argv", [
                    "phase17_cache_temporal_tokens.py", "--data", str(data),
                    "--run", str(run), "--out", str(tokens), "--batch-size", "16",
                ]),
                patch.object(phase17_cache_temporal_tokens, "get_device", return_value=torch.device("cpu")),
            ):
                phase17_cache_temporal_tokens.main()

            embedding_config = json.loads((embeddings / "embedding_config.json").read_text())
            token_config = json.loads((tokens / "embedding_config.json").read_text())
            self.assertEqual(embedding_config["spatial_operator"], operator)
            self.assertEqual(token_config["spatial_operator"], operator)
            self.assertEqual(
                embedding_config["source_model_parameter_count"], config["parameter_count"]
            )
            self.assertFalse(token_config["final_split_cached"])
            self.assertFalse((embeddings / "val.npz").exists())
            self.assertFalse((tokens / "val.npz").exists())
            with np.load(tokens / "train.npz", allow_pickle=False) as values:
                self.assertEqual(
                    values["temporal_tokens"].shape,
                    (len(train_subjects), 12, 256),
                )


if __name__ == "__main__":
    unittest.main()
