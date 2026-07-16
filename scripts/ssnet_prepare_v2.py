"""Upgrade cached SSNet embeddings with mixed-window history targets."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from har.adaptive_context import window_history_targets


ARTIFACT_VERSION = 2


def derive_targets(source_data, sequences, background_id, num_classes):
    previous, transitioned, mixed, recent = [], [], [], []
    for sequence in sequences:
        with np.load(Path(source_data) / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
        expected = int(sequence["stop"]) - int(sequence["start"])
        if len(ends) != expected:
            raise ValueError(f"{sequence['recording']}: stream/index length mismatch")
        values = window_history_targets(
            gt, ends, background_id, num_classes
        )
        for destination, value in zip(
            (previous, transitioned, mixed, recent), values
        ):
            destination.append(value)
    return tuple(np.concatenate(values) for values in (previous, transitioned, mixed, recent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "adaptive_embedding_config.json").read_text())
    source_data = Path(config["source_data"])
    classes = json.loads((source / "classes.json").read_text())
    background_id = len(classes) - 1
    if classes[background_id].get("label") != "background":
        raise ValueError("SSNet-v2 requires background as the final class")
    index = json.loads((source / "sequence_index.json").read_text())

    for split in ("train", "val"):
        with np.load(source / f"{split}.npz", allow_pickle=False) as values:
            version = int(np.asarray(values["artifact_version"]).item())
            if version != 1:
                raise ValueError(f"{split}: expected SSNet artifact v1, got {version}")
            arrays = {
                key: np.asarray(values[key])
                for key in ("embeddings", "y", "boundary", "age", "scale_target")
            }
        previous, transitioned, mixed, recent = derive_targets(
            source_data,
            index["splits"][split],
            background_id,
            len(classes),
        )
        if not all(len(value) == len(arrays["y"]) for value in (
            previous, transitioned, mixed, recent
        )):
            raise ValueError(f"{split}: history target lengths differ from embeddings")
        np.savez_compressed(
            out / f"{split}.npz",
            artifact_version=np.int64(ARTIFACT_VERSION),
            **arrays,
            previous_y=previous.astype(np.int64, copy=False),
            transitioned=transitioned.astype(np.float32, copy=False),
            mixed_action=mixed.astype(np.float32, copy=False),
            recent_set=recent.astype(np.float32, copy=False),
        )
        print(
            f"{split}: rows={len(previous)} transitions={transitioned.mean():.3f} "
            f"multiple_actions={mixed.mean():.3f}"
        )

    for name in ("classes.json", "sequence_index.json"):
        shutil.copy(source / name, out / name)
    config.update(
        {
            "artifact_version": ARTIFACT_VERSION,
            "source_adaptive_artifact": args.source,
            "history_target": "state immediately before latest trailing-window transition",
            "mixed_action_target": "at least two distinct non-background actions in trailing window",
            "recent_set_target": "non-background action set in trailing window",
        }
    )
    (out / "adaptive_embedding_config.json").write_text(json.dumps(config, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
