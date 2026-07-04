"""Phase 5 B1 control: break the segment->embedding pairing.

Permutes the aligned RGB feature rows within each split independently
(seeded), so fusion trains with the same architecture, parameter count, and
feature statistics but wrong-segment crops. If the fusion gain survives this,
it was capacity/regularization, not the object cue.

Usage: PYTHONPATH=src .venv/bin/python scripts/shuffle_rgb_features.py \
    --data data/ikea_asm/processed --model dinov2 --seed 0
Writes: <data>/rgb_<model>_shuffled_s<seed>.npz
"""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="processed split dir")
    ap.add_argument("--model", default="dinov2")
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    data = Path(args.data)
    z = np.load(data / f"rgb_{args.model}.npz")
    rng = np.random.default_rng(args.seed)
    shuffled = {split: z[split][rng.permutation(len(z[split]))] for split in ("train", "val")}
    for split in shuffled:
        assert not np.array_equal(shuffled[split], z[split])
    out = data / f"rgb_{args.model}_shuffled_s{args.seed}.npz"
    np.savez_compressed(out, **shuffled)
    print(f"wrote {out}: " + ", ".join(f"{k} {v.shape}" for k, v in shuffled.items()))


if __name__ == "__main__":
    main()
