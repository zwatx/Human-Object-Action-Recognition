"""Build the Phase 8 scoreboard and error budget from saved predictions.

Usage: PYTHONPATH=src .venv/bin/python scripts/phase8_scoreboard.py \
    --out outputs/phase8
"""

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_cache = Path(tempfile.gettempdir()) / "har_phase8_cache"
for _name in ("matplotlib", "xdg"):
    (_cache / _name).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache / "xdg"))

from har.evaluate import object_identity_metrics  # noqa: E402


SEEDS = (0, 1, 2)
TINY = 50
DATASETS = {
    "inhard_xsubject": {
        "data": "data/processed_xsubject",
        "stages": {
            "baseline": "outputs/phase0/xsubject_s{seed}",
            "fusion": "outputs/phase3/xsubject_dinov2_s{seed}",
            "factorized": "outputs/phase7/factorized_dinov2_s{seed}",
        },
        "occlusion_families": [],
    },
    "ikea_crossenv": {
        "data": "data/ikea_asm/processed",
        "stages": {
            "baseline": "outputs/phase4/baseline_s{seed}",
            "fusion": "outputs/phase4/fusion_dinov2_s{seed}",
            "factorized": "outputs/phase6/factorized_dinov2_s{seed}",
        },
        "occlusion_families": ["attach"],
    },
}
ERROR_BUCKETS = ("correct", "same_family_wrong_object", "cross_family",
                 "grouped_to_ungrouped", "ungrouped_true_error")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def run_path(pattern, seed):
    return Path(pattern.format(seed=seed))


def mean_std(values):
    arr = np.array(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)),
            "values": [float(x) for x in arr]}


def pct(x):
    return f"{100 * x:.1f}"


def pct_ms(row):
    return f"{pct(row['mean'])} +/- {pct(row['std'])}"


def metric_ms(row):
    return f"{row['mean']:.3f} +/- {row['std']:.3f}"
