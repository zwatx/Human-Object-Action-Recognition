"""Phase 6 diagnostics: where do errors of each verb family go?

For each run, buckets every pooled clip (true label in a verb family) by
prediction destination: correct, same family wrong object, each other
family, or ungrouped (a class outside every family — the remainder that
cross_verb_rate does not count). Averages rates over seeds and prints a
baseline-vs-fusion transition table.

Usage: PYTHONPATH=src .venv/bin/python scripts/verb_transitions.py \
    --data data/ikea_asm/processed \
    --run-a outputs/phase4/baseline_s{seed} --run-b outputs/phase4/fusion_dinov2_s{seed} \
    --out outputs/phase6/cross_verb_transitions.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)


def transition_rates(run, groups_ids):
    z = np.load(Path(run) / "val_preds.npz")
    y_true, y_pred = z["y_true"], z["y_pred"]
    fam_of = {}
    for fam, ids in groups_ids.items():
        for i in ids:
            fam_of[i] = fam
    rates = {}
    for fam, ids in groups_ids.items():
        mask = np.isin(y_true, ids)
        n = int(mask.sum())
        dest = defaultdict(int)
        for t, p in zip(y_true[mask], y_pred[mask]):
            pf = fam_of.get(int(p))
            if pf == fam:
                dest["correct" if p == t else "same family, wrong object"] += 1
            elif pf is None:
                dest["ungrouped"] += 1
            else:
                dest[f"-> {pf}"] += 1
        rates[fam] = {"n": n, **{k: v / n for k, v in dest.items()}}
    return rates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-a", required=True, help="pattern with {seed}")
    ap.add_argument("--run-b", required=True, help="pattern with {seed}")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    labels = [c["label"] for c in json.load(open(Path(args.data) / "classes.json"))]
    lid = {l: i for i, l in enumerate(labels)}
    groups = json.load(open(Path(args.data) / "verb_groups.json"))
    groups_ids = {k: [lid[l] for l in v if l in lid] for k, v in groups.items()}

    result = {}
    for tag, pattern in (("a", args.run_a), ("b", args.run_b)):
        per_seed = [transition_rates(pattern.format(seed=s), groups_ids) for s in SEEDS]
        merged = {}
        for fam in groups_ids:
            keys = sorted({k for r in per_seed for k in r[fam] if k != "n"})
            merged[fam] = {"n": per_seed[0][fam]["n"]}
            for k in keys:
                merged[fam][k] = float(np.mean([r[fam].get(k, 0.0) for r in per_seed]))
        result[tag] = {"runs": pattern, "families": merged}

    for fam in groups_ids:
        a, b = result["a"]["families"][fam], result["b"]["families"][fam]
        keys = sorted(set(a) | set(b) - {"n"}, key=lambda k: -max(a.get(k, 0), b.get(k, 0)))
        print(f"\n{fam} (n={a['n']})   baseline -> fusion")
        for k in keys:
            if k == "n":
                continue
            va, vb = a.get(k, 0.0), b.get(k, 0.0)
            if max(va, vb) < 0.005:
                continue
            marker = " <<<" if vb - va >= 0.03 else ""
            print(f"  {k:28s} {100*va:5.1f} -> {100*vb:5.1f}{marker}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2)
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
