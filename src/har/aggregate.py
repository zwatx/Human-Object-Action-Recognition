"""Aggregate repeated HAR runs.

Usage: python -m har.aggregate --runs outputs/phase0/official_s0 outputs/phase0/official_s1 --out outputs/phase0/official_summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np


def mean_std(vals):
    vals = np.array(vals, dtype=float)
    return {"mean": float(vals.mean()), "std": float(vals.std())}


def optional_mean_std(rows, key):
    if all(key in row for row in rows):
        return mean_std([row[key] for row in rows])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reports = []
    for run in args.runs:
        reports.append(json.load(open(Path(run) / "report.json")))

    pooled = [r["object_identity"]["pooled"] for r in reports]
    labels = [row["label"] for row in reports[0]["per_class"]]
    per_class = []
    for i, label in enumerate(labels):
        vals = [r["per_class"][i]["accuracy"] for r in reports]
        ns = [r["per_class"][i]["n"] for r in reports]
        row = {"label": label, "n": int(ns[0])}
        row.update(mean_std(vals))
        per_class.append(row)

    object_identity = {
        "verb_recall": mean_std([r["verb_recall"] for r in pooled]),
        "object_acc_given_verb": mean_std([r["object_acc_given_verb"] for r in pooled]),
        "object_confusion_rate": mean_std([r["object_confusion_rate"] for r in pooled]),
    }
    for key in ("cross_verb_rate", "takeput_supergroup_confusion_rate"):
        stats = optional_mean_std(pooled, key)
        if stats is not None:
            object_identity[key] = stats

    summary = {
        "std": "population",
        "runs": args.runs,
        "val_accuracy_values": [r["val_accuracy"] for r in reports],
        "val_accuracy": mean_std([r["val_accuracy"] for r in reports]),
        "macro_f1": mean_std([r["macro_f1"] for r in reports]),
        "object_identity_pooled": object_identity,
        "per_class": per_class,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2)
    print("std: population")
    print("runs:", len(args.runs))
    print("val_accuracy:", f"{summary['val_accuracy']['mean']:.4f} +/- {summary['val_accuracy']['std']:.4f}")
    print("macro_f1:", f"{summary['macro_f1']['mean']:.4f} +/- {summary['macro_f1']['std']:.4f}")
    obj = summary["object_identity_pooled"]
    for k in ("verb_recall", "object_acc_given_verb", "object_confusion_rate",
              "cross_verb_rate", "takeput_supergroup_confusion_rate"):
        if k in obj:
            print(f"pooled {k}: {obj[k]['mean']:.4f} +/- {obj[k]['std']:.4f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
