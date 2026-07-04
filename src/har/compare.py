"""Paired McNemar comparison for two HAR runs.

Usage: python -m har.compare --run-a outputs/a --run-b outputs/b --out outputs/mcnemar.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .evaluate import VERB_GROUPS


def load_preds(run):
    z = np.load(Path(run) / "val_preds.npz")
    return z["y_true"], z["y_pred"]


def resolve_classes(run_a, classes):
    if classes is not None:
        return Path(classes)
    cfg_path = Path(run_a) / "config.json"
    if cfg_path.exists():
        cfg = json.load(open(cfg_path))
        if "data" in cfg:
            return Path(cfg["data"]) / "classes.json"
    return Path("data/processed/classes.json")


def row(name, mask, corr_a, corr_b):
    a = corr_a[mask]
    b = corr_b[mask]
    ab = int((a & ~b).sum())
    ba = int((~a & b).sum())
    p = 1.0 if ab + ba == 0 else float(binomtest(ab, ab + ba, 0.5).pvalue)
    n = int(mask.sum())
    return {
        "name": name,
        "n": n,
        "acc_a": float(a.mean()) if n else 0.0,
        "acc_b": float(b.mean()) if n else 0.0,
        "b": ab,
        "c": ba,
        "p_value": p,
    }


def confusion_free(labels, y_true, y_pred, verb_groups):
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    groups = {k: [label_to_id[lbl] for lbl in v if lbl in label_to_id] for k, v in verb_groups.items()}
    good = np.ones(len(y_true), dtype=bool)
    pooled = np.zeros(len(y_true), dtype=bool)
    for ids in groups.values():
        true_in = np.isin(y_true, ids)
        pred_in = np.isin(y_pred, ids)
        same_group = true_in & pred_in
        pooled |= true_in
        good[same_group & (y_pred != y_true)] = False
    return pooled, good


def confusion_free(labels, y_true, y_pred, verb_groups):
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    groups = {k: [label_to_id[lbl] for lbl in v if lbl in label_to_id] for k, v in verb_groups.items()}
    good = np.ones(len(y_true), dtype=bool)
    pooled = np.zeros(len(y_true), dtype=bool)
    for ids in groups.values():
        true_in = np.isin(y_true, ids)
        pred_in = np.isin(y_pred, ids)
        same_group = true_in & pred_in
        pooled |= true_in
        good[same_group & (y_pred != y_true)] = False
    return pooled, good


def cross_verb_free(labels, y_true, y_pred, verb_groups):
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    groups = {k: [label_to_id[lbl] for lbl in v if lbl in label_to_id] for k, v in verb_groups.items()}
    all_ids = sorted({i for ids in groups.values() for i in ids})
    good = np.ones(len(y_true), dtype=bool)
    pooled = np.zeros(len(y_true), dtype=bool)
    pred_grouped = np.isin(y_pred, all_ids)
    for ids in groups.values():
        true_in = np.isin(y_true, ids)
        pred_in = np.isin(y_pred, ids)
        pooled |= true_in
        good[true_in & pred_grouped & ~pred_in] = False
    return pooled, good

    pooled_mask, ok_a = confusion_free(labels, y_true_a, y_pred_a, verb_groups)
    _, ok_b = confusion_free(labels, y_true_a, y_pred_b, verb_groups)
    rows.append(row("pooled_confusion_event", pooled_mask, ok_a, ok_b))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    y_true_a, y_pred_a = load_preds(args.run_a)
    y_true_b, y_pred_b = load_preds(args.run_b)
    assert np.array_equal(y_true_a, y_true_b), "run-a and run-b y_true arrays differ; compare runs on the same val set"

    classes_path = resolve_classes(args.run_a, args.classes)
    classes = json.load(open(classes_path))
    labels = [c["label"] for c in classes]
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    groups_path = classes_path.parent / "verb_groups.json"
    verb_groups = json.load(open(groups_path)) if groups_path.exists() else VERB_GROUPS

    corr_a = y_pred_a == y_true_a
    corr_b = y_pred_b == y_true_a
    rows = [row("overall", np.ones(len(y_true_a), dtype=bool), corr_a, corr_b)]
    pooled_ids = set()
    for name, group_labels in verb_groups.items():
        ids = [label_to_id[lbl] for lbl in group_labels if lbl in label_to_id]
        pooled_ids.update(ids)
        rows.append(row(name, np.isin(y_true_a, ids), corr_a, corr_b))
    rows.append(row("pooled", np.isin(y_true_a, sorted(pooled_ids)), corr_a, corr_b))

    result = {"run_a": args.run_a, "run_b": args.run_b, "classes": str(classes_path), "rows": rows}
    for r in rows:
        print(
            f"{r['name']}: n {r['n']} acc_a {r['acc_a']:.4f} acc_b {r['acc_b']:.4f}"
            f" b {r['b']} c {r['c']} p_value {r['p_value']:.6g}"
        )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
