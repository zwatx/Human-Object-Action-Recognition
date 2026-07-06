"""Build the Phase 8 scoreboard and error budget from saved predictions.

Usage: PYTHONPATH=src .venv/bin/python scripts/phase8_scoreboard.py \
    --out outputs/scoreboard_current

The historical Phase 8 snapshot lives in outputs/phase8 (IKEA final stage =
phase6 factorized); do not regenerate it with the current config, which
anchors IKEA to the promoted phase9 recipe_r5 runs.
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
        # which stage is the current final (promoted) model for this dataset
        "final_stage": "factorized",
        "occlusion_families": [],
    },
    "ikea_crossenv": {
        "data": "data/ikea_asm/processed",
        "stages": {
            "baseline": "outputs/phase4/baseline_s{seed}",
            "fusion": "outputs/phase4/fusion_dinov2_s{seed}",
            "factorized": "outputs/phase6/factorized_dinov2_s{seed}",
            "recipe_r5": "outputs/phase9/ikea_r5_s{seed}",
            # Phase 11 cand. 7 promotion (docs/phase11_results.md): the
            # lr-0.1 combo runs live under their original phase9 sweep name
            "recipe_c7": "outputs/phase9/ikea_c1_s{seed}",
            # Phase 13 S3 promotion (docs/phase13_results.md)
            "streams_s3": "outputs/phase13/ikea_s3_s{seed}",
            # Step D addendum promotion (docs/phase9_results.md): DINOv3
            # features under the S3 streams config
            "dinov3_s3": "outputs/phase9/ikea_dinov3_s3_s{seed}",
        },
        "final_stage": "dinov3_s3",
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


def dataset_labels(data_dir):
    return [c["label"] for c in load_json(data_dir / "classes.json")]


def group_ids(groups, labels):
    label_to_id = {label: i for i, label in enumerate(labels)}
    return {name: [label_to_id[label] for label in members if label in label_to_id]
            for name, members in groups.items()}


def family_of(groups_ids):
    out = {}
    for family, ids in groups_ids.items():
        for class_id in ids:
            out[class_id] = family
    return out


def meta_action(row, label_set):
    action = row.get("action")
    if action in label_set:
        return action
    if row.get("meta_label") in label_set:
        return row["meta_label"]
    if isinstance(action, str) and "] " in action and action.split("] ", 1)[1] in label_set:
        return action.split("] ", 1)[1]
    raise ValueError(f"metadata action does not match a class label: {action!r}")


def meta_counts(data_dir, split, labels):
    label_set = set(labels)
    counts = Counter(meta_action(row, label_set) for row in load_json(data_dir / f"{split}_meta.json"))
    return {label: int(counts.get(label, 0)) for label in labels}


def report(run):
    return load_json(run / "report.json")


def preds(run):
    with np.load(run / "val_preds.npz") as z:
        return z["y_true"].copy(), z["y_pred"].copy()


def same_metrics(a, b, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_metrics(a[k], b[k], tol) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < tol
    return a == b


def check_object_identity(run, rep, labels, groups, warnings):
    y_true, y_pred = preds(run)
    got = object_identity_metrics(y_true, y_pred, labels, groups=groups)
    if not same_metrics(rep["object_identity"], got):
        msg = f"WARNING: object_identity mismatch for {run}"
        print(msg)
        warnings.append(msg)


def exact_acc(run, ids):
    y_true, y_pred = preds(run)
    mask = np.isin(y_true, ids)
    return int(mask.sum()), float((y_true[mask] == y_pred[mask]).mean()) if mask.any() else 0.0


def build_headline(cfg, labels, groups, warnings):
    out = {}
    for stage, pattern in cfg["stages"].items():
        reps = []
        for seed in SEEDS:
            r = report(run_path(pattern, seed))
            check_object_identity(run_path(pattern, seed), r, labels, groups, warnings)
            reps.append(r)
        pooled = [r["object_identity"]["pooled"] for r in reps]
        out[stage] = {
            "top1": mean_std([r["val_accuracy"] for r in reps]),
            "macro_f1": mean_std([r["macro_f1"] for r in reps]),
            "pooled_verb_recall": mean_std([p["verb_recall"] for p in pooled]),
            "pooled_object_acc_given_verb": mean_std([p["object_acc_given_verb"] for p in pooled]),
            "pooled_object_confusion_rate": mean_std([p["object_confusion_rate"] for p in pooled]),
            "pooled_cross_verb_rate": mean_std([p["cross_verb_rate"] for p in pooled]),
        }
    return out


def per_family(cfg, labels, groups_ids):
    grouped = {class_id for ids in groups_ids.values() for class_id in ids}
    ungrouped = [i for i in range(len(labels)) if i not in grouped]
    rows = []
    for family, ids in list(groups_ids.items()) + [("ungrouped", ungrouped)]:
        row = {"family": family, "n": None, "stages": {}}
        for stage, pattern in cfg["stages"].items():
            exact = [exact_acc(run_path(pattern, seed), ids) for seed in SEEDS]
            row["n"] = int(exact[0][0])
            row["stages"][stage] = {"family_exact_acc": mean_std([x[1] for x in exact])}
            if family != "ungrouped":
                metrics = [report(run_path(pattern, seed))["object_identity"][family] for seed in SEEDS]
                row["stages"][stage].update({
                    "verb_recall": mean_std([m["verb_recall"] for m in metrics]),
                    "object_confusion_rate": mean_std([m["object_confusion_rate"] for m in metrics]),
                })
        rows.append(row)
    return rows


def transition_seed(run, groups_ids):
    y_true, y_pred = preds(run)
    fam = family_of(groups_ids)
    out = {}
    for family, ids in groups_ids.items():
        keys = ["correct", "same_family_wrong_object", "ungrouped_pred"]
        keys += [f"-> {other}" for other in groups_ids if other != family]
        counts = defaultdict(int)
        mask = np.isin(y_true, ids)
        for true_id, pred_id in zip(y_true[mask], y_pred[mask]):
            true_id, pred_id = int(true_id), int(pred_id)
            pred_family = fam.get(pred_id)
            if pred_family == family:
                key = "correct" if pred_id == true_id else "same_family_wrong_object"
            elif pred_family is None:
                key = "ungrouped_pred"
            else:
                key = f"-> {pred_family}"
            counts[key] += 1
        n = int(mask.sum())
        out[family] = {"n": n, "rates": {key: float(counts[key] / n) if n else 0.0 for key in keys}}
    return out


def transitions(pattern, groups_ids):
    seeds = [transition_seed(run_path(pattern, seed), groups_ids) for seed in SEEDS]
    out = {}
    for family in groups_ids:
        keys = sorted({key for seed in seeds for key in seed[family]["rates"]})
        out[family] = {"n": int(seeds[0][family]["n"]),
                       "rates": {key: mean_std([s[family]["rates"].get(key, 0.0) for s in seeds])
                                 for key in keys}}
    return out


def budget_seed(run, groups_ids, train_counts, labels, occlusion_families):
    y_true, y_pred = preds(run)
    fam = family_of(groups_ids)
    occlusion_families = set(occlusion_families)
    tiny_ids = {i for i, label in enumerate(labels) if train_counts[label] < TINY}
    counts, overlays = Counter(), Counter()
    for true_id, pred_id in zip(y_true, y_pred):
        true_id, pred_id = int(true_id), int(pred_id)
        true_family, pred_family = fam.get(true_id), fam.get(pred_id)
        correct = true_id == pred_id
        if correct:
            counts["correct"] += 1
        elif true_family is None:
            counts["ungrouped_true_error"] += 1
        elif pred_family == true_family:
            counts["same_family_wrong_object"] += 1
        elif pred_family is None:
            counts["grouped_to_ungrouped"] += 1
        else:
            counts["cross_family"] += 1
        overlays["tiny_class"] += int((not correct) and true_id in tiny_ids)
        overlays["occlusion_limited"] += int((not correct) and true_family in occlusion_families)
    n = len(y_true)
    rates = {bucket: float(counts[bucket] / n) for bucket in ERROR_BUCKETS}
    if abs(sum(rates.values()) - 1.0) > 1e-9:
        raise AssertionError(f"error budget does not sum to 1.0 for {run}")
    errors = n - counts["correct"]
    shares = {bucket: float(counts[bucket] / errors) if errors else 0.0 for bucket in ERROR_BUCKETS}
    overlay_rates = {key: float(overlays[key] / n) for key in ("tiny_class", "occlusion_limited")}
    overlay_shares = {key: float(overlays[key] / errors) if errors else 0.0
                      for key in ("tiny_class", "occlusion_limited")}
    return rates, shares, overlay_rates, overlay_shares


def error_budget(pattern, groups_ids, train_counts, labels, occlusion_families):
    seeds = [budget_seed(run_path(pattern, seed), groups_ids, train_counts, labels, occlusion_families)
             for seed in SEEDS]
    tiny = [{"label": label, "n_train": int(train_counts[label])}
            for label in labels if train_counts[label] < TINY]
    out = {"partition": {}, "overlays": {}}
    for bucket in ERROR_BUCKETS:
        rate = mean_std([s[0][bucket] for s in seeds])
        out["partition"][bucket] = {
            "rate": rate,
            "max_avg_gain_pts": float(rate["mean"] * 100 / 2) if bucket != "correct" else 0.0,
        }
        if bucket != "correct":  # share-of-errors is meaningless for the correct row
            out["partition"][bucket]["share_of_errors"] = mean_std([s[1][bucket] for s in seeds])
    for key in ("tiny_class", "occlusion_limited"):
        out["overlays"][key] = {
            "rate": mean_std([s[2][key] for s in seeds]),
            "share_of_errors": mean_std([s[3][key] for s in seeds]),
        }
    out["overlays"]["tiny_class"]["classes"] = sorted(tiny, key=lambda x: (x["n_train"], x["label"]))
    return out


def per_class(pattern, labels, train_counts, val_counts):
    reps = [{row["label"]: row for row in report(run_path(pattern, seed))["per_class"]} for seed in SEEDS]
    rows = []
    for label in labels:
        rows.append({
            "label": label,
            "n_train": int(train_counts[label]),
            "n_val": int(val_counts[label]),
            "accuracy": mean_std([r[label]["accuracy"] for r in reps]),
            "f1": mean_std([r[label]["f1"] for r in reps]),
            "tiny": bool(train_counts[label] < TINY),
        })
    return sorted(rows, key=lambda row: (row["accuracy"]["mean"], row["label"]))


def build_dataset(cfg, warnings):
    data_dir = Path(cfg["data"])
    labels = dataset_labels(data_dir)
    groups = load_json(data_dir / "verb_groups.json")
    groups_ids = group_ids(groups, labels)
    train_counts = meta_counts(data_dir, "train", labels)
    val_counts = meta_counts(data_dir, "val", labels)
    final = cfg["stages"][cfg["final_stage"]]
    return {
        "data_dir": str(data_dir),
        "occlusion_families": list(cfg["occlusion_families"]),
        "final_stage": cfg["final_stage"],
        "headline": build_headline(cfg, labels, groups, warnings),
        "per_family": per_family(cfg, labels, groups_ids),
        "transitions": transitions(final, groups_ids),
        "error_budget": error_budget(final, groups_ids, train_counts, labels, cfg["occlusion_families"]),
        "per_class": per_class(final, labels, train_counts, val_counts),
    }


def two_eval(datasets):
    out = {"stages": {}}
    for stage in ("baseline", "fusion", "factorized"):
        means = {name: data["headline"][stage]["top1"]["mean"] for name, data in datasets.items()}
        out["stages"][stage] = {"top1": float(np.mean(list(means.values()))),
                                "dataset_top1_means": means}
    # "final" mixes each dataset's promoted stage (they may differ)
    finals = {name: data["headline"][data["final_stage"]]["top1"]["mean"]
              for name, data in datasets.items()}
    out["stages"]["final"] = {"top1": float(np.mean(list(finals.values()))),
                              "dataset_top1_means": finals,
                              "dataset_final_stages": {name: data["final_stage"]
                                                       for name, data in datasets.items()}}
    paired = [float(np.mean([data["headline"][data["final_stage"]]["top1"]["values"][i]
                             for data in datasets.values()])) for i in range(len(SEEDS))]
    out["final_per_seed_top1"] = mean_std(paired)
    return out


def ranked(datasets):
    rows = []
    for dataset, data in datasets.items():
        for bucket, row in data["error_budget"]["partition"].items():
            if bucket != "correct":
                rows.append({"dataset": dataset, "bucket": bucket, "rate": row["rate"]["mean"],
                             "max_avg_gain_pts": row["max_avg_gain_pts"]})
    return sorted(rows, key=lambda x: (-x["max_avg_gain_pts"], x["dataset"], x["bucket"]))


def markdown(scoreboard):
    lines = ["# Phase 8 Scoreboard", "",
             "*Generated from saved `report.json` and `val_preds.npz` files.*", ""]
    for dataset, data in scoreboard["datasets"].items():
        lines += [f"## {dataset}", "",
                  "| stage | top-1 | macro-F1 | verb recall | obj-acc given verb | same-family confusion | cross-family |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for stage, h in data["headline"].items():
            lines.append(f"| {stage} | {pct_ms(h['top1'])} | {metric_ms(h['macro_f1'])} "
                         f"| {pct_ms(h['pooled_verb_recall'])} | {pct_ms(h['pooled_object_acc_given_verb'])} "
                         f"| {pct_ms(h['pooled_object_confusion_rate'])} | {pct_ms(h['pooled_cross_verb_rate'])} |")
        lines += ["", "### Per-family", "",
                  "| family | n | stage | verb recall | same-family confusion | exact acc |",
                  "|---|---:|---|---:|---:|---:|"]
        for row in data["per_family"]:
            for stage in row["stages"]:
                s = row["stages"][stage]
                lines.append(f"| {row['family']} | {row['n']} | {stage} "
                             f"| {pct_ms(s['verb_recall']) if 'verb_recall' in s else ''} "
                             f"| {pct_ms(s['object_confusion_rate']) if 'object_confusion_rate' in s else ''} "
                             f"| {pct_ms(s['family_exact_acc'])} |")
        lines += ["", "### Error Budget", "",
                  "| bucket | rate | share of errors | max avg gain pts |",
                  "|---|---:|---:|---:|"]
        for bucket, row in data["error_budget"]["partition"].items():
            share = pct_ms(row["share_of_errors"]) if "share_of_errors" in row else ""
            lines.append(f"| {bucket} | {pct_ms(row['rate'])} | {share} "
                         f"| {row['max_avg_gain_pts']:.1f} |")
        lines += ["", "Overlays:", ""]
        for key, row in data["error_budget"]["overlays"].items():
            if key == "tiny_class":
                classes = ", ".join(f"{x['label']} ({x['n_train']})" for x in row["classes"]) or "none"
                lines.append(f"- tiny_class: {pct_ms(row['rate'])} of clips, "
                             f"{pct_ms(row['share_of_errors'])} of errors; classes: {classes}")
            else:
                lines.append(f"- {key}: {pct_ms(row['rate'])} of clips, "
                             f"{pct_ms(row['share_of_errors'])} of errors")
        lines += ["", "### Worst Final-Model Classes", "",
                  "| label | train | val | acc | F1 | tiny |",
                  "|---|---:|---:|---:|---:|---|"]
        for row in data["per_class"][:10]:
            lines.append(f"| {row['label']} | {row['n_train']} | {row['n_val']} "
                         f"| {pct_ms(row['accuracy'])} | {metric_ms(row['f1'])} | {row['tiny']} |")
        lines.append("")
    two = scoreboard["two_eval_average_top1"]
    lines += ["## Two-eval Average", ""]
    lines += [f"- {stage}: {pct(row['top1'])}" for stage, row in two["stages"].items()]
    lines += ["- final per seed: " + " / ".join(pct(x) for x in two["final_per_seed_top1"]["values"]),
              "", "## Ranked Fixable Buckets", "",
              "| rank | dataset | bucket | rate | max avg gain pts |",
              "|---:|---|---|---:|---:|"]
    for i, row in enumerate(scoreboard["ranked_fixable_buckets"], 1):
        lines.append(f"| {i} | {row['dataset']} | {row['bucket']} | {pct(row['rate'])} "
                     f"| {row['max_avg_gain_pts']:.1f} |")
    return "\n".join(lines) + "\n"


def print_summary(scoreboard):
    print("Final-model headlines")
    for dataset, data in scoreboard["datasets"].items():
        h = data["headline"][data["final_stage"]]
        print(f"{dataset} ({data['final_stage']}): top-1 {pct_ms(h['top1'])}, "
              f"macro_f1 {h['macro_f1']['mean']:.3f}, "
              f"same-family confusion {pct_ms(h['pooled_object_confusion_rate'])}, "
              f"cross-family {pct_ms(h['pooled_cross_verb_rate'])}")
    two = scoreboard["two_eval_average_top1"]
    print(f"final two-eval average top-1: {pct(two['stages']['final']['top1'])}")
    ikea_data = scoreboard["datasets"]["ikea_crossenv"]
    ikea = ikea_data["headline"][ikea_data["final_stage"]]["top1"]["values"]
    print("ikea_crossenv final per-seed top-1: " + " / ".join(f"{x:.3f}" for x in ikea))
    print("Ranked fixable buckets")
    for i, row in enumerate(scoreboard["ranked_fixable_buckets"], 1):
        print(f"{i}. {row['dataset']} {row['bucket']}: rate {pct(row['rate'])}%, "
              f"max_avg_gain {row['max_avg_gain_pts']:.1f} pts")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/scoreboard_current",
                    help="output directory (outputs/phase8 is the frozen Phase 8 snapshot)")
    args = ap.parse_args()

    warnings = []
    datasets = {name: build_dataset(cfg, warnings) for name, cfg in DATASETS.items()}
    scoreboard = {
        "meta": {
            "seeds": list(SEEDS),
            "run_dirs": {name: {stage: [str(run_path(pattern, seed)) for seed in SEEDS]
                                for stage, pattern in cfg["stages"].items()}
                         for name, cfg in DATASETS.items()},
            "tiny_class_threshold": TINY,
            "occlusion_families": {name: list(cfg["occlusion_families"])
                                   for name, cfg in DATASETS.items()},
            "latency_note": "Latency is measured by a separate script and merged later.",
            "provenance_warnings": warnings,
        },
        "datasets": datasets,
    }
    scoreboard["two_eval_average_top1"] = two_eval(datasets)
    scoreboard["ranked_fixable_buckets"] = ranked(datasets)

    if warnings:
        raise SystemExit(f"{len(warnings)} provenance mismatch(es) between val_preds.npz "
                         "and report.json; refusing to write scoreboard artifacts")

    out = Path(args.out)
    dump_json(out / "scoreboard.json", scoreboard)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scoreboard.md").write_text(markdown(scoreboard))
    print_summary(scoreboard)
    print(f"wrote {out / 'scoreboard.json'}")
    print(f"wrote {out / 'scoreboard.md'}")


if __name__ == "__main__":
    main()
