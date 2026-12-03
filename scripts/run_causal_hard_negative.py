#!/usr/bin/env python3
"""Fit and replay one-vs-background classifiers on the causal development folds."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from sklearn.linear_model import LogisticRegression

from evaluate_causal_benchmark import BACKGROUND, checked_hash, score
from har.evidence import sha256_file, write_once_json
from run_causal_background_threshold import Experiment, mean_metrics, recording_cuts
from summarize_causal_benchmark import aggregate, verify_bundle
from train_causal_benchmark_heads import select_rows

THRESHOLD_ROOT = Path("outputs/causal_background_threshold_20261126")
THRESHOLD_PLAN = Path("configs/causal_background_threshold_20261126.json")


def read_context(plan_path):
    plan = json.loads(plan_path.read_text())
    checked_hash(THRESHOLD_PLAN, plan["threshold_plan_sha256"])
    lock_path = THRESHOLD_ROOT / "lock.json"
    checked_hash(lock_path, plan["threshold_lock_sha256"])
    lock = json.loads(lock_path.read_text())
    experiment = Experiment(THRESHOLD_PLAN, THRESHOLD_ROOT)
    if lock["dominant_class"] != plan["class_id"] or lock["protected_final_opened"] is not False:
        raise ValueError("background study class or scope changed")
    return plan, experiment


def embedding_features(experiment, backbone, rows, history):
    name = f"embeddings_s{backbone}.npy"
    path = experiment.benchmark / "embeddings" / name
    checked_hash(path, experiment.embeddings["embedding_sha256"][name])
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    features = [recent_features(data[row["start"]:row["stop"]], history) for row in rows]
    return np.concatenate(features)


def recent_features(embeddings, history):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    index = np.arange(1, len(embeddings) + 1)
    start = np.maximum(index - history, 0)
    prefix = np.vstack((np.zeros(embeddings.shape[1]), np.cumsum(embeddings, axis=0)))
    trailing = (prefix[index] - prefix[start]) / (index - start)[:, None]
    return np.concatenate((embeddings, trailing), axis=1)


def fit_binary(plan, features, labels):
    relevant = (labels == BACKGROUND) | (labels == plan["class_id"])
    features = features[relevant]
    y = (labels[relevant] == plan["class_id"]).astype(np.int64)
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-5)
    x = (features - mean) / scale
    uniform = LogisticRegression(C=plan["logistic_c"], max_iter=1000).fit(x, y)
    background = np.flatnonzero(y == 0)
    hard_count = int(len(background) * plan["hard_negative_fraction"])
    ranked = np.argsort(-uniform.decision_function(x[background]), kind="stable")
    weights = np.ones(len(y))
    weights[background[ranked[:hard_count]]] = plan["hard_negative_weight"]
    hard = LogisticRegression(C=plan["logistic_c"], max_iter=1000).fit(x, y, sample_weight=weights)
    parameters = {}
    for name, model in (("uniform", uniform), ("hard_negative", hard)):
        if model.n_iter_[0] >= model.max_iter or model.classes_.tolist() != [0, 1]:
            raise ValueError(f"binary fit failed for {name}")
        coefficient = model.coef_[0] / scale
        intercept = model.intercept_[0] - mean @ coefficient
        parameters[name] = np.r_[coefficient, intercept]
        np.testing.assert_allclose(features @ coefficient + intercept, model.decision_function(x), atol=1e-10)
    return parameters, {"background": len(background), "hard_background": hard_count, "assemble": int(y.sum())}


def decode(logits, binary_gap, weight, bias, class_id):
    raw = logits.argmax(axis=-1)
    if weight == 0 and bias == 0:
        return raw
    eligible = logits[..., :BACKGROUND].argmax(axis=-1) == class_id
    gap = (1 - weight) * (logits[..., class_id] - logits[..., BACKGROUND]) + weight * binary_gap
    return np.where(eligible, np.where(gap >= bias, class_id, BACKGROUND), raw)


def rank(row):
    return (row["metrics"]["update_accuracy"], -row["weight"], -abs(row["bias"]), -row["bias"])


def train_and_lock(plan_path, output, plan, exp):
    rows = exp.recordings("fit")
    baseline_inputs, labels, receipts = exp.fit_inputs(rows)
    cuts = recording_cuts(rows)
    prediction_logits = [values[0] for values in baseline_inputs]
    raw = [values.argmax(axis=1) for values in prediction_logits]
    baseline = mean_metrics([score(rows, np.split(values, cuts), exp.targets)["metrics"] for values in raw])
    held_masks = [np.concatenate([np.repeat(row["subject"] in fold, len(row["labels"])) for row in rows])
                  for fold in exp.folds]
    full_names = {r["recording"] for r in exp.fit}
    full_fit = [row for row in rows if row["recording"] in full_names]
    saved, splits = {}, {}
    for backbone in exp.parent["backbones"]:
        features = embedding_features(exp, backbone, rows, plan["history_updates"])
        gaps = {name: np.empty(len(labels), dtype=np.float64) for name in ("uniform", "hard_negative")}
        splits[str(backbone)] = []
        for fold, held_mask in zip(exp.folds, held_masks, strict=True):
            training = [row for row in full_fit if row["subject"] not in fold]
            fitted, counts = fit_binary(plan, select_rows(features, training), select_rows(labels, training))
            for name, params in fitted.items():
                gaps[name][held_mask] = features[held_mask] @ params[:-1] + params[-1]
            splits[str(backbone)].append({
                "held": fold, "gradient_recordings": [r["recording"] for r in training], **counts,
            })
        final, counts = fit_binary(plan, select_rows(features, full_fit), select_rows(labels, full_fit))
        splits[str(backbone)].append({"held": [], "gradient_recordings": [r["recording"] for r in full_fit], **counts})
        for name in gaps:
            saved[f"oof_{name}_{backbone}"] = gaps[name]
            saved[f"coef_{name}_{backbone}"] = final[name]
        print(f"backbone {backbone}: four held-subject fits and one full fit per recipe", flush=True)
    candidates = {}
    chosen = {}
    for name in plan["recipes"]:
        grid = list(itertools.product([0.0] if name == "static" else plan["mix_weights"], plan["background_biases"]))
        if (0.0, 0.0) not in grid:
            grid.insert(0, (0.0, 0.0))
        candidates[name] = []
        for weight, bias in grid:
            predicted = [decode(logits, saved.get(f"oof_{name}_{b}", 0.0), weight, bias, plan["class_id"])
                         for b, logits in zip(exp.parent["backbones"], prediction_logits, strict=True)]
            metrics = mean_metrics([score(rows, np.split(values, cuts), exp.targets)["metrics"] for values in predicted])
            differences = {key: metrics[key] - baseline[key] for key in metrics}
            fold_accuracy = [
                fmean((after[keep] == labels[keep]).mean() - (before[keep] == labels[keep]).mean()
                      for before, after in zip(raw, predicted, strict=True))
                for keep in held_masks
            ]
            guardrails = all(
                differences[key] <= limit + 1e-12 if key == "background_fpr" else differences[key] >= limit - 1e-12
                for key, limit in plan["guardrails"].items()
            )
            eligible = (guardrails and differences["update_accuracy"] >= plan["accuracy_min_gain"]
                        and sum(delta > 0 for delta in fold_accuracy) >= plan["minimum_positive_folds"])
            candidates[name].append({"weight": weight, "bias": bias, "metrics": metrics, "deltas": differences,
                                     "fold_accuracy_deltas": fold_accuracy, "eligible": eligible})
        choices = candidates[name]
        baseline_choice = next(row for row in choices if row["weight"] == row["bias"] == 0)
        chosen[name] = {"guarded": max((row for row in choices if row["eligible"]), key=rank, default=baseline_choice),
                        "accuracy_only": max(choices, key=rank)}
    lead = max(chosen, key=lambda name: rank(chosen[name]["guarded"]))
    path = output / "fit.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **saved)
    write_once_json(output / "lock.json", {
        "plan_sha256": sha256_file(plan_path), "script_sha256": sha256_file(Path(__file__)),
        "threshold_crossfit_receipts": receipts, "fit_sha256": sha256_file(path), "fits": splits,
        "baseline": baseline, "candidates": candidates, "chosen": chosen, "fit_lead": lead,
        "selection_opened": False, "protected_final_opened": False,
    })
    print("fit lead:", lead, chosen[lead]["guarded"]["weight"], chosen[lead]["guarded"]["bias"], flush=True)


def locked_fit(plan_path, output):
    lock = json.loads((output / "lock.json").read_text())
    if (lock["plan_sha256"] != sha256_file(plan_path) or lock["script_sha256"] != sha256_file(Path(__file__))
            or lock["selection_opened"] is not False or lock["protected_final_opened"] is not False):
        raise ValueError("hard negative lock changed")
    checked_hash(output / "fit.npz", lock["fit_sha256"])
    for name, digest in lock["threshold_crossfit_receipts"].items():
        checked_hash(THRESHOLD_ROOT / name, digest)
    return lock


def replay(plan_path, output, plan, exp):
    lock = locked_fit(plan_path, output)
    threshold_path = THRESHOLD_ROOT / "report.json"
    checked_hash(threshold_path, plan["threshold_report_sha256"])
    source = json.loads(threshold_path.read_text())
    rows = exp.recordings("evaluation")
    labels = np.concatenate([row["labels"] for row in rows])
    ids = np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in rows])
    cuts = recording_cuts(rows)
    expected_baseline = THRESHOLD_ROOT / "predictions.npz"
    checked_hash(expected_baseline, source["predictions_sha256"])
    metrics, saved, policies = [], {"labels": labels, "recording": ids}, {"raw": (None, 0.0, 0.0)}
    for recipe, choices in lock["chosen"].items():
        for selector, choice in choices.items():
            rule = recipe, choice["weight"], choice["bias"]
            if selector == "guarded" or rule != policies[recipe]:
                key = recipe if selector == "guarded" else f"{recipe}_accuracy_only"
                policies[key] = rule
    with np.load(output / "fit.npz", allow_pickle=False) as models, np.load(expected_baseline, allow_pickle=False) as baseline:
        for backbone in exp.parent["backbones"]:
            features = embedding_features(exp, backbone, rows, plan["history_updates"])
            gaps = {name: features @ models[f"coef_{name}_{backbone}"][:-1] + models[f"coef_{name}_{backbone}"][-1]
                    for name in ("uniform", "hard_negative")}
            for seed in exp.parent["head_seeds"]:
                directory = exp.benchmark / "heads" / f"backbone_s{backbone}/tcn_s{seed}"
                path = directory / "report.json"
                checked_hash(path, source["training_report_sha256"][f"{backbone}/{seed}"])
                run = json.loads(path.read_text())
                checked_hash(directory / "scores.npz", run["artifacts"]["scores.npz"])
                with np.load(directory / "scores.npz", allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["labels"], labels)
                    logits = data["logits"].astype(np.float64)
                raw = baseline[f"raw_{backbone}_{seed}"]
                np.testing.assert_array_equal(logits.argmax(axis=1), raw)
                for name, (recipe, weight, bias) in policies.items():
                    prediction = decode(logits, gaps.get(recipe, 0.0), weight, bias, plan["class_id"])
                    key = f"{name}_{backbone}_{seed}"
                    saved[key] = prediction
                    metrics.append({"name": name, "backbone": backbone, "seed": seed, "key": key,
                                    **score(rows, np.split(prediction, cuts), exp.targets)})
    path = output / "predictions.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **saved)
    write_once_json(output / "report.json", {
        "plan_sha256": sha256_file(plan_path), "lock_sha256": sha256_file(output / "lock.json"),
        "predictions_sha256": sha256_file(path), "threshold_report_sha256": sha256_file(threshold_path),
        "selection_opened": False, "protected_final_opened": False, "policies": policies,
        "fit_lead": lock["fit_lead"], "target_classes": exp.targets, "updates": len(labels),
        "recordings": [r["recording"] for r in rows],
        "results": aggregate(metrics, lambda row: row["name"], lambda row: (row["backbone"], row["seed"]),
                             lambda _: "raw", exp.targets), "runs": metrics,
    })


def verify(output, exp):
    report = json.loads((output / "report.json").read_text())
    checked_hash(output / "lock.json", report["lock_sha256"])
    verify_bundle(output, [(row["key"], row) for row in report["runs"]], exp.recordings("evaluation"), exp.targets)
    print(f"Verified {len(report['runs'])} conditions and {3 * len(report['runs'])} recording scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "replay", "verify"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan, exp = read_context(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "lock":
        train_and_lock(args.plan, args.out, plan, exp)
    elif args.stage == "replay":
        replay(args.plan, args.out, plan, exp)
    else:
        verify(args.out, exp)


if __name__ == "__main__":
    main()
