#!/usr/bin/env python3
"""Check selected thresholds, replayed labels and paired metric summaries."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.special import softmax

from har.evidence import sha256_file, write_once_json
from har.online_decoding import decode_recording
from summarize_causal_benchmark import verify_pooled


METRICS = ("update_accuracy", "target_macro_f1", "global_macro_f1", "f1_at_50", "target_onset_at_1s", "background_fpr")
BACKGROUND = 13


def means(metrics):
    metrics = list(metrics)
    return {metric: fmean(row[metric] for row in metrics) for metric in METRICS}


def delta(first, second):
    return {metric: first[metric] - second[metric] for metric in METRICS}


def check_lock(lock, plan):
    source = lock["base_metrics"]
    for policy in lock["thresholds"]:
        base = source[policy["base"]]
        ranked = sorted(policy["grid"], key=lambda row: (-row["metrics"]["update_accuracy"], row["margin"]))
        assert sorted(row["margin"] for row in ranked) == plan["margin_grid"]
        assert policy["accuracy_only_margin"] == ranked[0]["margin"]
        passing = []
        for row in ranked:
            diff = delta(row["metrics"], base)
            assert diff == row["paired_deltas"]
            passed = (
                diff["background_fpr"] <= 1e-12
                and min(diff["target_macro_f1"], diff["global_macro_f1"], diff["f1_at_50"]) >= -0.010000000001
                and diff["target_onset_at_1s"] >= -0.020000000001
                and row["metrics"]["target_macro_f1"] >= source["raw"]["target_macro_f1"] - 1e-12
            )
            assert row["passes_guardrails"] == passed
            if row["margin"] > 0 and passed and diff["update_accuracy"] >= 0.001:
                passing.append(row["margin"])
        assert policy["margin"] == (passing[0] if passing else 0)
    assert lock["dominant_class"] == max(
        range(BACKGROUND), key=lock["fit_false_actions_per_class"].__getitem__
    )


def reference_predictions(logits, counts, ids, plan, lock):
    raw = logits.argmax(axis=1)
    prior = counts / counts.sum()
    probabilities = softmax(logits.astype(float), axis=1)
    prior_weights = prior ** plan["prior_strength"]
    full = decode_recording(
        probabilities, np.zeros(len(raw)), "prior_adjusted", {"strength": plan["prior_strength"]}, prior=prior
    )
    reranked = (probabilities[:, :BACKGROUND] / prior_weights[:BACKGROUND]).argmax(axis=1)
    labels = {"raw": raw, "full_prior": full, "action_prior": np.where(raw == BACKGROUND, raw, reranked)}
    for row in lock["thresholds"]:
        base, family = row["base"], row["family"]
        name = f"{base}_{family}"
        policies = {name: row["margin"]}
        if row["margin"] != row["accuracy_only_margin"]:
            policies[f"{name}_accuracy_only"] = row["accuracy_only_margin"]
        scores = probabilities if base == "raw" else probabilities / prior_weights
        for name, margin in policies.items():
            prediction = []
            for i, label in enumerate(labels[base]):
                prior_bg = i == 0 or ids[i] != ids[i - 1] or prediction[-1] == BACKGROUND
                targeted = (family == "global" or family == "entry" and prior_bg
                            or family == "dominant_class" and label == lock["dominant_class"])
                keep = scores[i, label] >= np.exp(margin) * scores[i, BACKGROUND]
                prediction.append(BACKGROUND if margin and targeted and not keep else label)
            labels[name] = np.asarray(prediction)
    return labels


def paired_means(samples, baselines, targets, truth, ids, potential):
    metric_means = means(row["metrics"] for row in samples)
    differences = [delta(row["metrics"], other["metrics"]) for row, other in zip(samples, baselines, strict=True)]
    subjects = samples[0]["by_subject"]
    recording_deltas = {}
    for name in np.unique(ids):
        keep = ids != name
        recording_deltas[name] = fmean(
            np.mean((potential[row["key"]] == truth)[keep]) - np.mean((potential[other["key"]] == truth)[keep])
            for row, other in zip(samples, baselines, strict=True)
        )
    matrix = np.sum([record["update_confusion"] for row in samples for record in row["per_recording"]], axis=0)
    actual_actions = matrix.sum(axis=1)
    predicted_actions = matrix.sum(axis=0)
    per_class = {
        str(c): {
            "f1": fmean(
                2 * per_run[c, c] / (per_run.sum(axis=0)[c] + per_run.sum(axis=1)[c])
                if per_run.sum(axis=0)[c] + per_run.sum(axis=1)[c] else 0
                for per_run in (np.sum([r["update_confusion"] for r in row["per_recording"]], axis=0) for row in samples)
            ),
            "background_calls": int(matrix[BACKGROUND, c]),
            "actual": int(actual_actions[c]),
            "predicted": int(predicted_actions[c]),
        } for c in [*targets, 10, BACKGROUND]
    }
    return {
        "means": metric_means,
        "paired_deltas": means(differences),
        "accuracy_gains": sum(row["update_accuracy"] > 0 for row in differences),
        "accuracy_losses": sum(row["update_accuracy"] < 0 for row in differences),
        "paired_by_subject": {
            subject: means(delta(row["by_subject"][subject], other["by_subject"][subject])
                           for row, other in zip(samples, baselines, strict=True))
            for subject in subjects
        },
        "paired_by_backbone": {
            str(backbone): means(diff for row, diff in zip(samples, differences, strict=True) if row["backbone"] == backbone)
            for backbone in sorted({row["backbone"] for row in samples})
        },
        "leave_one_recording_out_accuracy_delta": recording_deltas,
        "per_class": per_class,
        "truth_target_segments": samples[0]["metrics"]["target_segments"],
        "mean_confirmed_onsets_in_1s": fmean(
            sum(latency <= 1 for record in row["per_recording"] for latency in record["confirmed_onset_delays"])
            for row in samples
        ),
        "mean_segment_f1_at_50_counts": np.mean([np.sum([record["overlap_counts"]["50"] for record in row["per_recording"]], axis=0)
                                                 for row in samples], axis=0).tolist(),
        "exchange_against_own_base": {metric: fmean(row["exchange"][metric] for row in samples)
                                      for metric in samples[0]["exchange"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    lock_path = args.output / "lock.json"
    lock = json.loads(lock_path.read_text())
    check_lock(lock, plan)
    report_path = args.output / "report.json"
    report = json.loads(report_path.read_text())
    predictions_path = args.output / "predictions.npz"
    assert report["plan_sha256"] == sha256_file(args.plan)
    assert report["lock_sha256"] == sha256_file(lock_path)
    assert report["predictions_sha256"] == sha256_file(predictions_path)
    observed = Counter(row["name"] for row in report["runs"])
    assert all(count == 9 for count in observed.values())
    with np.load(predictions_path, allow_pickle=False) as data:
        truth, ids = data["labels"], data["recording"]
        candidates = {key: data[key] for key in data.files if key not in ("labels", "recording")}
    assert len(candidates) == len(report["runs"])
    heads = Path("outputs/causal_benchmark_20261125/heads")
    saves = {}
    for key, expected in report["training_report_sha256"].items():
        backbone, seed = (int(value) for value in key.split("/"))
        directory = heads / f"backbone_s{backbone}" / f"tcn_s{seed}"
        assert sha256_file(directory / "report.json") == expected
        training = json.loads((directory / "report.json").read_text())
        counts = np.asarray(training["fit_class_counts"]) + 1
        path = directory / "scores.npz"
        assert sha256_file(path) == training["artifacts"]["scores.npz"]
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["labels"], truth)
            for name, prediction in reference_predictions(data["logits"], counts, ids, plan, lock).items():
                candidate = f"{name}_{backbone}_{seed}"
                np.testing.assert_array_equal(candidates[candidate], prediction, err_msg=candidate)
                saves[candidate] = prediction
    assert set(saves) == set(candidates)
    rows = {(row["name"], row["backbone"], row["seed"]): row for row in report["runs"]}
    assert len(rows) == len(candidates)
    targets = report["target_classes"]
    own_bases = {"raw": "raw", "full_prior": "raw", "action_prior": "raw"}
    for policy in lock["thresholds"]:
        name = f"{policy['base']}_{policy['family']}"
        own_bases[name] = policy["base"]
        own_bases[f"{name}_accuracy_only"] = policy["base"]
    summary = {}
    for name in observed:
        samples = [row for row in rows.values() if row["name"] == name]
        baselines = [rows["raw", row["backbone"], row["seed"]] for row in samples]
        own_base = own_bases[name]
        own_deltas = [
            delta(row["metrics"], rows[own_base, row["backbone"], row["seed"]]["metrics"])
            for row in samples
        ]
        for row in samples:
            verify_pooled(row["metrics"], row["per_recording"], truth, candidates[row["key"]], targets)
        summary[name] = paired_means(samples, baselines, targets, truth, ids, candidates)
        summary[name].update({
            "baseline": "raw",
            "own_baseline": own_base,
            "paired_deltas_against_own_base": means(own_deltas),
        })
        assert summary[name]["means"] == {key: report["against_raw"][name]["means"][key] for key in METRICS}
        assert summary[name]["paired_deltas"] == {
            key: report["against_raw"][name]["paired_deltas"][key] for key in METRICS
        }
        assert own_base == report["against_own_base"][name]["baseline"]
        assert summary[name]["paired_deltas_against_own_base"] == {
            key: report["against_own_base"][name]["paired_deltas"][key] for key in METRICS
        }
    write_once_json(args.output / "verified_summary.json", {
        "report_sha256": sha256_file(report_path), "lock_sha256": sha256_file(lock_path),
        "verifier_sha256": sha256_file(Path(__file__)), "scope": plan["scope"],
        "recordings": report["recordings"], "updates": report["updates"],
        "verified_calibration_conditions": len(rows), "results": summary,
    })
    print(f"Verified fit locking, exact replay labels and paired summaries for {len(rows)} conditions.")


if __name__ == "__main__":
    main()
