#!/usr/bin/env python3
"""Verify saved predictions independently and collect paired comparison tables."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import (
    BACKGROUND,
    CLASS_COUNT,
    checked_hash,
    source_recordings,
)
from har.evidence import sha256_file, write_once_json

METRICS = (
    "target_macro_f1", "global_macro_f1", "update_accuracy", "f1_at_10",
    "f1_at_25", "f1_at_50", "edit", "background_fpr", "target_onset_recall",
    "target_onset_at_1s", "target_onset_p50_seconds",
)


def segments(timeline):
    changes = np.flatnonzero(np.diff(timeline)) + 1
    edges = np.r_[0, changes, len(timeline)]
    return [(int(timeline[start]), start, stop) for start, stop in zip(edges[:-1], edges[1:])
            if timeline[start] >= 0]


def segment_counts(truth, found, threshold):
    if not truth:
        return 0, len(found), 0
    truth_labels, left, right = np.asarray(truth, dtype=np.int64).T
    matched = set()
    for label, start, stop in found:
        overlap = np.maximum(0, np.minimum(stop, right) - np.maximum(start, left))
        union = np.maximum(stop, right) - np.minimum(start, left)
        scores = np.where(truth_labels == label, overlap / union, 0.0)
        candidate = int(scores.argmax())
        if scores[candidate] >= threshold and candidate not in matched:
            matched.add(candidate)
    return len(matched), len(found) - len(matched), len(truth) - len(matched)


def sequence_edit(truth, found):
    labels = [label for label, _, _ in found]
    previous = list(range(len(labels) + 1))
    for truth_label, _, _ in truth:
        current = [previous[0] + 1]
        for i, found_label in enumerate(labels, start=1):
            current.append(min(current[-1] + 1, previous[i] + 1, previous[i - 1] + (truth_label != found_label)))
        previous = current
    length = max(len(truth), len(found))
    return 100 * (1 - previous[-1] / length) if length else 100.0


def verify_recording(row, predictions, evidence, targets):
    truth, ends = row["truth"], row["ends"]
    np.testing.assert_equal(row["subject"], evidence["subject"])
    np.testing.assert_array_equal(
        confusion_matrix(row["labels"], predictions, labels=np.arange(CLASS_COUNT)),
        evidence["update_confusion"],
    )
    index = np.searchsorted(ends, np.arange(len(truth)), side="right") - 1
    labels = predictions[np.maximum(index, 0)]
    deployed = np.where((index < 0) | (labels == BACKGROUND), -1, labels)
    actual, found = segments(truth), segments(deployed)
    for overlap in (10, 25, 50):
        np.testing.assert_equal(segment_counts(actual, found, overlap / 100), tuple(evidence["overlap_counts"][str(overlap)]))
    np.testing.assert_allclose(sequence_edit(actual, found), evidence["edit"], rtol=0, atol=1e-12)
    np.testing.assert_equal((truth < 0).sum(), evidence["background_frames"])
    np.testing.assert_equal(np.count_nonzero((truth < 0) & (deployed >= 0)), evidence["background_false_positives"])
    target_segments = [(label, start, stop) for label, start, stop in actual if label in targets]
    expected_delays, unobservable = [], 0
    for label, start, stop in target_segments:
        allowed = (start <= ends) & (ends < stop)
        if allowed.sum() < 2:
            unobservable += 1
            continue
        correct = allowed & (predictions == label)
        first_hit = np.flatnonzero(correct[:-1] & correct[1:])
        if len(first_hit):
            expected_delays.append((ends[first_hit[0] + 1] - start) / row["fps"])
    np.testing.assert_equal(evidence["target_segments"], len(target_segments))
    np.testing.assert_equal(evidence["grid_unobservable_onsets"], unobservable)
    np.testing.assert_allclose(expected_delays, evidence["confirmed_onset_delays"], rtol=0, atol=1e-12)


def verify_pooled(metrics, rows, labels, predictions, targets):
    target = f1_score(labels, predictions, labels=targets, average="macro", zero_division=0)
    overall = f1_score(labels, predictions, labels=np.arange(CLASS_COUNT), average="macro", zero_division=0)
    np.testing.assert_allclose(target, metrics["target_macro_f1"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(overall, metrics["global_macro_f1"], rtol=0, atol=1e-12)
    np.testing.assert_allclose((labels == predictions).mean(), metrics["update_accuracy"], rtol=0, atol=1e-12)
    for overlap in (10, 25, 50):
        tp, fp, fn = np.sum([row["overlap_counts"][str(overlap)] for row in rows], axis=0)
        expected = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        np.testing.assert_allclose(expected, metrics[f"f1_at_{overlap}"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fmean(row["edit"] for row in rows), metrics["edit"], rtol=0, atol=1e-12)
    background = sum(row["background_frames"] for row in rows)
    false_positives = sum(row["background_false_positives"] for row in rows)
    np.testing.assert_equal(false_positives / background if background else None, metrics["background_fpr"])
    delays = [delay for row in rows for delay in row["confirmed_onset_delays"]]
    total = sum(row["target_segments"] for row in rows)
    np.testing.assert_equal(total, metrics["target_segments"])
    np.testing.assert_equal(sum(row["grid_unobservable_onsets"] for row in rows), metrics["grid_unobservable_onsets"])
    np.testing.assert_equal(len(delays) / total if total else None, metrics["target_onset_recall"])
    np.testing.assert_equal(sum(delay <= 1.0 for delay in delays) / total if total else None, metrics["target_onset_at_1s"])
    np.testing.assert_equal(float(np.median(delays)) if delays else None, metrics["target_onset_p50_seconds"])
    for class_id in targets:
        actual, predicted = labels == class_id, predictions == class_id
        row = metrics["per_target_class"][str(class_id)]
        np.testing.assert_equal(np.count_nonzero(actual), row["support"])
        np.testing.assert_equal(np.count_nonzero(predicted), row["predicted"])
        np.testing.assert_equal(np.count_nonzero(actual & predicted), row["correct"])
        np.testing.assert_allclose(f1_score(actual, predicted, zero_division=0), row["f1"], rtol=0, atol=1e-12)


def verify_bundle(directory, candidates, recordings, targets):
    report = json.loads((directory / "report.json").read_text())
    if report["protected_final_opened"] is not False:
        raise ValueError("benchmark report scope changed")
    archived = directory / "predictions.npz"
    checked_hash(archived, report["predictions_sha256"])
    with np.load(archived, allow_pickle=False) as values:
        labels = values["labels"]
        ids = values["recording"]
        np.testing.assert_array_equal(labels, np.concatenate([row["labels"] for row in recordings]))
        np.testing.assert_array_equal(ids, np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in recordings]))
        for key, evidence in candidates:
            predictions = values[key]
            per_recording = {row["recording"]: row for row in evidence["per_recording"]}
            if len(per_recording) != len(evidence["per_recording"]) or set(per_recording) != set(ids):
                raise ValueError(f"verification recording set changed: {key}")
            for row in recordings:
                verify_recording(row, predictions[ids == row["recording"]], per_recording[row["recording"]], targets)
            verify_pooled(evidence["metrics"], evidence["per_recording"], labels, predictions, targets)
            if set(evidence["by_subject"]) != {row["subject"] for row in recordings}:
                raise ValueError(f"verification subject set changed: {key}")
            for subject, subject_metrics in evidence["by_subject"].items():
                subject_mask = np.char.startswith(ids, subject)
                subject_rows = [row for row in per_recording.values() if row["subject"] == subject]
                verify_pooled(subject_metrics, subject_rows, labels[subject_mask], predictions[subject_mask], targets)


def cluster_delta(candidate, baseline, targets):
    """Matched leave-one-recording-out sensitivity, conditional on these people."""
    def metric(rows):
        matrix = np.sum([x["update_confusion"] for x in rows], axis=0)
        den = matrix.sum(0) + matrix.sum(1)
        values = np.divide(2 * matrix.diagonal(), den, out=np.zeros(CLASS_COUNT), where=den > 0)
        return float(np.mean(values[targets]))

    matched = zip(candidate["per_recording"], baseline["per_recording"], strict=True)
    pairs = list(matched)
    if any(c["recording"] != b["recording"] for c, b in pairs):
        raise ValueError("recording sensitivity requires identically ordered pairs")
    deltas = {}
    for excluded, _ in pairs:
        key = excluded["recording"]
        deltas[key] = metric([c for c, _ in pairs if c["recording"] != key]) - metric(
            [b for _, b in pairs if b["recording"] != key]
        )
    return deltas


def aggregate(rows, group, identity, baseline_for, targets):
    groups = defaultdict(list)
    for row in rows:
        groups[group(row)].append(row)
    available = {(group(row), identity(row)): row for row in rows}
    summary = {}
    for group_id, samples in groups.items():
        baseline = baseline_for(group_id)
        paired = [available[(baseline, identity(row))] for row in samples]
        seed_values = defaultdict(list)
        for row in samples:
            seed_values[row.get("backbone", row.get("seed"))].append(row["metrics"]["target_macro_f1"])
        seed_means = {str(seed): fmean(values) for seed, values in seed_values.items()}
        omission = defaultdict(list)
        for row, other in zip(samples, paired, strict=True):
            for recording, delta in cluster_delta(row, other, targets).items():
                omission[recording].append(delta)
        subjects = samples[0]["by_subject"]
        metric_means = {}
        for key in METRICS:
            values = [r["metrics"][key] for r in samples if r["metrics"][key] is not None]
            metric_means[key] = fmean(values) if values else None
        summary[group_id] = {
            "runs": len(samples), "baseline": baseline,
            "means": metric_means,
            "paired_deltas": {key: fmean(r["metrics"][key] - b["metrics"][key] for r, b in zip(samples, paired))
                              for key in METRICS if all(r["metrics"][key] is not None for r in samples + paired)},
            "by_subject": {s: fmean(r["by_subject"][s]["target_macro_f1"] for r in samples) for s in subjects},
            "paired_deltas_by_subject": {
                s: fmean(r["by_subject"][s]["target_macro_f1"] - b["by_subject"][s]["target_macro_f1"]
                         for r, b in zip(samples, paired)) for s in subjects
            },
            "paired_target_deltas": [r["metrics"]["target_macro_f1"] - b["metrics"]["target_macro_f1"]
                                     for r, b in zip(samples, paired)],
            "target_f1_by_backbone_or_seed": seed_means,
            "target_f1_backbone_or_seed_population_sd": pstdev(seed_means.values()),
            "leave_one_recording_out_paired_target_delta": {name: fmean(values) for name, values in omission.items()},
            "target_class_f1": {str(c): fmean(r["metrics"]["per_target_class"][str(c)]["f1"] for r in samples)
                                for c in targets},
        }
    return summary


def require_grid(observed, expected, lane):
    actual = list(observed)
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError(f"{lane} is missing registered results or contains duplicates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("temporal", "endpoint", "temporal-plan", "decoder-plan", "endpoint-plan",
                   "latency", "manifest", "streams", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    temporal_path = args.temporal / "report.json"
    endpoint_path = args.endpoint / "report.json"
    temporal = json.loads(temporal_path.read_text())
    endpoint = json.loads(endpoint_path.read_text())
    checked_hash(args.temporal_plan, temporal["plan_sha256"])
    checked_hash(args.temporal_plan, endpoint["temporal_plan_sha256"])
    checked_hash(args.decoder_plan, temporal["decoder_plan_sha256"])
    checked_hash(args.endpoint_plan, endpoint["plan_sha256"])
    temporal_plan = json.loads(args.temporal_plan.read_text())
    endpoint_plan = json.loads(args.endpoint_plan.read_text())
    latency = json.loads(args.latency.read_text())
    checked_hash(args.temporal_plan, latency["plan_sha256"])
    checked_hash(args.manifest, temporal["manifest_sha256"])
    checked_hash(args.manifest, endpoint["manifest_sha256"])
    manifest = json.loads(args.manifest.read_text())
    validate_recordings(manifest)
    recordings = [r for r in source_recordings(manifest, args.streams) if r["role"] == "evaluation"]
    targets = temporal["target_classes"]
    if targets != temporal_plan["target_classes"] or targets != endpoint["target_classes"]:
        raise ValueError("benchmark target taxonomy changed")
    if endpoint["payload_receipt_sha256"] != temporal_plan["payload_receipt_sha256"]:
        raise ValueError("endpoint evaluation payload changed")
    decoder, heads, endpoints = temporal["decoder_replay"]["runs"], temporal["refitted_heads"]["runs"], endpoint["runs"]
    fitted = temporal["refitted_heads"]["fitted_models"]
    backbone_seeds = temporal_plan["backbones"]
    head_seeds = temporal_plan["head_seeds"]
    conditions = [c["name"] for c in temporal_plan["conditions"]]
    require_grid(((r["method"], r["backbone"]) for r in decoder),
                 itertools.product(temporal_plan["decoder_candidates"] + ["delayed_boundary"], backbone_seeds), "decoder replay")
    require_grid(((r["name"], r["backbone"], r["seed"]) for r in fitted),
                 itertools.product(conditions, backbone_seeds, head_seeds), "temporal fits")
    require_grid(((r["name"], r["backbone"], r["seed"], r["method"]) for r in heads),
                 itertools.product(conditions, backbone_seeds, head_seeds, ("historical", "argmax")), "temporal scores")
    require_grid(((r["name"], r["seed"]) for r in endpoints),
                 itertools.product([*endpoint_plan["conditions"], "frozen_endpoint"], endpoint_plan["seeds"]), "endpoint scores")
    require_grid(((r["name"], r["backbone"]) for r in latency["results"]),
                 itertools.product(conditions, backbone_seeds), "latency")
    fitted_hashes = {(r["name"], r["backbone"], r["seed"]): r["checkpoint_sha256"] for r in fitted}
    if any(r["head_seed"] != head_seeds[0] or r["checkpoint_sha256"] != fitted_hashes[(r["name"], r["backbone"], r["head_seed"])]
           for r in latency["results"]):
        raise ValueError("latency checkpoint provenance changed")
    verify_bundle(args.temporal,
                  [(f"{r['method']}_{r['backbone']}", r) for r in decoder]
                  + [(f"{r['name']}_{r['method']}_{r['backbone']}_{r['seed']}", r) for r in heads],
                  recordings, targets)
    verify_bundle(args.endpoint, [(f"{r['name']}_{r['seed']}_labels", r) for r in endpoints],
                  recordings, targets)

    trained_endpoints = [r for r in endpoints if r["name"] != "frozen_endpoint"]
    historical = [r for r in endpoints if r["name"] == "frozen_endpoint"]
    paired_appearance = [r for r in heads if r["name"] in ("tcn_appearance", "tcn_delayed_appearance")]
    summary = {
        "schema": "har_benchmark_summary_v1",
        "source_report_sha256": {
            "temporal": sha256_file(temporal_path), "endpoint": sha256_file(endpoint_path),
            "latency": sha256_file(args.latency),
        },
        "verification": {
            "conditions": len(decoder) + len(heads) + len(endpoints),
            "recording_metric_rows": (len(decoder) + len(heads) + len(endpoints)) * len(recordings),
            "metrics": "scikit-learn confusion and F1, independent frame segment matching and onset reconstruction",
        },
        "counts": {
            "fit_heads": len(temporal["refitted_heads"]["fitted_models"]),
            "fit_endpoints": sum(r["training_seconds"] is not None for r in endpoints),
            "calibration_updates": sum(len(r["labels"]) for r in recordings),
            "target_class_support": {str(c): sum(int((r["labels"] == c).sum()) for r in recordings) for c in targets},
        },
        "training_seconds": {
            "heads_sum_of_fit_durations": sum(r["elapsed_seconds"] for r in temporal["refitted_heads"]["fitted_models"]),
            "endpoint_sum_of_epoch_durations": sum(r["training_seconds"] or 0 for r in endpoints),
        },
        "decoder": aggregate(decoder, lambda r: r["method"], lambda r: r["backbone"], lambda _: "argmax", targets),
        "heads": aggregate(heads, lambda r: f"{r['name']}/{r['method']}", lambda r: (r["backbone"], r["seed"]),
                           lambda key: "tcn/" + key.split("/")[1], targets),
        "endpoints": aggregate(trained_endpoints, lambda r: r["name"], lambda r: r["seed"], lambda _: "joint", targets),
        "historical_endpoint_context": {str(r["seed"]): r["metrics"] for r in historical},
        "appearance_alignment": aggregate(paired_appearance, lambda r: f"{r['name']}/{r['method']}",
                                          lambda r: (r["backbone"], r["seed"]),
                                          lambda key: "tcn_delayed_appearance/" + key.split("/")[1], targets),
        "latency": latency,
        "protected_final_opened": False,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_once_json(args.out / "summary.json", summary)
    with (args.out / "metrics.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "condition", "backbone", "seed", "decoder", *METRICS])
        for lane, rows in (("decoder", decoder), ("temporal_head", heads), ("endpoint", endpoints)):
            for row in rows:
                writer.writerow([lane, row.get("name", row.get("method")), row.get("backbone"), row.get("seed"),
                                 row.get("method"), *[row["metrics"][key] for key in METRICS]])
    print(f"independently verified {summary['verification']['conditions']} prediction conditions")


if __name__ == "__main__":
    main()
