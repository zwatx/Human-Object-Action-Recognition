#!/usr/bin/env python3
"""Explain errors in fixed, saved causal InHARD development predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from io import StringIO
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.special import softmax

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import BACKGROUND, CLASS_COUNT, confusion, score, source_recordings
from har.evidence import sha256_file, validate_artifact_records, write_once_json
from summarize_causal_benchmark import verify_pooled, verify_recording

ROOT = Path(__file__).resolve().parents[1]
STREAMS = Path("data/processed_xsubject_phase16/streams")
SCHEMA = "har_causal_error_mechanisms_v1"


def read_json(path):
    return json.loads(path.read_text())


def require_match(receipt, expected, source):
    for key, value in expected.items():
        if receipt.get(key) != value or (value is False and receipt[key] is not False):
            raise ValueError(f"{source} disagrees with frozen evidence on {key}")


def bind_artifacts(root, records):
    return dict(zip(records, validate_artifact_records(root, list(records.values())), strict=True))


def load_evidence(root, plan):
    require_match(plan, {"schema": SCHEMA, "class_count": CLASS_COUNT, "background_class": BACKGROUND,
                         "target_classes": [2, 3, 8, 9], "assembly_class": 10, "stride_frames": 15}, "plan")
    sources = plan["sources"]
    paths = bind_artifacts(root, sources)
    metadata = {key: read_json(path) for key, path in paths.items() if path.suffix == ".json"}
    parent, threshold_plan, payload, manifest, classes, embeddings, temporal, threshold, ensemble = (
        metadata[key] for key in ("temporal_plan", "threshold_plan", "payload_receipt", "manifest",
                                  "classes", "embedding_receipt", "temporal_report", "threshold_report",
                                  "ensemble_receipt")
    )
    hashes = {key: row["sha256"] for key, row in sources.items()}
    require_match(parent, {"payload_receipt_sha256": hashes["payload_receipt"],
                           "target_classes": plan["target_classes"]}, "temporal plan")
    require_match(payload, {"protected_final_opened": False}, "payload")
    require_match(payload["files"], {"reference/manifest.json": hashes["manifest"],
                                     "classes.json": hashes["classes"]}, "payload files")
    require_match(manifest, {"class_count": CLASS_COUNT, "background_id": BACKGROUND}, "manifest")
    require_match(manifest["provenance"], {"protected_final_arrays_opened": False,
                                          "protected_final_media_opened": False}, "manifest provenance")
    validate_recordings(manifest)
    rows = [row for row in manifest["recordings"] if row["role"] == "evaluation"]
    names = [row["recording"] for row in rows]
    streams = manifest["provenance"]["source_receipts"]
    expected_counts = {row["recording"]: row["stop"] - row["start"] for row in rows}
    require_match(plan, {"update_counts": expected_counts, "streams": {
        name: {"path": str(STREAMS / f"{name}.npz"), "sha256": streams[name]["stream_sha256"]}
        for name in names
    }}, "stream allowlist")
    # Confinement and hashes are checked before source_recordings opens any stream.
    bind_artifacts(root, plan["streams"])

    common = {"manifest_sha256": hashes["manifest"], "embedding_receipt_sha256": hashes["embedding_receipt"],
              "target_classes": plan["target_classes"], "protected_final_opened": False}
    require_match(embeddings, {"plan_sha256": hashes["temporal_plan"],
                               "payload_receipt_sha256": hashes["payload_receipt"],
                               "protected_final_opened": False}, "embedding receipt")
    require_match(temporal, {**common, "plan_sha256": hashes["temporal_plan"],
                            "predictions_sha256": hashes["temporal_predictions"]}, "temporal report")
    require_match(temporal["stream_sha256"], {key: streams[key]["stream_sha256"] for key in names},
                  "temporal stream receipts")
    require_match(threshold_plan, {"parent_plan_sha256": hashes["temporal_plan"],
                                   "embedding_receipt_sha256": hashes["embedding_receipt"],
                                   "temporal_report_sha256": hashes["temporal_report"]}, "threshold plan")
    require_match(threshold, {**common, "plan_sha256": hashes["threshold_plan"],
                              "selection_opened": False, "recordings": names,
                              "updates": sum(expected_counts.values()),
                              "temporal_report_sha256": hashes["temporal_report"]}, "threshold report")
    require_match(ensemble, {"selection_opened": False, "protected_final_opened": False,
                             "threshold_report_sha256": hashes["threshold_report"],
                             "predictions_sha256": hashes["ensemble_predictions"]}, "ensemble receipt")
    if [row["id"] for row in classes] != list(range(CLASS_COUNT)) or classes[10]["label"] != "Assemble system":
        raise ValueError("class map changed")
    recordings = source_recordings(
        {"recordings": rows, "provenance": {"source_receipts": {key: streams[key] for key in names}}},
        root / STREAMS,
    )
    for row in recordings:
        if not np.all(np.diff(row["ends"]) == plan["stride_frames"]):
            raise ValueError(f"irregular update grid for {row['recording']}")
    labels = np.concatenate([row["labels"] for row in recordings])
    ids = np.repeat(names, list(expected_counts.values()))
    with np.load(paths["temporal_predictions"], allow_pickle=False) as saved:
        check_archive_alignment(saved, labels, ids, "")
        posteriors = load_heads(root, plan, parent, embeddings, temporal, threshold, recordings, labels, saved)
    return classes, recordings, labels, ids, posteriors, paths["ensemble_predictions"], ensemble


def load_heads(root, plan, parent, embeddings, temporal, threshold, recordings, labels, saved):
    fits = {(row["name"], row["backbone"], row["seed"]): row
            for row in temporal["refitted_heads"]["fitted_models"]}
    argmax_reports = {(row["name"], row["backbone"], row["seed"]): row
                      for row in temporal["refitted_heads"]["runs"] if row["method"] == "argmax"}
    conditions = {row["name"]: row for row in parent["conditions"]}
    names = [row["recording"] for row in recordings]
    cuts = np.cumsum([len(row["labels"]) for row in recordings])[:-1]
    posteriors = {}
    for key, head in plan["heads"].items():
        condition, backbone, seed = identity = head["condition"], head["backbone"], head["seed"]
        report_hash = head["report"]["sha256"]
        require_match(fits[identity], {"training_report_sha256": report_hash}, key)
        if condition == "tcn":
            require_match(threshold["training_report_sha256"], {f"{backbone}/{seed}": report_hash}, key)
        paths = bind_artifacts(root, {name: head[name] for name in ("report", "scores")})
        report = read_json(paths["report"])
        require_match(report, {"calibration_recordings": names, "memory_updates": head["memory_updates"]}, key)
        require_match(report["contract"], {
            "plan_sha256": temporal["plan_sha256"], "manifest_sha256": temporal["manifest_sha256"],
            "protected_final_opened": False, "backbone": backbone, "seed": seed,
            "condition": conditions[condition], "embedding_sha256": embeddings["embedding_sha256"][f"embeddings_s{backbone}.npy"]
        }, key)
        require_match(report["artifacts"], {"scores.npz": head["scores"]["sha256"]}, key)
        with np.load(paths["scores"], allow_pickle=False) as inputs:
            np.testing.assert_array_equal(inputs["labels"], labels, err_msg=f"head truth drift: {key}")
            logits = inputs["logits"]
        if logits.shape != (len(labels), CLASS_COUNT) or not np.isfinite(logits).all():
            raise ValueError(f"invalid saved logits for {key}")
        posteriors[key] = probabilities = softmax(logits.astype(np.float64), axis=1)
        prediction = probabilities.argmax(axis=1)
        np.testing.assert_array_equal(saved[f"{condition}_argmax_{backbone}_{seed}"], prediction, err_msg=key)
        metrics = argmax_reports[identity]
        for row, predictions, evidence in zip(recordings, np.split(prediction, cuts), metrics["per_recording"], strict=True):
            verify_recording(row, predictions, evidence, plan["target_classes"])
        verify_pooled(metrics["metrics"], metrics["per_recording"], labels, prediction, plan["target_classes"])
    return posteriors


def check_archive_alignment(saved, labels, ids, prefix):
    np.testing.assert_array_equal(saved[f"{prefix}labels"], labels, err_msg="archive label alignment")
    np.testing.assert_array_equal(saved[f"{prefix}recording"], ids, err_msg="archive recording alignment")


def check_ensemble_metrics(plan, models, receipt):
    for key, model in plan["models"].items():
        if "saved_case" in model:
            archive = receipt["calibration"][model["saved_case"]][model["policy"]]
            for name, value in archive["metrics"].items():
                np.testing.assert_allclose(models[key][name], value, rtol=0, atol=1e-12, err_msg=f"{key}/{name}")
            for subject, value in archive["by_subject_accuracy"].items():
                np.testing.assert_allclose(
                    models[key]["by_subject"][subject]["update_accuracy"], value, rtol=0, atol=1e-12,
                    err_msg=f"{key}/{subject}",
                )


def tally_votes(members):
    return (members[:, :, None] == np.arange(CLASS_COUNT)).sum(axis=0)


def fixed_predictions(plan, posteriors, ensemble_archive, receipt, labels, ids):
    members = {key: matrix.argmax(axis=1) for key, matrix in posteriors.items()}
    predictions = {key: members[key] for key in plan["heads"] if plan["heads"][key]["condition"] == "tcn"}
    aggregate = {}
    with np.load(ensemble_archive, allow_pickle=False) as saved:
        check_archive_alignment(saved, labels, ids, "calibration_")
        for key, model in plan["models"].items():
            votes = np.stack([members[head] for head in model["heads"]])
            probabilities = np.mean([posteriors[head] for head in model["heads"]], axis=0)
            prediction = (probabilities if model["policy"] == "mean_probability" else tally_votes(votes)).argmax(axis=1)
            if "saved_case" in model:
                policy, case = model["policy"], model["saved_case"]
                np.testing.assert_array_equal(saved[f"calibration_{case}_single_member_mean"], votes, err_msg=case)
                np.testing.assert_array_equal(saved[f"calibration_{case}_{policy}"], prediction[None, :], err_msg=key)
                require_match(receipt["calibration"][case][policy],
                              {"correct": [int((prediction == labels).sum())]}, key)
            aggregate[key] = probabilities
            predictions[key] = prediction
    return predictions, aggregate


def interval_bins(values, edges):
    return np.searchsorted(edges, values, side="right") - 1


def recording_context(row, window, memories, boundary_edges):
    """Compute retrospective grouping on one recording's exact frame timeline."""
    truth = np.where(row["truth"] < 0, BACKGROUND, row["truth"])
    ends = row["ends"]
    boundaries = np.flatnonzero(truth[1:] != truth[:-1]) + 1
    after = np.searchsorted(boundaries, ends, side="right")
    previous = np.r_[-np.inf, boundaries][after]
    upcoming = np.r_[boundaries, np.inf][after]
    since, until = (ends - previous) / row["fps"], (upcoming - ends) / row["fps"]
    context = {
        "nearest_boundary": interval_bins(np.minimum(since, until), boundary_edges),
        "since_boundary": interval_bins(since, boundary_edges),
        "until_boundary": interval_bins(until, boundary_edges),
    }
    for name, history in memories.items():
        indices = np.arange(len(ends))
        starts = np.maximum(0, ends[np.maximum(0, indices - history)] - window + 1)
        before = np.searchsorted(boundaries, starts, side="right")
        # A new label exactly at the first frame does not mix the included frames.
        context[name] = np.where(after > before, "mixed", "homogeneous")
        context[f"{name}_history"] = np.where(indices >= history, "full", "startup")
    return context


def unit_masks(recordings, ids):
    result = {"pooled": np.ones(len(ids), dtype=bool)}
    for row in recordings:
        name = row["recording"]
        result[f"recording:{name}"] = ids == name
        result[f"omit_recording:{name}"] = ids != name
    for subject in dict.fromkeys(row["subject"] for row in recordings):
        names = [row["recording"] for row in recordings if row["subject"] == subject]
        result[f"subject:{subject}"] = np.isin(ids, names)
    return result


def class_masks(labels, plan):
    return {
        "all": np.ones(len(labels), dtype=bool),
        "background": labels == plan["background_class"],
        "assembly": labels == plan["assembly_class"],
        "targets": np.isin(labels, plan["target_classes"]),
        "other_action": ~np.isin(labels, [plan["background_class"], plan["assembly_class"], *plan["target_classes"]]),
    }


def rate(numerator, denominator, minimum):
    return numerator / denominator if denominator >= minimum else None


def exchange(candidate_correct, baseline_correct):
    gain = int(np.count_nonzero(candidate_correct & ~baseline_correct))
    loss = int(np.count_nonzero(~candidate_correct & baseline_correct))
    return {"gains": gain, "losses": loss, "net": gain - loss,
            "both_correct": int(np.count_nonzero(candidate_correct & baseline_correct)),
            "both_wrong": int(np.count_nonzero(~candidate_correct & ~baseline_correct))}


def oracle_breakdown(correct_member_count, candidate_correct):
    return exchange(correct_member_count > 0, candidate_correct)


def pair_diversity(heads, predictions, truth, masks):
    pairs = []
    for left, right in itertools.combinations(heads, 2):
        first, second = predictions[left], predictions[right]
        same = heads[left]["backbone"] == heads[right]["backbone"]
        for unit, keep in masks.items():
            wrong1, wrong2 = (first != truth)[keep], (second != truth)[keep]
            n = int(keep.sum())
            a, b, both = int(wrong1.sum()), int(wrong2.sum()), int((wrong1 & wrong2).sum())
            denominator = (a * (n - a) * b * (n - b)) ** 0.5
            pairs.append({
                "unit": unit, "head_a": left, "head_b": right, "shares_backbone": same, "updates": n,
                "disagree": int(np.count_nonzero((first != second)[keep])),
                "first_wrong": a, "second_wrong": b, "both_wrong": both,
                "error_phi": (n * both - a * b) / denominator if denominator else None,
            })
    return pairs


def summarize(plan, classes, recordings, labels, ids, predictions, aggregate, member_posteriors):
    targets = plan["target_classes"]
    minimum = plan["min_denominator_for_interpretation"]
    masks, groups = unit_masks(recordings, ids), class_masks(labels, plan)
    cuts = np.cumsum([len(row["labels"]) for row in recordings])[:-1]
    candidate = plan["pairwise_candidate"]
    heads = plan["models"][candidate]["heads"]
    long_heads = {key: plan["heads"][key] for key in heads}
    member_labels = np.stack([predictions[key] for key in heads])
    member_correct = member_labels == labels
    member_correct_count = member_correct.sum(axis=0)
    votes = tally_votes(member_labels)
    distinct = (votes > 0).sum(axis=1)
    correct = {key: values == labels for key, values in predictions.items()}
    metrics, per_class, exchanges, oracle = {}, [], [], []
    for name, values in predictions.items():
        scored = score(recordings, np.split(values, cuts), targets)
        metrics[name] = {**scored["metrics"], "by_subject": scored["by_subject"],
                         "correct": int(correct[name].sum()), "updates": len(values),
                         "recording_accuracy": {
                             row["recording"]: int(correct[name][masks[f"recording:{row['recording']}"]].sum()) / len(row["labels"])
                             for row in recordings
                         }}
        for unit, mask in masks.items():
            matrix = confusion(labels[mask], values[mask])
            compute_class_rows(per_class, name, unit, classes, matrix, minimum)
            if not unit.startswith("omit_"):
                metrics[name].setdefault("confusion", {})[unit] = matrix.tolist()

    for unit, mask in masks.items():
        for group, class_mask in groups.items():
            keep = mask & class_mask
            n = int(keep.sum())
            for key in plan["paired_baselines"]:
                pair = exchange(correct[candidate][keep], correct[key][keep])
                exchanges.append({"unit": unit, "truth_group": group, "baseline": key,
                                  "updates": n, **pair, "accuracy_delta": rate(pair["net"], n, minimum)})
            counts = member_correct_count[keep]
            accounting = oracle_breakdown(counts, correct[candidate][keep])
            oracle.append({
                "unit": unit, "truth_group": group, "updates": n,
                "member_correct_count_histogram": np.bincount(counts, minlength=len(heads) + 1).tolist(),
                "any_member_correct": accounting["gains"] + accounting["both_correct"],
                "mean_wrong_any_member_correct": accounting["gains"],
                "mean_correct_no_member_correct": accounting["losses"],
                "mean_correct_any_member_correct": accounting["both_correct"],
                "mean_wrong_no_member_correct": accounting["both_wrong"],
            })
    for name, model in plan["models"].items():
        metrics[name]["matched_member_mean_accuracy"] = fmean(
            float((labels == member_posteriors[key].argmax(axis=1)).mean()) for key in model["heads"]
        )

    context_rows = [recording_context(row, plan["window_frames"], plan["context_memory_updates"],
                                      plan["boundary_bins_seconds"]) for row in recordings]
    contexts = {name: np.concatenate([row[name] for row in context_rows]) for name in context_rows[0]}
    confidence = aggregate[candidate].max(axis=1)
    contexts["confidence"] = interval_bins(confidence, plan["confidence_bins"])
    contexts["distinct_member_labels"] = distinct
    strata = summarize_strata(contexts, masks, groups, correct, aggregate[candidate], labels,
                              predictions[candidate], member_correct_count, plan)
    headline = {
        "recordings": [{"recording": row["recording"], "subject": row["subject"], "updates": len(row["labels"]),
                        "fps": row["fps"]} for row in recordings],
        "updates": len(labels), "models": metrics, "oracle": oracle,
        "oracle_scope": (
            "Truth-aware ceiling for picking a member label on each saved update. "
            "Probability pooling can predict a label no member chose. "
            "The ceiling is neither an achievable accuracy estimate nor a generalization bound."
        ),
    }
    return headline, {
        "per_class.csv": per_class, "paired_exchanges.csv": exchanges, "strata.csv": strata,
        "pair_diversity.csv": pair_diversity(long_heads, predictions, labels, masks),
    }


def compute_class_rows(rows, model, unit, classes, matrix, minimum):
    for class_id, item in enumerate(classes):
        support = int(matrix[class_id].sum())
        predicted = int(matrix[:, class_id].sum())
        correct = int(matrix[class_id, class_id])
        rows.append({
            "model": model, "unit": unit, "class_id": class_id, "class_name": item["label"],
            "support": support, "predicted": predicted, "correct": correct,
            "recall": rate(correct, support, minimum), "precision": rate(correct, predicted, minimum),
            "f1": rate(2 * correct, support + predicted, minimum),
            "false_predictions_on_background": int(matrix[BACKGROUND, class_id]) if class_id != BACKGROUND else 0,
            "misses_to_background": int(matrix[class_id, BACKGROUND]) if class_id != BACKGROUND else 0,
        })


def summarize_strata(contexts, masks, groups, correct, posterior, labels, prediction, count, plan):
    candidate = plan["pairwise_candidate"]
    reference = plan["reference_head"]
    focus = (candidate, reference, "long_nine_vote", "short_nine_mean")
    minimum = plan["min_denominator_for_interpretation"]
    top_two = np.argsort(-posterior, axis=1, kind="stable")[:, :2]
    covered = (top_two == labels[:, None]).any(axis=1)
    rows = []
    for axis, values in contexts.items():
        bins = np.unique(values)
        for unit, mask in masks.items():
            for group, truth_mask in groups.items():
                for bucket in bins:
                    keep = mask & truth_mask & (values == bucket)
                    n = int(keep.sum())
                    if n == 0:
                        continue
                    results = {key: int(correct[key][keep].sum()) for key in focus}
                    rows.append({
                        "grouping": axis, "bin": bucket.item(), "unit": unit, "truth_group": group, "updates": n,
                        **{f"{key}_correct": value for key, value in results.items()},
                        **{f"{key}_accuracy": rate(value, n, minimum) for key, value in results.items()},
                        "mean_top_two_contains_truth": int(covered[keep].sum()),
                        "any_member_correct": int((count[keep] > 0).sum()),
                        "mean_wrong_any_member_correct": int(((count > 0) & ~correct[candidate])[keep].sum()),
                        "assembly_predicted": int((prediction[keep] == plan["assembly_class"]).sum()),
                        "background_predicted": int((prediction[keep] == BACKGROUND).sum()),
                        **exchange(correct[candidate][keep], correct[reference][keep]),
                    })
    return rows


def csv_bytes(rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Recompute existing output and check byte-identical evidence.")
    args = parser.parse_args()
    plan_hash = sha256_file(args.plan)
    plan = read_json(args.plan)
    classes, recordings, labels, ids, posteriors, archive, receipt = load_evidence(ROOT, plan)
    predictions, aggregate = fixed_predictions(plan, posteriors, archive, receipt, labels, ids)
    summary, tables = summarize(plan, classes, recordings, labels, ids, predictions, aggregate, posteriors)
    check_ensemble_metrics(plan, summary["models"], receipt)
    contents = {filename: csv_bytes(rows) for filename, rows in tables.items()}
    summary.update({
        "schema": SCHEMA, "scope": plan["scope"], "plan_sha256": plan_hash,
        "script_sha256": sha256_file(Path(__file__)),
        "scorer_sha256": sha256_file(Path(__file__).with_name("evaluate_causal_benchmark.py")),
        "verifier_sha256": sha256_file(Path(__file__).with_name("summarize_causal_benchmark.py")),
        "sources": plan["sources"], "heads": plan["heads"], "streams": plan["streams"],
        "class_map": classes, "target_classes": plan["target_classes"],
        "selection_opened": False, "protected_final_opened": False,
        "csv_sha256": {filename: hashlib.sha256(data).hexdigest() for filename, data in contents.items()},
    })
    if args.verify:
        np.testing.assert_equal(read_json(args.out / "report.json"), summary)
        for filename, data in contents.items():
            if (args.out / filename).read_bytes() != data:
                raise ValueError(f"diagnostic output differs from recomputation: {filename}")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for filename, data in contents.items():
            (args.out / filename).write_bytes(data)
        write_once_json(args.out / "report.json", summary)
    print(f"{'Verified' if args.verify else 'Wrote'} diagnostics for {len(labels)} updates, "
          f"{len(recordings)} recordings, and {len(predictions)} fixed predictors.")


if __name__ == "__main__":
    main()
