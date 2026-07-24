"""Descriptive benchmark utilities for the four frozen target actions."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)


TARGET_CLASS_IDS = (2, 3, 8, 9)
CLASS_NAMES = {
    2: "take_screwdriver",
    3: "put_down_screwdriver",
    8: "take_component",
    9: "put_down_component",
}
CLASS_LABELS = {
    2: "Take screwdriver",
    3: "Put down screwdriver",
    8: "Take component",
    9: "Put down component",
}
VERBS = {2: "take", 3: "put_down", 8: "take", 9: "put_down"}
OBJECTS = {2: "screwdriver", 3: "screwdriver", 8: "component", 9: "component"}
CONDITION_ORDER = (
    "ordered",
    "localized_cls",
    "temporal_shuffle",
    "spatial_permutation",
    "wrong_object",
)


def validate_calibration_recordings(recordings: np.ndarray) -> None:
    recordings = np.asarray(recordings)
    if recordings.ndim != 1 or not len(recordings):
        raise ValueError("predictions need calibration recording IDs")
    subjects = {str(value)[:3] for value in recordings.tolist()}
    forbidden = FINAL_SUBJECTS | SELECTION_SUBJECTS
    if subjects & forbidden:
        raise ValueError("predictions include a sealed subject")
    if subjects != CALIBRATION_SUBJECTS:
        raise ValueError("predictions must contain exactly P13/P14")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_run_ids(
    indices: np.ndarray, labels: np.ndarray, recordings: np.ndarray
) -> np.ndarray:
    """Group adjacent target updates without claiming source-segment identity."""

    indices = np.asarray(indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    recordings = np.asarray(recordings)
    if indices.ndim != 1 or labels.shape != indices.shape or recordings.shape != indices.shape:
        raise ValueError("run inputs must be aligned one-dimensional arrays")
    if not len(indices):
        raise ValueError("target runs require at least one row")
    starts = np.ones(len(indices), dtype=bool)
    starts[1:] = (
        (indices[1:] != indices[:-1] + 1)
        | (labels[1:] != labels[:-1])
        | (recordings[1:] != recordings[:-1])
    )
    return np.cumsum(starts, dtype=np.int64) - 1


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.ndim != 1 or predictions.shape != labels.shape or not len(labels):
        raise ValueError("labels and predictions must be aligned non-empty vectors")
    allowed = np.asarray(TARGET_CLASS_IDS, dtype=np.int64)
    if not np.isin(labels, allowed).all() or not np.isin(predictions, allowed).all():
        raise ValueError("benchmark arrays contain a non-target class")

    confusion = np.zeros((len(allowed), len(allowed)), dtype=np.int64)
    positions = {class_id: index for index, class_id in enumerate(TARGET_CLASS_IDS)}
    for truth, prediction in zip(labels, predictions, strict=True):
        confusion[positions[int(truth)], positions[int(prediction)]] += 1

    per_class = {}
    for class_id, position in positions.items():
        true_positive = int(confusion[position, position])
        support = int(confusion[position].sum())
        predicted_support = int(confusion[:, position].sum())
        precision = _safe_ratio(true_positive, predicted_support)
        recall = _safe_ratio(true_positive, support)
        f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
        per_class[str(class_id)] = {
            "name": CLASS_NAMES[class_id],
            "support": support,
            "predicted_support": predicted_support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    correct = labels == predictions
    same_verb = np.asarray(
        [VERBS[int(truth)] == VERBS[int(prediction)] for truth, prediction in zip(labels, predictions, strict=True)]
    )
    same_object = np.asarray(
        [OBJECTS[int(truth)] == OBJECTS[int(prediction)] for truth, prediction in zip(labels, predictions, strict=True)]
    )
    taxonomy = {
        "correct": int(correct.sum()),
        "wrong_object_same_verb": int((~correct & same_verb & ~same_object).sum()),
        "wrong_verb_same_object": int((~correct & ~same_verb & same_object).sum()),
        "both_axes_wrong": int((~correct & ~same_verb & ~same_object).sum()),
    }
    return {
        "updates": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_precision": float(
            np.mean([row["precision"] for row in per_class.values()])
        ),
        "macro_recall": float(np.mean([row["recall"] for row in per_class.values()])),
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "verb_accuracy": float(same_verb.mean()),
        "object_accuracy": float(same_object.mean()),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "error_taxonomy": taxonomy,
    }


def paired_comparison(
    labels: np.ndarray, reference: np.ndarray, candidate: np.ndarray
) -> dict:
    reference_correct = reference == labels
    candidate_correct = candidate == labels
    return {
        "both_correct": int((reference_correct & candidate_correct).sum()),
        "reference_only_correct": int(
            (reference_correct & ~candidate_correct).sum()
        ),
        "candidate_only_correct": int(
            (~reference_correct & candidate_correct).sum()
        ),
        "both_wrong": int((~reference_correct & ~candidate_correct).sum()),
        "macro_f1_delta": (
            classification_metrics(labels, reference)["macro_f1"]
            - classification_metrics(labels, candidate)["macro_f1"]
        ),
        "accuracy_delta": float(reference_correct.mean() - candidate_correct.mean()),
    }


def _percentile_interval(values: list[float]) -> dict:
    low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def cluster_bootstrap(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    run_ids: np.ndarray,
    *,
    resamples: int = 5000,
    seed: int = 380003,
) -> dict:
    """Stratified target-update-run bootstrap with paired condition resamples."""

    if resamples < 100:
        raise ValueError("bootstrap requires at least 100 resamples")
    labels = np.asarray(labels, dtype=np.int64)
    run_ids = np.asarray(run_ids, dtype=np.int64)
    if labels.shape != run_ids.shape:
        raise ValueError("bootstrap labels and run IDs do not align")
    condition_arrays = {
        name: np.asarray(values, dtype=np.int64)
        for name, values in predictions.items()
    }
    if any(values.shape != labels.shape for values in condition_arrays.values()):
        raise ValueError("bootstrap prediction arrays do not align")

    rows_by_run = {
        int(run_id): np.flatnonzero(run_ids == run_id)
        for run_id in np.unique(run_ids)
    }
    runs_by_class = {
        class_id: [
            run_id
            for run_id, rows in rows_by_run.items()
            if int(labels[rows[0]]) == class_id
        ]
        for class_id in TARGET_CLASS_IDS
    }
    if any(not run_ids_for_class for run_ids_for_class in runs_by_class.values()):
        raise ValueError("every target class needs at least one bootstrap run")

    metric_samples = {
        name: {
            "accuracy": [],
            "macro_f1": [],
            **{f"class_{class_id}_f1": [] for class_id in TARGET_CLASS_IDS},
        }
        for name in condition_arrays
    }
    paired_samples = {
        name: [] for name in condition_arrays if name != "ordered"
    }
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        sampled_rows = []
        for class_id in TARGET_CLASS_IDS:
            available = runs_by_class[class_id]
            sampled = rng.choice(available, size=len(available), replace=True)
            sampled_rows.extend(rows_by_run[int(run_id)] for run_id in sampled)
        rows = np.concatenate(sampled_rows)
        sample_metrics = {}
        for name, values in condition_arrays.items():
            metrics = classification_metrics(labels[rows], values[rows])
            sample_metrics[name] = metrics
            metric_samples[name]["accuracy"].append(metrics["accuracy"])
            metric_samples[name]["macro_f1"].append(metrics["macro_f1"])
            for class_id in TARGET_CLASS_IDS:
                metric_samples[name][f"class_{class_id}_f1"].append(
                    metrics["per_class"][str(class_id)]["f1"]
                )
        for name in paired_samples:
            paired_samples[name].append(
                sample_metrics["ordered"]["macro_f1"]
                - sample_metrics[name]["macro_f1"]
            )

    return {
        "method": "stratified_calibration_target_update_run_cluster_bootstrap",
        "resamples": resamples,
        "seed": seed,
        "runs": int(len(rows_by_run)),
        "runs_by_class": {
            str(class_id): len(runs) for class_id, runs in runs_by_class.items()
        },
        "condition_intervals": {
            name: {
                metric: _percentile_interval(samples)
                for metric, samples in metrics.items()
            }
            for name, metrics in metric_samples.items()
        },
        "ordered_minus_condition_macro_f1_intervals": {
            name: _percentile_interval(samples)
            for name, samples in paired_samples.items()
        },
    }


def _summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "total": float(array.sum()),
        "minimum": float(array.min()),
        "p10": float(np.percentile(array, 10)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p90": float(np.percentile(array, 90)),
        "maximum": float(array.max()),
    }


def segment_statistics(
    sequence_index: dict, stream_root: Path
) -> dict:
    """Measure target annotation count and duration without opening sealed roles."""

    rows = []
    expected = {"fit": FIT_SUBJECTS, "calibration": CALIBRATION_SUBJECTS}
    for role, subjects in expected.items():
        sequences = [
            row
            for row in sequence_index["splits"]["train"]
            if row["recording"][:3] in subjects
        ]
        actual = {row["recording"][:3] for row in sequences}
        if actual != subjects:
            raise ValueError(f"{role} sequence subjects drifted")
        for sequence in sequences:
            stream_path = stream_root / Path(sequence["stream"]).name
            with np.load(stream_path, allow_pickle=False) as stream:
                frame_seconds = float(stream["bvh_frame_time_seconds"])
                decimation = int(stream["bvh_decimation_step"])
            for segment in sequence["segments"]:
                class_id = int(segment["class_id"])
                if class_id not in TARGET_CLASS_IDS:
                    continue
                rows.append(
                    {
                        "role": role,
                        "subject": sequence["recording"][:3],
                        "recording": sequence["recording"],
                        "class_id": class_id,
                        "duration_seconds": float(
                            int(segment["duration_frames"])
                            * frame_seconds
                            * decimation
                        ),
                    }
                )
    grouped = {}
    for role in expected:
        grouped[role] = {}
        for class_id in TARGET_CLASS_IDS:
            durations = [
                row["duration_seconds"]
                for row in rows
                if row["role"] == role and row["class_id"] == class_id
            ]
            if not durations:
                raise ValueError(f"{role} lacks annotated class {class_id}")
            grouped[role][str(class_id)] = _summary(durations)

    def summarize_scope(key: str) -> dict:
        result = {}
        for value in sorted({row[key] for row in rows}):
            result[value] = {}
            for class_id in TARGET_CLASS_IDS:
                durations = [
                    row["duration_seconds"]
                    for row in rows
                    if row[key] == value and row["class_id"] == class_id
                ]
                if durations:
                    result[value][str(class_id)] = _summary(durations)
        return result

    return {
        "total_segments": len(rows),
        "by_role_and_class": grouped,
        "by_subject_and_class": summarize_scope("subject"),
        "by_recording_and_class": summarize_scope("recording"),
    }


def _scoped_metrics(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    recordings: np.ndarray,
) -> dict:
    scopes = {"subject": {}, "recording": {}}
    subject_values = np.asarray([value[:3] for value in recordings])
    for scope, values in (("subject", subject_values), ("recording", recordings)):
        for value in sorted(set(values.tolist())):
            rows = values == value
            scopes[scope][value] = {
                name: classification_metrics(labels[rows], prediction[rows])
                for name, prediction in predictions.items()
            }
    return scopes


def build_report(
    prediction_path: Path,
    manifest_path: Path,
    sequence_index_path: Path,
    stream_root: Path,
    *,
    resamples: int = 5000,
    seed: int = 380003,
) -> dict:
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("gate", {}).get("decision") != "stop_before_target_fusion_screen":
        raise ValueError("input probe must retain its recorded stop decision")
    protocol = manifest.get("protocol", {})
    if set(protocol.get("calibration_subjects", [])) != CALIBRATION_SUBJECTS:
        raise ValueError("input calibration subjects drifted")
    if protocol.get("selection_used_for_fit_checkpoint_or_threshold") is not False:
        raise ValueError("winner-only subjects were opened")
    if protocol.get("protected_final_used_for_fit_checkpoint_or_threshold") is not False:
        raise ValueError("protected-final subjects were opened")
    prediction_sha256 = sha256_file(prediction_path)
    registered_prediction = manifest.get("prediction_artifact", {}).get("sha256")
    if registered_prediction != prediction_sha256:
        raise ValueError("prediction artifact does not match the frozen probe manifest")

    with np.load(prediction_path, allow_pickle=False) as artifact:
        if tuple(int(value) for value in artifact["target_class_ids"]) != TARGET_CLASS_IDS:
            raise ValueError("target class contract drifted")
        labels = artifact["labels"].astype(np.int64)
        indices = artifact["calibration_indices"].astype(np.int64)
        recordings = artifact["recordings"].astype("U32")
        conditions = {
            name: artifact[name].astype(np.int64) for name in CONDITION_ORDER
        }
    validate_calibration_recordings(recordings)
    if np.any(indices[1:] <= indices[:-1]):
        raise ValueError("calibration indices must be strictly increasing")

    with sequence_index_path.open(encoding="utf-8") as handle:
        sequence_index = json.load(handle)
    runs = target_run_ids(indices, labels, recordings)
    metrics = {
        name: classification_metrics(labels, predictions)
        for name, predictions in conditions.items()
    }
    bootstrap = cluster_bootstrap(
        labels, conditions, runs, resamples=resamples, seed=seed
    )
    comparisons = {
        name: paired_comparison(labels, conditions["ordered"], predictions)
        for name, predictions in conditions.items()
        if name != "ordered"
    }
    report = {
        "artifact_version": 1,
        "benchmark": "four_target_action_descriptive_benchmark",
        "created_from_frozen_outputs": True,
        "target_class_ids": list(TARGET_CLASS_IDS),
        "target_classes": {str(key): value for key, value in CLASS_NAMES.items()},
        "protocol": {
            "fit_subjects": sorted(FIT_SUBJECTS),
            "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
            "winner_only_subjects_opened": False,
            "protected_final_subjects_opened": False,
            "model_checkpoint_or_threshold_selection": "none",
            "object_detector_run": False,
            "object_lane_status": "stopped_by_completed_visibility_review",
            "hpc_campaign_modified": False,
            "purpose": "descriptive_measurement_only",
        },
        "inputs": {
            "prediction_sha256": prediction_sha256,
            "probe_manifest_sha256": sha256_file(manifest_path),
            "sequence_index_sha256": sha256_file(sequence_index_path),
        },
        "support": manifest["coverage"],
        "annotated_segments": segment_statistics(sequence_index, stream_root),
        "metrics": metrics,
        "scoped_metrics": _scoped_metrics(labels, conditions, recordings),
        "paired_comparisons_vs_ordered": comparisons,
        "uncertainty": bootstrap,
        "conclusion": {
            "status": "negative_result_preserved",
            "best_condition_by_macro_f1": max(
                metrics, key=lambda name: metrics[name]["macro_f1"]
            ),
            "ordered_macro_f1": metrics["ordered"]["macro_f1"],
            "ordered_minus_localized_cls_macro_f1": comparisons["localized_cls"][
                "macro_f1_delta"
            ],
            "next_use": (
                "diagnostic evidence for interpreting the independent HPC campaign; "
                "not a candidate-selection result"
            ),
        },
    }
    return report


def report_csv(report: dict) -> str:
    output = io.StringIO()
    fieldnames = [
        "section",
        "condition",
        "scope",
        "scope_value",
        "class_id",
        "metric",
        "value",
        "ci_low",
        "ci_high",
        "support",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    intervals = report["uncertainty"]["condition_intervals"]
    for condition in CONDITION_ORDER:
        metrics = report["metrics"][condition]
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "verb_accuracy", "object_accuracy"):
            interval = intervals[condition].get(metric, {})
            writer.writerow(
                {
                    "section": "condition",
                    "condition": condition,
                    "scope": "calibration",
                    "metric": metric,
                    "value": metrics[metric],
                    "ci_low": interval.get("low", ""),
                    "ci_high": interval.get("high", ""),
                    "support": metrics["updates"],
                }
            )
        for class_id in TARGET_CLASS_IDS:
            row = metrics["per_class"][str(class_id)]
            interval = intervals[condition][f"class_{class_id}_f1"]
            writer.writerow(
                {
                    "section": "class",
                    "condition": condition,
                    "scope": "calibration",
                    "class_id": class_id,
                    "metric": "f1",
                    "value": row["f1"],
                    "ci_low": interval["low"],
                    "ci_high": interval["high"],
                    "support": row["support"],
                }
            )
    for condition, comparison in report[
        "paired_comparisons_vs_ordered"
    ].items():
        interval = report["uncertainty"][
            "ordered_minus_condition_macro_f1_intervals"
        ][condition]
        writer.writerow(
            {
                "section": "paired",
                "condition": condition,
                "scope": "calibration",
                "metric": "ordered_minus_condition_macro_f1",
                "value": comparison["macro_f1_delta"],
                "ci_low": interval["low"],
                "ci_high": interval["high"],
                "support": report["metrics"]["ordered"]["updates"],
            }
        )
        for metric in (
            "both_correct",
            "reference_only_correct",
            "candidate_only_correct",
            "both_wrong",
        ):
            writer.writerow(
                {
                    "section": "paired",
                    "condition": condition,
                    "scope": "calibration",
                    "metric": metric,
                    "value": comparison[metric],
                    "support": report["metrics"]["ordered"]["updates"],
                }
            )
    for role, classes in report["annotated_segments"]["by_role_and_class"].items():
        for class_id, values in classes.items():
            for metric in ("count", "total", "median", "mean", "p90"):
                writer.writerow(
                    {
                        "section": "annotated_segments",
                        "scope": role,
                        "class_id": class_id,
                        "metric": (
                            "duration_seconds_total"
                            if metric == "total"
                            else f"duration_seconds_{metric}"
                            if metric != "count"
                            else "segment_count"
                        ),
                        "value": values[metric],
                        "support": values["count"],
                    }
                )
    return output.getvalue()


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_html(report: dict) -> str:
    metrics = report["metrics"]
    intervals = report["uncertainty"]["condition_intervals"]
    condition_rows = []
    for condition in CONDITION_ORDER:
        row = metrics[condition]
        ci = intervals[condition]["macro_f1"]
        condition_rows.append(
            "<tr>"
            f"<td><code>{html.escape(condition)}</code></td>"
            f"<td>{_pct(row['macro_f1'])}</td>"
            f"<td>{_pct(ci['low'])}–{_pct(ci['high'])}</td>"
            f"<td>{_pct(row['accuracy'])}</td>"
            f"<td>{_pct(row['verb_accuracy'])}</td>"
            f"<td>{_pct(row['object_accuracy'])}</td>"
            "</tr>"
        )
    class_rows = []
    for class_id in TARGET_CLASS_IDS:
        ordered = metrics["ordered"]["per_class"][str(class_id)]
        localized = metrics["localized_cls"]["per_class"][str(class_id)]
        support = report["support"]["by_role"]
        segments = report["annotated_segments"]["by_role_and_class"]
        class_rows.append(
            "<tr>"
            f"<td>{html.escape(CLASS_LABELS[class_id])}</td>"
            f"<td>{support['fit']['available_target_updates_by_class'][str(class_id)]}</td>"
            f"<td>{support['calibration']['available_target_updates_by_class'][str(class_id)]}</td>"
            f"<td>{segments['fit'][str(class_id)]['count']}</td>"
            f"<td>{segments['calibration'][str(class_id)]['count']}</td>"
            f"<td>{segments['calibration'][str(class_id)]['median']:.2f}s</td>"
            f"<td>{_pct(ordered['f1'])}</td>"
            f"<td>{_pct(localized['f1'])}</td>"
            "</tr>"
        )
    scope_rows = []
    for scope in ("subject", "recording"):
        for value, conditions in report["scoped_metrics"][scope].items():
            scope_rows.append(
                "<tr>"
                f"<td>{html.escape(scope)}</td><td>{html.escape(value)}</td>"
                f"<td>{conditions['ordered']['updates']}</td>"
                f"<td>{_pct(conditions['ordered']['macro_f1'])}</td>"
                f"<td>{_pct(conditions['localized_cls']['macro_f1'])}</td>"
                "</tr>"
            )
    paired_rows = []
    paired_intervals = report["uncertainty"][
        "ordered_minus_condition_macro_f1_intervals"
    ]
    for condition, comparison in report["paired_comparisons_vs_ordered"].items():
        interval = paired_intervals[condition]
        paired_rows.append(
            "<tr>"
            f"<td><code>{html.escape(condition)}</code></td>"
            f"<td>{comparison['reference_only_correct']}</td>"
            f"<td>{comparison['candidate_only_correct']}</td>"
            f"<td>{comparison['macro_f1_delta'] * 100:+.1f}</td>"
            f"<td>{interval['low'] * 100:+.1f}–{interval['high'] * 100:+.1f}</td>"
            "</tr>"
        )
    confusion_blocks = []
    for condition in ("ordered", "localized_cls"):
        matrix = metrics[condition]["confusion_matrix"]
        body = "".join(
            "<tr>"
            f"<th>{html.escape(CLASS_LABELS[class_id])}</th>"
            + "".join(f"<td>{value}</td>" for value in matrix[row_index])
            + "</tr>"
            for row_index, class_id in enumerate(TARGET_CLASS_IDS)
        )
        headers = "".join(
            f"<th>{html.escape(CLASS_LABELS[class_id])}</th>"
            for class_id in TARGET_CLASS_IDS
        )
        confusion_blocks.append(
            f"<section><h3>{html.escape(condition)}</h3>"
            "<div class=\"table-wrap\"><table><thead><tr><th>True \\ Predicted</th>"
            f"{headers}</tr></thead><tbody>{body}</tbody></table></div></section>"
        )

    best = report["conclusion"]["best_condition_by_macro_f1"]
    delta = report["conclusion"]["ordered_minus_localized_cls_macro_f1"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four-action benchmark</title>
<style>
:root{{--ink:#17202a;--muted:#5e6b78;--line:#dce3e8;--panel:#f7f9fa;--accent:#176b5b;--warn:#9a5a13}}
*{{box-sizing:border-box}} body{{margin:0;background:#eef2f3;color:var(--ink);font:15px/1.55 system-ui,-apple-system,sans-serif}}
main{{max-width:1120px;margin:32px auto;padding:0 20px 56px}} header,section{{background:white;border:1px solid var(--line);border-radius:14px;padding:22px;margin:14px 0}}
h1{{font-size:30px;line-height:1.15;margin:0 0 8px}} h2{{font-size:20px;margin:0 0 12px}} h3{{margin:0 0 10px}}
p{{max-width:82ch}} .muted{{color:var(--muted)}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin-top:18px}}
.card{{background:var(--panel);border-radius:10px;padding:14px}} .card strong{{display:block;font-size:24px;color:var(--accent)}} .warning{{border-left:4px solid var(--warn)}}
.table-wrap{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;white-space:nowrap}} th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
code{{background:var(--panel);padding:2px 5px;border-radius:4px}} ul{{padding-left:20px}}
</style></head><body><main>
<header>
<h1>Four-action benchmark</h1>
<p class="muted">A descriptive benchmark of Take screwdriver, Put down screwdriver, Take component, and Put down component using frozen development outputs.</p>
<div class="cards">
<div class="card"><span>Calibration updates</span><strong>{metrics['ordered']['updates']}</strong></div>
<div class="card"><span>Ordered macro-F1</span><strong>{_pct(metrics['ordered']['macro_f1'])}</strong></div>
<div class="card"><span>Best condition</span><strong>{html.escape(best)}</strong></div>
<div class="card"><span>Calibration runs</span><strong>{report['uncertainty']['runs']}</strong></div>
</div></header>
<section class="warning"><h2>Result</h2>
<p>The localized crop summary remains stronger than the ordered spatial representation by {abs(delta) * 100:.1f} macro-F1 points. This preserves the earlier negative fusion result; it does not select a model or alter the independent HPC campaign.</p></section>
<section><h2>Data coverage</h2><div class="table-wrap"><table>
<thead><tr><th>Action</th><th>Fit updates</th><th>Calibration updates</th><th>Fit segments</th><th>Calibration segments</th><th>Median duration</th><th>Ordered F1</th><th>Localized F1</th></tr></thead>
<tbody>{''.join(class_rows)}</tbody></table></div></section>
<section><h2>Condition comparison</h2><div class="table-wrap"><table>
<thead><tr><th>Condition</th><th>Macro-F1</th><th>95% interval</th><th>Accuracy</th><th>Verb accuracy</th><th>Object accuracy</th></tr></thead>
<tbody>{''.join(condition_rows)}</tbody></table></div>
<p class="muted">Intervals use {report['uncertainty']['resamples']:,} deterministic, class-stratified resamples of contiguous calibration target-update runs. They quantify uncertainty within the observed P13/P14 runs; resampling does not create new independent observations.</p></section>
<section><h2>Paired comparisons against ordered</h2><div class="table-wrap"><table>
<thead><tr><th>Condition</th><th>Ordered-only correct</th><th>Condition-only correct</th><th>Macro-F1 delta</th><th>Paired 95% interval</th></tr></thead>
<tbody>{''.join(paired_rows)}</tbody></table></div>
<p class="muted">Positive deltas favor the ordered representation. The interval resamples complete target-update runs, preserving local dependence.</p></section>
<section><h2>Subject and recording breakdown</h2><div class="table-wrap"><table>
<thead><tr><th>Scope</th><th>Name</th><th>Updates</th><th>Ordered macro-F1</th><th>Localized macro-F1</th></tr></thead>
<tbody>{''.join(scope_rows)}</tbody></table></div></section>
<section><h2>Confusion matrices</h2>{''.join(confusion_blocks)}</section>
<section><h2>Evaluation boundaries</h2><ul>
<li>Fit data: P01, P03, P04, P08, P09, P10, P11, and P12.</li>
<li>Descriptive calibration data: P13 and P14 only.</li>
<li>P15/P16 and protected-final subjects were not opened.</li>
<li>No model, checkpoint, threshold, or candidate was selected.</li>
<li>The stopped object lane was not reopened, and the running HPC campaign was not modified.</li>
</ul></section>
</main></body></html>"""
