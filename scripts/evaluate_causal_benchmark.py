#!/usr/bin/env python3
"""Recompute the registered development benchmarks from saved class scores."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.special import softmax

from build_backbone_ablation_cache import validate_recordings
from har.causal_seg import endpoint_targets
from har.evidence import sha256_file, write_once_json
from har.online_decoding import decode_recording, fit_transition_prior
from har.stream_eval import (
    F1_OVERLAPS,
    edit_score,
    f1_overlap_counts,
    onset_stats,
    prediction_timeline,
    timeline_to_segments,
)
from train_causal_benchmark_heads import recording_split

CLASS_COUNT = 14
BACKGROUND = 13
ONSET_DEADLINE_SECONDS = 1.0


def checked_hash(path, expected):
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"input receipt changed: {path}")
    return digest


def source_recordings(manifest, streams):
    recordings = []
    seen = {row["recording"] for row in manifest["recordings"]}
    if set(manifest["provenance"]["source_receipts"]) != seen:
        raise ValueError("source stream receipts do not match the recording allowlist")
    for row in manifest["recordings"]:
        name = row["recording"]
        path = streams / f"{name}.npz"
        digest = checked_hash(path, manifest["provenance"]["source_receipts"][name]["stream_sha256"])
        with np.load(path, allow_pickle=False) as values:
            if values["recording"].item() != name or values["stride"].item() != 15:
                raise ValueError(f"unexpected recording or cadence: {name}")
            truth, ends = values["gt"], values["ends"]
            fps = 1 / (values["bvh_frame_time_seconds"].item() * values["bvh_decimation_step"].item())
        labels, _ = endpoint_targets(truth, ends, BACKGROUND)
        if len(labels) != row["stop"] - row["start"] or not 0 < fps < 120:
            raise ValueError(f"misaligned recording: {name}")
        recordings.append({
            **row, "truth": truth, "ends": ends, "fps": fps, "labels": labels,
            "segments": timeline_to_segments(truth), "sha256": digest,
        })
    return recordings


def confusion(labels, predictions):
    return np.bincount(CLASS_COUNT * labels + predictions, minlength=CLASS_COUNT**2).reshape(CLASS_COUNT, CLASS_COUNT)


def class_f1(matrix):
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    return np.divide(2.0 * matrix.diagonal(), denominator, out=np.zeros(CLASS_COUNT), where=denominator > 0)


def class_summary(matrix, targets):
    f1 = class_f1(matrix)
    return {
        "target_macro_f1": float(f1[targets].mean()),
        "global_macro_f1": float(f1.mean()),
        "update_accuracy": float(matrix.trace() / matrix.sum()),
        "per_target_class": {
            str(c): {
                "support": int(matrix[c].sum()),
                "predicted": int(matrix[:, c].sum()),
                "correct": int(matrix[c, c]),
                "f1": float(f1[c]),
            }
            for c in targets
        },
    }


def score_recording(row, predictions, targets):
    update_matrix = confusion(row["labels"], predictions)
    labels = np.where(predictions == BACKGROUND, -1, predictions)
    deployed = prediction_timeline(len(row["truth"]), row["ends"], labels)
    segments = timeline_to_segments(deployed)
    truth_segments = row["segments"]
    overlaps = {
        str(round(k * 100)): f1_overlap_counts(truth_segments, segments, k)
        for k in F1_OVERLAPS
    }
    target_segments = [
        {"class_id": label, "start": start, "end": end, "duration_frames": end - start + 1}
        for label, start, end in truth_segments if label in targets
    ]
    onsets = onset_stats(target_segments, row["ends"], predictions, 15, 2, row["fps"])
    background = row["truth"] < 0
    return {
        "recording": row["recording"],
        "subject": row["subject"],
        "update_confusion": update_matrix.tolist(),
        "overlap_counts": overlaps,
        "edit": edit_score(truth_segments, segments),
        "background_frames": int(background.sum()),
        "background_false_positives": int(np.count_nonzero(background & (deployed >= 0))),
        "target_segments": onsets["segments"],
        "grid_unobservable_onsets": onsets["skipped_short_segments"],
        "confirmed_onset_delays": onsets["latencies_sec"],
    }


def summarize_rows(rows, targets):
    matrix = np.sum([row["update_confusion"] for row in rows], axis=0)
    latencies = [delay for row in rows for delay in row["confirmed_onset_delays"]]
    segments = sum(row["target_segments"] for row in rows)
    grid_unobservable = sum(row["grid_unobservable_onsets"] for row in rows)
    background = sum(row["background_frames"] for row in rows)
    overlap_scores = {}
    for k in rows[0]["overlap_counts"]:
        tp, fp, fn = np.sum([row["overlap_counts"][k] for row in rows], axis=0)
        denominator = 2 * tp + fp + fn
        overlap_scores[f"f1_at_{k}"] = float(2 * tp / denominator) if denominator else 0.0
    return {
        **class_summary(matrix, targets),
        **overlap_scores,
        "edit": fmean(row["edit"] for row in rows),
        "background_fpr": sum(row["background_false_positives"] for row in rows) / background if background else None,
        "target_segments": segments,
        "grid_unobservable_onsets": grid_unobservable,
        "target_onset_recall": len(latencies) / segments if segments else None,
        "target_onset_at_1s": sum(delay <= ONSET_DEADLINE_SECONDS for delay in latencies) / segments if segments else None,
        "target_onset_p50_seconds": float(np.median(latencies)) if latencies else None,
    }


def score(recordings, predictions, targets):
    rows = [score_recording(row, values, targets) for row, values in zip(recordings, predictions, strict=True)]
    return {
        "metrics": summarize_rows(rows, targets),
        "by_subject": {
            subject: summarize_rows([row for row in rows if row["subject"] == subject], targets)
            for subject in sorted({row["subject"] for row in rows})
        },
        "per_recording": rows,
    }


def decode_many(values, method, settings, prior, transitions, boundary_delay=0):
    return [
        decode_recording(
            pc, pb[np.maximum(0, np.arange(len(pb)) - boundary_delay)], method,
            settings, prior=prior, transitions=transitions,
        )
        for pc, pb in values
    ]


def read_frozen(root, config, recordings, backbones):
    campaign_path = root / "campaign_manifest.json"
    checked_hash(campaign_path, config["backbone_campaign_sha256"])
    campaign = json.loads(campaign_path.read_text())
    if campaign["protected_final_accessed"] is not False or campaign["backbone_seeds"] != backbones:
        raise ValueError("prior frozen campaign scope changed")
    frozen = {}
    for seed in backbones:
        directory = root / f"input_s{seed}"
        path = directory / "manifest.json"
        checked_hash(path, campaign["files"][f"input_s{seed}/manifest.json"])
        manifest = json.loads(path.read_text())
        validate_recordings(manifest)
        if any(row[key] != expected[key] for row, expected in zip(manifest["recordings"], recordings, strict=True)
               for key in ("recording", "start", "stop", "role")):
            raise ValueError(f"frozen seed {seed} recording order changed")
        for name in ("skeleton_probabilities.f32", "boundary_probabilities.f32", "labels.i32"):
            checked_hash(directory / name, manifest["receipts"][name])
        labels = np.fromfile(directory / "labels.i32", dtype="<i4")
        if not np.array_equal(labels, np.concatenate([row["labels"] for row in recordings])):
            raise ValueError(f"frozen seed {seed} labels changed")
        pc = np.fromfile(directory / "skeleton_probabilities.f32", dtype="<f4").reshape(len(labels), CLASS_COUNT)
        pb = np.fromfile(directory / "boundary_probabilities.f32", dtype="<f4")
        if not np.isfinite(pc).all() or not np.allclose(pc.sum(1), 1, atol=1e-5) or np.any(pc < 0):
            raise ValueError(f"frozen seed {seed} has invalid probabilities")
        if pb.shape != labels.shape or not np.isfinite(pb).all() or np.any((pb < 0) | (pb > 1)):
            raise ValueError(f"frozen seed {seed} has invalid boundary scores")
        frozen[seed] = {r["recording"]: (pc[r["start"]:r["stop"]], pb[r["start"]:r["stop"]])
                        for r in recordings}
    return frozen


def evaluate_decoders(frozen, fit, calibration, targets, settings):
    true_fit = np.concatenate([row["labels"] for row in fit])
    counts = np.bincount(true_fit, minlength=CLASS_COUNT) + 1
    prior = counts / counts.sum()
    transitions = fit_transition_prior([row["labels"] for row in fit], CLASS_COUNT)
    rows, candidates, chosen = [], {}, {}
    saved = {}
    for method, variants in settings.items():
        fit_scores = []
        for variant in variants:
            by_seed = []
            for seed, values in frozen.items():
                prediction = np.concatenate(decode_many(
                    [values[row["recording"]] for row in fit], method, variant, prior, transitions
                ))
                by_seed.append(float(class_f1(confusion(true_fit, prediction))[targets].mean()))
            fit_scores.append({"settings": variant, "target_macro_f1_by_backbone": by_seed, "mean": fmean(by_seed)})
        candidates[method] = fit_scores
        chosen[method] = max(fit_scores, key=lambda item: item["mean"])["settings"]
    for method, variant in chosen.items():
        delay_options = (0, 12) if method == "margin_or_persistence" else (0,)
        for delay in delay_options:
            label = method if not delay else "delayed_boundary"
            for seed, values in frozen.items():
                inputs = [values[row["recording"]] for row in calibration]
                result = decode_many(inputs, method, variant, prior, transitions, delay)
                saved[f"{label}_{seed}"] = np.concatenate(result)
                rows.append({"method": label, "backbone": seed, "settings": variant, **score(calibration, result, targets)})
    return {"fit_candidates": candidates, "chosen": chosen, "classes_with_add_one": counts.tolist(), "runs": rows}, saved


def evaluate_heads(root, plan, plan_hash, manifest_hash, embedding_hashes, recordings):
    rows, saved = [], {}
    fits = []
    fit, checkpoint, calibration = recording_split(recordings)
    fit_names = [row["recording"] for row in fit]
    checkpoint_names = [row["recording"] for row in checkpoint]
    calibration_names = [row["recording"] for row in calibration]
    trainer_hash = sha256_file(Path(__file__).with_name("train_causal_benchmark_heads.py"))
    model_hash = sha256_file(Path(__file__).resolve().parents[1] / "src/har/causal_seg.py")
    targets = plan["target_classes"]
    reference_labels = np.concatenate([row["labels"] for row in calibration])
    cuts = np.cumsum([len(row["ends"]) for row in calibration])[:-1]
    for backbone in plan["backbones"]:
        for condition in plan["conditions"]:
            name = condition["name"]
            for seed in plan["head_seeds"]:
                directory = root / f"backbone_s{backbone}" / f"{name}_s{seed}"
                report_path = directory / "report.json"
                run = json.loads(report_path.read_text())
                contract = run["contract"]
                if (
                    contract["plan_sha256"] != plan_hash or contract["manifest_sha256"] != manifest_hash
                    or contract["backbone"] != backbone or contract["seed"] != seed
                    or contract["condition"] != condition or contract["protected_final_opened"] is not False
                    or contract["embedding_sha256"] != embedding_hashes[f"embeddings_s{backbone}.npy"]
                    or contract["trainer_sha256"] != trainer_hash or contract["causal_seg_sha256"] != model_hash
                    or run["gradient_recordings"] != fit_names or run["checkpoint_recordings"] != checkpoint_names
                    or run["calibration_recordings"] != calibration_names
                    or len(run["history"]) != plan["epochs"] or not 0 <= run["best_epoch"] < plan["epochs"]
                ):
                    raise ValueError(f"fit result scope changed: {directory}")
                score_path = directory / "scores.npz"
                checked_hash(score_path, run["artifacts"]["scores.npz"])
                checked_hash(directory / "head.pt", run["artifacts"]["head.pt"])
                with np.load(score_path, allow_pickle=False) as values:
                    logits, pb, labels = values["logits"], values["boundary"], values["labels"]
                if (
                    labels.shape != pb.shape or not np.array_equal(labels, reference_labels)
                    or logits.shape != (len(labels), CLASS_COUNT)
                    or not np.isfinite(logits).all() or not np.isfinite(pb).all()
                    or np.any((pb < 0) | (pb > 1))
                ):
                    raise ValueError(f"fit predictions changed: {directory}")
                inputs = list(zip(np.split(softmax(logits, axis=1), cuts), np.split(pb, cuts), strict=True))
                fits.append({
                    "name": name, "backbone": backbone, "seed": seed, "parameters": run["parameters"],
                    "best_epoch": run["best_epoch"], "elapsed_seconds": run["elapsed_seconds"],
                    "training_report_sha256": sha256_file(report_path),
                    "checkpoint_sha256": run["artifacts"]["head.pt"],
                })
                for method in ("argmax", "historical"):
                    outputs = decode_many(inputs, method, {}, None, None)
                    saved[f"{name}_{method}_{backbone}_{seed}"] = np.concatenate(outputs)
                    rows.append({
                        "name": name, "method": method, "backbone": backbone, "seed": seed,
                        **score(calibration, outputs, targets),
                    })
    return {"fitted_models": fits, "runs": rows}, saved


def run(args):
    started = time.monotonic()
    plan_hash = sha256_file(args.plan)
    plan = json.loads(args.plan.read_text())
    decoder = json.loads(args.decoder_plan.read_text())
    receipt_path = args.manifest.parent.parent / "payload_receipt.json"
    checked_hash(receipt_path, plan["payload_receipt_sha256"])
    payload_receipt = json.loads(receipt_path.read_text())
    manifest_hash = checked_hash(args.manifest, payload_receipt["files"]["reference/manifest.json"])
    manifest = json.loads(args.manifest.read_text())
    validate_recordings(manifest)
    if list(decoder["settings"]) != plan["decoder_candidates"]:
        raise ValueError("registered decoder methods changed")
    recordings = source_recordings(manifest, args.streams)
    frozen = read_frozen(args.frozen, decoder, recordings, plan["backbones"])
    fit = [row for row in recordings if row["role"] == "fit"]
    calibration = [row for row in recordings if row["role"] == "evaluation"]
    targets = plan["target_classes"]
    result, saved = evaluate_decoders(frozen, fit, calibration, targets, decoder["settings"])
    output = {
        "schema": "har_causal_benchmark_results_v1",
        "plan_sha256": plan_hash,
        "decoder_plan_sha256": sha256_file(args.decoder_plan),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "decoder_sha256": sha256_file(Path(__file__).resolve().parents[1] / "src/har/online_decoding.py"),
        "manifest_sha256": manifest_hash,
        "stream_sha256": {row["recording"]: row["sha256"] for row in recordings},
        "protected_final_opened": False,
        "scope": plan["scope"],
        "onset_deadline_seconds": ONSET_DEADLINE_SECONDS,
        "target_classes": targets,
        "decoder_replay": result,
    }
    if args.heads is not None:
        if args.embedding_receipt is None:
            raise ValueError("head evaluation requires the embedding receipt")
        embedding_receipt = json.loads(args.embedding_receipt.read_text())
        if (
            embedding_receipt["plan_sha256"] != plan_hash
            or embedding_receipt["payload_receipt_sha256"] != plan["payload_receipt_sha256"]
            or embedding_receipt["protected_final_opened"] is not False
        ):
            raise ValueError("head embedding receipt scope changed")
        output["embedding_receipt_sha256"] = sha256_file(args.embedding_receipt)
        fitted, head_predictions = evaluate_heads(
            args.heads, plan, plan_hash, manifest_hash, embedding_receipt["embedding_sha256"], recordings
        )
        output["refitted_heads"] = fitted
        saved.update(head_predictions)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "predictions.npz"
    np.savez_compressed(
        path,
        labels=np.concatenate([row["labels"] for row in calibration]),
        recording=np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in calibration]),
        **saved,
    )
    output["predictions_sha256"] = sha256_file(path)
    output["evaluation_seconds"] = time.monotonic() - started
    write_once_json(args.out / "report.json", output)
    print(f"wrote {args.out}: {len(saved)} matched prediction conditions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "decoder-plan", "manifest", "streams", "frozen", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--embedding-receipt", type=Path)
    run(parser.parse_args())
