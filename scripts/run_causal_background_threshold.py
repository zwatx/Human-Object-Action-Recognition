#!/usr/bin/env python3
"""Cross-fit and lock causal background thresholds before calibration replay."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from build_backbone_ablation_cache import validate_recordings
from evaluate_causal_benchmark import BACKGROUND, CLASS_COUNT, checked_hash, score, source_recordings
from har.causal_seg import endpoint_targets
from har.evidence import sha256_file, write_once_json
from summarize_causal_benchmark import aggregate, verify_bundle
from train_causal_benchmark_heads import fit_head, recording_split, select_rows


class Experiment:
    def __init__(self, plan_path, output):
        self.plan = json.loads(plan_path.read_text())
        self.output = output
        self.benchmark = Path("outputs/causal_benchmark_20261125")
        self.streams = Path("data/processed_xsubject_phase16/streams")
        parent_path = Path("configs/causal_temporal_benchmark_20261125.json")
        parent_hash = checked_hash(parent_path, self.plan["parent_plan_sha256"])
        self.parent = json.loads(parent_path.read_text())
        self.targets = self.parent["target_classes"]
        self.condition = next(row for row in self.parent["conditions"] if row["name"] == "tcn")
        payload = Path("outputs/backbone_ablation_20260904/payload")
        payload_path = payload / "payload_receipt.json"
        payload_hash = checked_hash(payload_path, self.parent["payload_receipt_sha256"])
        payload_receipt = json.loads(payload_path.read_text())
        manifest_path = payload / "reference/manifest.json"
        manifest_hash = checked_hash(manifest_path, payload_receipt["files"]["reference/manifest.json"])
        self.manifest = json.loads(manifest_path.read_text())
        validate_recordings(self.manifest)
        self.fit, self.checkpoint, self.calibration = recording_split(self.manifest["recordings"])
        self.folds = self.plan["fit_subject_folds"]
        folded = list(itertools.chain.from_iterable(self.folds))
        subjects = {row["subject"] for row in self.fit + self.checkpoint}
        if len(folded) != len(subjects) or set(folded) != subjects:
            raise ValueError("fit subjects must appear exactly once in the folds")
        receipt_path = self.benchmark / "embeddings/receipt.json"
        receipt_hash = checked_hash(receipt_path, self.plan["embedding_receipt_sha256"])
        self.embeddings = json.loads(receipt_path.read_text())
        if (self.embeddings["protected_final_opened"] is not False
                or self.embeddings["plan_sha256"] != parent_hash
                or self.embeddings["payload_receipt_sha256"] != payload_hash):
            raise ValueError("embedding protocol changed")
        self.contract = {
            "plan_sha256": sha256_file(plan_path),
            "script_sha256": sha256_file(Path(__file__)),
            "manifest_sha256": manifest_hash,
            "embedding_receipt_sha256": receipt_hash,
            "trainer_sha256": sha256_file(Path("scripts/train_causal_benchmark_heads.py")),
            "evaluator_sha256": sha256_file(Path("scripts/evaluate_causal_benchmark.py")),
            "model_sha256": sha256_file(Path("src/har/causal_seg.py")),
            "selection_opened": False,
            "protected_final_opened": False,
        }

    def recordings(self, role):
        rows = [row for row in self.manifest["recordings"] if row["role"] == role]
        receipts = self.manifest["provenance"]["source_receipts"]
        return source_recordings({
            "recordings": rows,
            "provenance": {"source_receipts": {row["recording"]: receipts[row["recording"]] for row in rows}},
        }, self.streams)

    def fit_splits(self, rows, subjects):
        by_name = {row["recording"]: row for row in rows}
        fit = [by_name[row["recording"]] for row in self.fit if row["subject"] not in subjects]
        checkpoint = [by_name[row["recording"]] for row in self.checkpoint if row["subject"] not in subjects]
        held = [row for row in rows if row["subject"] in subjects]
        return fit, checkpoint, held

    def crossfit(self, backbone):
        torch.set_num_threads(self.plan["torch_threads"])
        torch.set_num_interop_threads(1)
        rows = self.recordings("fit")
        n = rows[-1]["stop"]
        if sum(len(row["labels"]) for row in rows) != n:
            raise ValueError("expected a contiguous fit-only prefix of cached embeddings")
        labels = np.concatenate([row["labels"] for row in rows])
        boundaries = np.concatenate([endpoint_targets(row["truth"], row["ends"], BACKGROUND)[1] for row in rows])
        name = f"embeddings_s{backbone}.npy"
        path = self.benchmark / "embeddings" / name
        embedding_hash = checked_hash(path, self.embeddings["embedding_sha256"][name])
        skeleton = np.load(path, allow_pickle=False, mmap_mode="r")[:n]
        logits = np.empty((n, CLASS_COUNT), dtype=np.float32)
        counts = np.empty_like(logits, dtype=np.int64)
        reports = []
        for subjects in self.folds:
            fit, checkpoint, held = self.fit_splits(rows, subjects)
            report, _, scores = fit_head(
                self.parent, self.condition, self.plan["crossfit_head_seed"],
                (skeleton, None, labels, boundaries), rows, (fit, checkpoint, held),
            )
            index = np.concatenate([np.arange(row["start"], row["stop"]) for row in held])
            np.testing.assert_array_equal(scores["labels"], labels[index])
            logits[index] = scores["logits"]
            counts[index] = report["fit_class_counts"]
            reports.append(report)
            print(f"backbone {backbone}, held {','.join(subjects)}: {report['elapsed_seconds']:.1f}s", flush=True)
        output = self.output / f"fit_s{backbone}.npz"
        with output.open("xb") as handle:
            np.savez_compressed(handle, logits=logits, counts=counts, labels=labels)
        write_once_json(output.with_suffix(".json"), {
            **self.contract, "backbone": backbone, "embedding_sha256": embedding_hash,
            "scores_sha256": sha256_file(output), "folds": reports, "torch": str(torch.__version__),
        })

    def fit_inputs(self, recordings):
        labels = np.concatenate([row["labels"] for row in recordings])
        inputs, hashes = [], {}
        for backbone in self.parent["backbones"]:
            path = self.output / f"fit_s{backbone}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text())
            name = f"embeddings_s{backbone}.npy"
            if (any(receipt[key] != value for key, value in self.contract.items())
                    or receipt["backbone"] != backbone
                    or receipt["embedding_sha256"] != self.embeddings["embedding_sha256"][name]):
                raise ValueError("cross-fit receipt changed")
            checked_hash(path, receipt["scores_sha256"])
            hashes[path.with_suffix(".json").name] = sha256_file(path.with_suffix(".json"))
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["labels"], labels)
                logits, counts = data["logits"], data["counts"]
            for subjects, report in zip(self.folds, receipt["folds"], strict=True):
                fit, checkpoint, held = self.fit_splits(recordings, subjects)
                for subset, key in ((fit, "gradient_recordings"), (checkpoint, "checkpoint_recordings"),
                                    (held, "calibration_recordings")):
                    if report[key] != [row["recording"] for row in subset]:
                        raise ValueError("held subject leaked into a cross-fit stage")
                expected = np.bincount(select_rows(labels, fit), minlength=CLASS_COUNT)
                np.testing.assert_array_equal(select_rows(counts, held), np.tile(expected, (sum(len(r["labels"]) for r in held), 1)))
            inputs.append((logits, counts))
        return inputs, labels, hashes

    def lock(self):
        recordings = self.recordings("fit")
        inputs, labels, hashes = self.fit_inputs(recordings)
        false_actions = np.sum([
            np.bincount(np.argmax(logits[labels == BACKGROUND], axis=1), minlength=CLASS_COUNT)
            for logits, _ in inputs
        ], axis=0)[:BACKGROUND]
        dominant = int(false_actions.argmax())
        cuts = recording_cuts(recordings)
        bases = {}
        for method in ("raw", "full_prior", "action_prior"):
            bases[method] = []
            for logits, counts in inputs:
                pred = base_predictions(logits, counts, self.plan["prior_strength"], method)[0]
                bases[method].append(score(recordings, np.split(pred, cuts), self.targets)["metrics"])
        raw_target = mean_metrics(bases["raw"])["target_macro_f1"]
        chosen = []
        for method, family in itertools.product(self.plan["threshold_bases"], self.plan["threshold_families"]):
            baseline = mean_metrics(bases[method])
            candidates = []
            prepared = [base_predictions(logits, counts, self.plan["prior_strength"], method) for logits, counts in inputs]
            for margin in self.plan["margin_grid"]:
                rows, exchanges = [], []
                for pred, gaps in prepared:
                    found = apply_margin(pred, gaps, cuts, family, margin, dominant)
                    rows.append(score(recordings, np.split(found, cuts), self.targets)["metrics"])
                    exchanges.append(exchange(labels, pred, found))
                metrics = mean_metrics(rows)
                deltas = {key: metrics[key] - baseline[key] for key in metrics}
                passed = guardrails_pass(self.plan, deltas, metrics["target_macro_f1"], raw_target)
                candidates.append({"margin": margin, "metrics": metrics, "paired_deltas": deltas,
                                   "exchange": {key: sum(row[key] for row in exchanges) for key in exchanges[0]},
                                   "passes_guardrails": passed})
            eligible = [row for row in candidates[1:] if row["passes_guardrails"]
                        and row["paired_deltas"]["update_accuracy"] >= self.plan["min_accuracy_gain"]]
            chosen.append({"base": method, "family": family,
                           "margin": max(eligible, key=rank)["margin"] if eligible else 0.0,
                           "accuracy_only_margin": max(candidates, key=rank)["margin"], "grid": candidates})
            print(chosen[-1]["base"], family, chosen[-1]["margin"], chosen[-1]["accuracy_only_margin"], flush=True)
        write_once_json(self.output / "lock.json", {
            **self.contract, "crossfit_receipts": hashes, "dominant_class": dominant,
            "fit_false_actions_per_class": false_actions.tolist(),
            "base_metrics": {method: mean_metrics(metrics) for method, metrics in bases.items()},
            "background_gap_quantiles": gap_quantiles(inputs, labels),
            "thresholds": chosen,
        })

    def replay(self):
        lock_path = self.output / "lock.json"
        lock = json.loads(lock_path.read_text())
        if any(lock[key] != value for key, value in self.contract.items()):
            raise ValueError("threshold lock changed")
        for filename, digest in lock["crossfit_receipts"].items():
            checked_hash(self.output / filename, digest)
        report_path = self.benchmark / "temporal/report.json"
        checked_hash(report_path, self.plan["temporal_report_sha256"])
        report = json.loads(report_path.read_text())
        if (report["protected_final_opened"] is not False
                or report["plan_sha256"] != self.plan["parent_plan_sha256"]
                or report["manifest_sha256"] != self.contract["manifest_sha256"]):
            raise ValueError("saved temporal report protocol changed")
        recordings = self.recordings("evaluation")
        labels = np.concatenate([row["labels"] for row in recordings])
        ids = np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in recordings])
        cuts = recording_cuts(recordings)
        fits = {(row["backbone"], row["seed"]): row["training_report_sha256"]
                for row in report["refitted_heads"]["fitted_models"] if row["name"] == self.condition["name"]}
        rows, inputs, saved, hashes = [], [], {"labels": labels, "recording": ids}, {}
        baselines = {"raw": "raw", "full_prior": "raw", "action_prior": "raw"}
        for backbone, seed in itertools.product(self.parent["backbones"], self.parent["head_seeds"]):
            directory = self.benchmark / "heads" / f"backbone_s{backbone}" / f"tcn_s{seed}"
            run_path = directory / "report.json"
            hashes[f"{backbone}/{seed}"] = checked_hash(run_path, fits[backbone, seed])
            run = json.loads(run_path.read_text())
            if (run["calibration_recordings"] != [row["recording"] for row in recordings]
                    or run["contract"]["protected_final_opened"] is not False):
                raise ValueError("saved head evaluation split changed")
            scores = directory / "scores.npz"
            checked_hash(scores, run["artifacts"]["scores.npz"])
            with np.load(scores, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["labels"], labels)
                logits = data["logits"]
            counts = np.asarray(run["fit_class_counts"])
            inputs.append((logits, counts))
            prepared = {method: base_predictions(logits, counts, self.plan["prior_strength"], method)
                        for method in ("raw", "full_prior", "action_prior")}
            if not np.array_equal(prepared["raw"][0] == BACKGROUND, prepared["action_prior"][0] == BACKGROUND):
                raise ValueError("action-only prior changed the background mask")
            candidates = {key: value[0] for key, value in prepared.items()}
            for policy in lock["thresholds"]:
                base, family = policy["base"], policy["family"]
                method = f"{base}_{family}"
                pred, gaps = prepared[base]
                for name, margin in ((method, policy["margin"]), (f"{method}_accuracy_only", policy["accuracy_only_margin"])):
                    if name.endswith("_accuracy_only") and margin == policy["margin"]:
                        continue
                    baselines[name] = base
                    candidates[name] = apply_margin(pred, gaps, cuts, family, margin, lock["dominant_class"])
            for name, predicted in candidates.items():
                key = f"{name}_{backbone}_{seed}"
                saved[key] = predicted
                rows.append({"name": name, "backbone": backbone, "seed": seed, "key": key,
                             "exchange": exchange(labels, candidates[baselines[name]], predicted),
                             **score(recordings, np.split(predicted, cuts), self.targets)})
        output = self.output / "predictions.npz"
        with output.open("xb") as handle:
            np.savez_compressed(handle, **saved)
        write_once_json(self.output / "report.json", {
            **self.contract, "lock_sha256": sha256_file(lock_path),
            "temporal_report_sha256": sha256_file(report_path), "training_report_sha256": hashes,
            "predictions_sha256": sha256_file(output), "target_classes": self.targets,
            "recordings": [row["recording"] for row in recordings], "updates": len(labels),
            "background_gap_quantiles": gap_quantiles(inputs, labels),
            "against_own_base": aggregate(rows, lambda row: row["name"],
                                          lambda row: (row["backbone"], row["seed"]), baselines.get, self.targets),
            "against_raw": aggregate(rows, lambda row: row["name"],
                                     lambda row: (row["backbone"], row["seed"]), lambda _: "raw", self.targets),
            "runs": rows,
        })

    def verify(self):
        report = json.loads((self.output / "report.json").read_text())
        if any(report[key] != value for key, value in self.contract.items()):
            raise ValueError("replay receipt changed")
        checked_hash(self.output / "lock.json", report["lock_sha256"])
        verify_bundle(self.output, [(row["key"], row) for row in report["runs"]],
                      self.recordings("evaluation"), self.targets)
        print(f"Independently verified {len(report['runs'])} calibration conditions and {3 * len(report['runs'])} recording scores.")


def recording_cuts(rows):
    return np.cumsum([len(row["labels"]) for row in rows])[:-1]


def base_predictions(logits, counts, strength, method):
    logits = np.asarray(logits, dtype=np.float64)
    counts = counts + 1
    if (logits.ndim != 2 or logits.shape[1] != CLASS_COUNT or not np.isfinite(logits).all()
            or np.any(counts <= 0)):
        raise ValueError("invalid logits or fit counts")
    if method == "raw":
        raw = logits.argmax(axis=1)
        top = logits[np.arange(len(logits)), raw]
        return raw, top - logits[:, BACKGROUND]
    adjusted = logits - strength * np.log(counts / counts.sum(axis=-1, keepdims=True))
    if method == "full_prior":
        labels = adjusted.argmax(axis=1)
        top = adjusted[np.arange(len(adjusted)), labels]
        return labels, top - adjusted[:, BACKGROUND]
    if method == "action_prior":
        raw = logits.argmax(axis=1)
        return np.where(raw == BACKGROUND, BACKGROUND, adjusted[:, :BACKGROUND].argmax(axis=1)), None
    raise ValueError(f"unknown base policy: {method}")


def apply_margin(labels, gaps, cuts, family, margin, dominant):
    if margin == 0:
        return labels.copy()
    weak = (labels != BACKGROUND) & (gaps < margin)
    if family == "dominant_class":
        weak &= labels == dominant
    if family in ("global", "dominant_class"):
        return np.where(weak, BACKGROUND, labels)
    if family != "entry":
        raise ValueError(f"unknown threshold family: {family}")
    result = labels.copy()
    for start, stop in zip(np.r_[0, cuts], np.r_[cuts, len(labels)], strict=True):
        previous = BACKGROUND
        for index in range(start, stop):
            if previous == BACKGROUND and weak[index]:
                result[index] = BACKGROUND
            previous = result[index]
    return result


def exchange(labels, base, found):
    changed = base != found
    return {
        "changed": int(changed.sum()),
        "background_restored": int(np.sum(changed & (labels == BACKGROUND) & (found == BACKGROUND))),
        "correct_actions_lost": int(np.sum(changed & (labels != BACKGROUND) & (labels == base) & (found == BACKGROUND))),
        "net_correct": int(np.sum(labels == found) - np.sum(labels == base)),
    }


def gap_quantiles(inputs, labels):
    background = labels == BACKGROUND
    margins = np.concatenate([logits[background, :BACKGROUND].max(axis=1) - logits[background, BACKGROUND]
                              for logits, _ in inputs])
    return dict(zip(("p10", "p50", "p90"), np.quantile(margins, [0.1, 0.5, 0.9]).tolist(), strict=True))


def mean_metrics(rows):
    keys = ("update_accuracy", "target_macro_f1", "global_macro_f1", "f1_at_50", "target_onset_at_1s", "background_fpr")
    return {key: fmean(row[key] for row in rows) for key in keys}


def guardrails_pass(plan, deltas, target, raw_target):
    return (all(deltas[key] >= floor - 1e-12 for key, floor in plan["guardrails"].items() if key != "background_fpr")
            and deltas["background_fpr"] <= plan["guardrails"]["background_fpr"] + 1e-12
            and target >= raw_target - 1e-12)


def rank(row):
    return row["metrics"]["update_accuracy"], -row["margin"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("crossfit", "lock", "replay", "verify"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", type=int)
    args = parser.parse_args()
    experiment = Experiment(args.plan, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "crossfit":
        if args.backbone not in experiment.parent["backbones"]:
            parser.error("crossfit requires a registered --backbone")
        experiment.crossfit(args.backbone)
    else:
        getattr(experiment, args.stage)()


if __name__ == "__main__":
    main()
