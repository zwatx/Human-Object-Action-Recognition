#!/usr/bin/env python3
"""Time one-update skeleton inference and verify each output against replay."""

import argparse
import json
import platform
import subprocess
from collections import deque
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import softmax

from build_backbone_ablation_cache import validate_models
from evaluate_causal_benchmark import CLASS_COUNT, checked_hash
from har.causal_step import cached_tcn_update
from har.evidence import sha256_file, write_once_json
from har.graph import Graph
from har.model import STGCN
from run_causal_hard_negative import THRESHOLD_ROOT, decode, locked_fit, read_context
from train_causal_benchmark_heads import make_model


class StreamingPipeline:
    def __init__(self, encoders, heads, layout, voting=False, binary=None):
        self.members = [(encoders[b], [heads[b, s] for s in seeds]) for b, seeds in layout.items()]
        self.voting = voting
        self.binary = binary

    def reset(self):
        self.states = [None] * sum(len(heads) for _, heads in self.members)
        self.recent = deque(maxlen=self.binary[1] if self.binary else 1)

    def step(self, window):
        logits = []
        for network, heads in self.members:
            encoded = network.extract_features(window)
            for head, mean, scale in heads:
                i = len(logits)
                classes, _, self.states[i] = cached_tcn_update(head, (encoded - mean) / scale, self.states[i])
                logits.append(classes[0].numpy().astype(np.float64))
        if self.binary:
            params, _, weight, bias, class_id = self.binary
            embedding = encoded[0].numpy().astype(np.float64)
            self.recent.append(embedding)
            features = np.concatenate((embedding, np.mean(self.recent, axis=0)))
            gap = features @ params[:-1] + params[-1]
            return int(decode(logits[0], gap, weight, bias, class_id))
        if self.voting:
            winners = np.argmax(logits, axis=1)
            return int(np.bincount(winners, minlength=CLASS_COUNT).argmax())
        if len(logits) == 1:
            return int(logits[0].argmax())
        return int(softmax(np.asarray(logits), axis=1).mean(axis=0).argmax())


def load_components(exp, payload, source, heads_needed):
    receipt_path = payload / "payload_receipt.json"
    checked_hash(receipt_path, exp.parent["payload_receipt_sha256"])
    receipt = json.loads(receipt_path.read_text())
    source_plan_path = payload / "plan.json"
    checked_hash(source_plan_path, receipt["files"]["plan.json"])
    source_plan = json.loads(source_plan_path.read_text())
    parents_path = payload / "parents.json"
    checked_hash(parents_path, receipt["files"]["parents.json"])
    parents = json.loads(parents_path.read_text())
    graph = Graph(parents["parents"], center=parents["center"])
    encoders, heads, hashes = {}, {}, {}
    for b in exp.parent["backbones"]:
        directory = payload / "checkpoints" / f"s{b}"
        for filename in ("endpoint/config.json", "temporal/config.json", "endpoint/best.pt"):
            key = f"checkpoints/s{b}/{filename}"
            hashes[key] = checked_hash(directory / filename, receipt["files"][key])
        endpoint = json.loads((directory / "endpoint/config.json").read_text())
        temporal = json.loads((directory / "temporal/config.json").read_text())
        validate_models(endpoint, temporal, b, source_plan["checkpoint_hashes"][str(b)])
        encoder = STGCN(CLASS_COUNT, graph.A).eval()
        encoder.load_state_dict(torch.load(directory / "endpoint/best.pt", map_location="cpu", weights_only=True))
        encoders[b] = encoder
    for b, s in sorted(heads_needed):
        directory = exp.benchmark / "heads" / f"backbone_s{b}/tcn_s{s}"
        report = directory / "report.json"
        hashes[f"head_{b}_{s}_report"] = checked_hash(report, source["training_report_sha256"][f"{b}/{s}"])
        artifacts = json.loads(report.read_text())["artifacts"]
        for filename in ("head.pt", "scores.npz"):
            hashes[f"head_{b}_{s}_{filename}"] = checked_hash(directory / filename, artifacts[filename])
        head = make_model(exp.condition, exp.parent, 256, CLASS_COUNT).eval()
        head.load_state_dict(torch.load(directory / "head.pt", map_location="cpu", weights_only=True))
        with np.load(directory / "scores.npz", allow_pickle=False) as data:
            mean, scale = torch.from_numpy(data["feature_mean"]), torch.from_numpy(data["feature_scale"])
        heads[b, s] = head, mean, scale
    return encoders, heads, hashes, receipt


def latency_stats(nanoseconds):
    samples = np.asarray(nanoseconds)
    return {f"p{q}_ms": float(np.percentile(samples, q) / 1e6) for q in (50, 95, 99)}


@torch.inference_mode()
def measure(config, recordings, windows, paths, expected):
    times = {name: [] for name in paths}
    mismatches = dict.fromkeys(paths, 0)
    keys = list(paths)
    used = [min(config["updates_per_recording"], row["stop"] - row["start"]) for row in recordings]
    for repeat in range(config["repeats"]):
        for i, (row, count) in enumerate(zip(recordings, used, strict=True)):
            segment = torch.from_numpy(np.array(windows[row["start"]:row["start"] + count], copy=True))
            for path in paths.values():
                path.reset()
                for j in range(min(count, config["warmup_updates"])):
                    path.step(segment[j:j + 1])
                path.reset()
            per_path = {name: [] for name in paths}
            for j in range(count):
                window = segment[j:j + 1]
                # Every path sees the same updates. Starting position rotates.
                start = (repeat + i + j) % len(paths)
                for name in keys[start:] + keys[:start]:
                    t0 = perf_counter_ns()
                    result = paths[name].step(window)
                    duration = perf_counter_ns() - t0
                    per_path[name].append(duration)
                    mismatches[name] += result != expected[name][i][j]
            for name in paths:
                times[name].extend(per_path[name])
        print(f"repeat {repeat + 1}/{config['repeats']} complete", flush=True)
    return times, mismatches, used


def run(args):
    plan, exp = read_context(args.plan)
    config = plan["latency"]
    if args.threads not in config["threads"]:
        raise ValueError("thread count is outside the benchmarking plan")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    locked_fit(args.plan, args.classifier)
    report_path = args.classifier / "report.json"
    report_hash = sha256_file(report_path)
    report = json.loads(report_path.read_text())
    checked_hash(args.classifier / "lock.json", report["lock_sha256"])
    if (report["plan_sha256"] != sha256_file(args.plan) or report["selection_opened"] is not False
            or report["protected_final_opened"] is not False):
        raise ValueError("classifier replay protocol changed")
    source_path = THRESHOLD_ROOT / "report.json"
    checked_hash(source_path, plan["threshold_report_sha256"])
    source = json.loads(source_path.read_text())
    base, seed = config["backbone"], config["head_seed"]
    backbones, seeds = exp.parent["backbones"], exp.parent["head_seeds"]
    layouts = {
        "single": {base: [seed]},
        "shared_three_vote": {base: seeds},
        "three_backbones_mean": dict.fromkeys(backbones, [seed]),
        "nine_head_mean": dict.fromkeys(backbones, seeds),
        "nine_head_vote": dict.fromkeys(backbones, seeds),
    }
    hard_name = "hard_negative" if report["policies"]["hard_negative"][1] else "hard_negative_accuracy_only"
    if hard_name in report["policies"]:
        layouts["hard_negative_classifier"] = layouts["single"]
    heads_needed = {(b, s) for layout in layouts.values() for b, members in layout.items() for s in members}
    encoders, heads, checkpoint_hashes, payload_receipt = load_components(exp, args.payload, source, heads_needed)
    window_hash = checked_hash(args.windows, payload_receipt["files"]["windows.npy"])
    windows = np.load(args.windows, mmap_mode="r", allow_pickle=False)
    if windows.shape != (exp.manifest["rows"], 3, 45, 21) or windows.dtype != np.float32:
        raise ValueError("registered skeleton window shape or dtype changed")
    paths = {name: StreamingPipeline(encoders, heads, layout, voting=name.endswith("_vote"))
             for name, layout in layouts.items()}
    if "hard_negative_classifier" in paths:
        _, weight, bias = report["policies"][hard_name]
        with np.load(args.classifier / "fit.npz", allow_pickle=False) as models:
            params = models[f"coef_hard_negative_{base}"]
        paths["hard_negative_classifier"].binary = params, plan["history_updates"], weight, bias, plan["class_id"]
    ensemble_path = THRESHOLD_ROOT / "ensemble/ensemble_replay.json"
    checked_hash(ensemble_path, plan["ensemble_receipt_sha256"])
    ensemble = json.loads(ensemble_path.read_text())
    ensemble_predictions = ensemble_path.with_name("ensemble_predictions.npz")
    checked_hash(ensemble_predictions, ensemble["predictions_sha256"])
    classifier_predictions = args.classifier / "predictions.npz"
    checked_hash(classifier_predictions, report["predictions_sha256"])
    recordings = exp.recordings("evaluation")
    with np.load(ensemble_predictions, allow_pickle=False) as data:
        ids = data["calibration_recording"]
        expected = {
            "shared_three_vote": data[f"calibration_backbone_{base}_three_heads_majority_vote"][0],
            "three_backbones_mean": data[f"calibration_three_backbones_seed_{seed}_mean_probability"][0],
            "nine_head_mean": data["calibration_three_backbones_nine_heads_mean_probability"][0],
            "nine_head_vote": data["calibration_three_backbones_nine_heads_majority_vote"][0],
        }
    with np.load(classifier_predictions, allow_pickle=False) as data:
        np.testing.assert_array_equal(ids, data["recording"])
        expected["single"] = data[f"raw_{base}_{seed}"]
        if "hard_negative_classifier" in paths:
            expected["hard_negative_classifier"] = data[f"{hard_name}_{base}_{seed}"]
    expected = {name: [values[ids == row["recording"]] for row in recordings] for name, values in expected.items()}

    times, mismatches, counts = measure(config, recordings, windows, paths, expected)
    stats = {name: {
        **latency_stats(values), "updates": len(values), "prediction_mismatches": int(mismatches[name]),
        "backbone_passes": len(layouts[name]), "head_passes": sum(map(len, layouts[name].values())),
        "repeat_p95_ms": [latency_stats(v)["p95_ms"] for v in np.split(np.asarray(values), config["repeats"])],
    } for name, values in times.items()}
    samples = args.out / f"cpu_{args.threads}_samples.npz"
    args.out.mkdir(parents=True, exist_ok=True)
    with samples.open("xb") as handle:
        np.savez_compressed(handle, **{name: np.asarray(values, dtype=np.int64) for name, values in times.items()})
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        hardware = platform.processor() or platform.machine()
    write_once_json(args.out / f"cpu_{args.threads}.json", {
        "scope": config["scope"], "device": "cpu", "threads": args.threads, "torch": str(torch.__version__),
        "python": platform.python_version(), "hardware": hardware,
        "plan_sha256": sha256_file(args.plan), "script_sha256": sha256_file(Path(__file__)),
        "cached_tcn_sha256": sha256_file(Path("src/har/causal_step.py")),
        "model_sha256": sha256_file(Path("src/har/model.py")),
        "classifier_report_sha256": report_hash, "ensemble_receipt_sha256": sha256_file(ensemble_path),
        "checkpoints": checkpoint_hashes, "samples_sha256": sha256_file(samples), "windows_sha256": window_hash,
        "recordings": [{"name": r["recording"], "updates": n,
                        "update_interval_ms": 15 / r["fps"] * 1000} for r, n in zip(recordings, counts, strict=True)],
        "hard_negative_policy": report["policies"].get(hard_name), "repeats": config["repeats"],
        "selection_opened": False, "protected_final_opened": False, "latency": stats,
    })
    print(json.dumps(stats, indent=2))
    if any(mismatches.values()):
        raise ValueError(f"profiled outputs changed from saved predictions: {mismatches}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "classifier", "payload", "windows", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--threads", required=True, type=int)
    run(parser.parse_args())
