"""Explore fixed causal ensembles after the background-threshold review.

Use arithmetic means of class probabilities and a majority-vote control.
Each member contributes scores from the same update. Ties use the lowest
class index. Compare each ensemble with the mean of those same members.
"""

import argparse
import itertools
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.special import softmax

from evaluate_causal_benchmark import CLASS_COUNT, checked_hash, score
from har.evidence import sha256_file, write_once_json
from run_causal_background_threshold import Experiment, recording_cuts


def score_cases(cases, inputs, recordings, targets):
    labels = np.concatenate([row["labels"] for row in recordings])
    ids = np.concatenate([np.repeat(row["recording"], len(row["labels"])) for row in recordings])
    cuts = recording_cuts(recordings)
    probabilities = {key: softmax(logits.astype(np.float64), axis=1) for key, logits in inputs.items()}
    members = {key: matrix.argmax(axis=1) for key, matrix in probabilities.items()}
    out, predictions = {}, {}
    for key, keys in cases.items():
        votes = np.stack([members[member] for member in keys])
        tally = (votes[:, :, None] == np.arange(CLASS_COUNT)).sum(axis=0)
        policies = {
            "single_member_mean": votes,
            "mean_probability": np.mean([probabilities[member] for member in keys], axis=0).argmax(axis=1)[None, :],
            "majority_vote": tally.argmax(axis=1)[None, :],
        }
        out[key] = {}
        for name, rows in policies.items():
            metrics = [score(recordings, np.split(row, cuts), targets) for row in rows]
            out[key][name] = {
                "metrics": {metric: fmean(x["metrics"][metric] for x in metrics) for metric in (
                    "update_accuracy", "target_macro_f1", "f1_at_50", "target_onset_at_1s", "background_fpr"
                )},
                "by_subject_accuracy": {
                    subject: fmean(x["by_subject"][subject]["update_accuracy"] for x in metrics)
                    for subject in metrics[0]["by_subject"]
                },
                "leave_one_recording_out_accuracy": {
                    rec: float((rows[:, ids != rec] == labels[ids != rec]).mean())
                    for rec in np.unique(ids)
                },
                "correct": [int((row == labels).sum()) for row in rows],
            }
            accuracy = out[key][name]["metrics"]["update_accuracy"]
            np.testing.assert_allclose(accuracy, (rows == labels).mean(), atol=1e-12, rtol=0)
            predictions[f"{key}_{name}"] = rows
    return out, {"labels": labels, "recording": ids, **predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "threshold", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    experiment = Experiment(args.plan, args.threshold)
    backbones, seeds = experiment.parent["backbones"], experiment.parent["head_seeds"]
    fit_recordings = experiment.recordings("fit")
    inputs, _, hashes = experiment.fit_inputs(fit_recordings)
    fit_results, fit_preds = score_cases(
        {"three_backbones_seed_177": backbones},
        {k: row[0] for k, row in zip(backbones, inputs, strict=True)}, fit_recordings, experiment.targets,
    )
    report_path = args.threshold / "report.json"
    report = json.loads(report_path.read_text())
    assert report["protected_final_opened"] is False and report["selection_opened"] is False
    recordings = experiment.recordings("evaluation")
    labels = np.concatenate([row["labels"] for row in recordings])
    calibration_inputs = {}
    for backbone, seed in itertools.product(backbones, seeds):
        directory = experiment.benchmark / "heads" / f"backbone_s{backbone}" / f"tcn_s{seed}"
        run_path = directory / "report.json"
        checked_hash(run_path, report["training_report_sha256"][f"{backbone}/{seed}"])
        run = json.loads(run_path.read_text())
        path = directory / "scores.npz"
        checked_hash(path, run["artifacts"]["scores.npz"])
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(labels, data["labels"])
            calibration_inputs[backbone, seed] = data["logits"]
    cases = {
        **{f"backbone_{b}_three_heads": [(b, s) for s in seeds] for b in backbones},
        **{f"three_backbones_seed_{s}": [(b, s) for b in backbones] for s in seeds},
        "three_backbones_nine_heads": list(calibration_inputs),
    }
    scores, calibration_preds = score_cases(cases, calibration_inputs, recordings, experiment.targets)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ensemble_predictions.npz").open("xb") as handle:
        np.savez_compressed(handle, **{f"fit_{k}": v for k, v in fit_preds.items()},
                            **{f"calibration_{k}": v for k, v in calibration_preds.items()})
    write_once_json(out / "ensemble_replay.json", {
        "scope": "Exploratory follow-up after council saw voting results on reused calibration. No weights or hyperparameters fitted.",
        "script_sha256": sha256_file(Path(__file__)), "threshold_report_sha256": sha256_file(report_path),
        "crossfit_receipts": hashes, "predictions_sha256": sha256_file(out / "ensemble_predictions.npz"),
        "fit": fit_results, "calibration": scores, "selection_opened": False, "protected_final_opened": False,
    })


if __name__ == "__main__":
    main()
