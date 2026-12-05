"""Score the one-shot P15/P16 runs of the frozen causal TAS recipe.

Reads outputs/tas/selection_s{0,1,2}, checks each run against its claim, receipt and
docs/tas_results/selection_freeze.json, applies the frozen decoder, averages the three
seeds and applies the registered promotion gate from scripts/hpc_campaign.py against
the B40 reference's P15/P16 reports.

Frame policy (fixed in the freeze): every recording is scored on the B40 reference's own
full-length ground truth (the stream files it was scored on). The TAS streams are rebuilt
from 60-frame windows and end up to 29 frames early; over those last frames the last
causal prediction is held, as a deployed model would keep emitting it.

Usage: PYTHONPATH=src python scripts/tas_selection.py
       PYTHONPATH=src python scripts/tas_selection.py --calib-policy-check outputs/tas/s2_smooth03 ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpc_campaign import mean_metrics, promotion  # noqa: E402
from tas_causal import (  # noqa: E402
    CALIBRATION_SUBJECTS, ROOT, SELECTION_CLAIMS, SELECTION_FREEZE, SELECTION_SUBJECTS,
    dev_recordings, selection_out, selection_recordings, sha256_file, stream_metrics,
)
from tas_decode import decode  # noqa: E402


def full_gt(freeze, rec):
    path = ROOT / freeze["gt_streams"]["dir"] / f"{rec}.npz"
    if sha256_file(path) != freeze["gt_streams"]["sha256"][rec]:
        raise SystemExit(f"ground-truth stream drifted: {path}")
    return np.load(path)["gt"]


def score(freeze, z, recs, decim, full_length=True):
    method, params = freeze["decoder"]["method"], tuple(freeze["decoder"]["params"])
    gts, preds, frames = {}, {}, {}
    for r in recs:
        cached, prob = z[f"gt_{r}"], z[f"prob15_{r}"]
        gt = full_gt(freeze, r) if full_length else cached
        gts[r] = gt
        preds[r] = decode(prob, np.zeros(len(prob)), len(gt), method, params, decim)  # holds the last prediction
        frames[r] = {"scored": len(gt), "tail_held": len(gt) - len(cached),
                     "gt_prefix_mismatch": int((gt[: len(cached)] != cached[: len(gt)]).sum())}
    m = stream_metrics(gts, preds)
    m["by_subject"] = {
        s: {"target_macro_f1": stream_metrics({r: gts[r] for r in recs if r[:3] == s},
                                              {r: preds[r] for r in recs if r[:3] == s})["target_macro_f1"]}
        for s in sorted({r[:3] for r in recs})
    }
    # Campaign key; B40 defines short actions differently (detection, < 2 s), so it is not comparable.
    m["short_action_recall"] = float("nan")
    m["frames"] = frames
    return m


def load_seed(freeze, seed):
    freeze_sha = sha256_file(SELECTION_FREEZE)
    claim = json.loads((SELECTION_CLAIMS / f"seed{seed}.json").read_text())
    receipt = json.loads((SELECTION_CLAIMS / f"seed{seed}.receipt.json").read_text())
    if claim["freeze_sha256"] != freeze_sha or receipt["freeze_sha256"] != freeze_sha:
        raise SystemExit(f"seed {seed}: claim/receipt were made under a different freeze")
    out = selection_out(seed)
    for name, digest in receipt["artifacts_sha256"].items():
        if sha256_file(out / name) != digest:
            raise SystemExit(f"seed {seed}: {name} does not match its receipt")
    res = json.loads((out / "results.json").read_text())
    drift = {k: v for k, v in freeze["cv_args"].items() if res["args"].get(k) != v}
    if drift or res["args"]["seed"] != seed:
        raise SystemExit(f"seed {seed}: run args differ from the freeze: {drift}")
    z = np.load(out / "pred_selection.npz")
    recs = sorted(k[3:] for k in z.files if k.startswith("gt_"))
    calib = [r for r in dev_recordings() if r[:3] in CALIBRATION_SUBJECTS]
    if recs != sorted(calib + selection_recordings()) or selection_recordings() != freeze["evaluation_recordings"]:
        raise SystemExit(f"seed {seed}: scored recordings differ from the freeze: {recs}")
    return res, z, calib, receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tas/selection_report.json")
    ap.add_argument("--calib-policy-check", nargs="+", default=None, metavar="RUN",
                    help="only compare truncated vs full-length scoring on existing calib-fold runs")
    args = ap.parse_args()
    freeze = json.loads(SELECTION_FREEZE.read_text())
    for rel, digest in freeze["code_sha256"].items():
        if sha256_file(ROOT / rel) != digest:
            raise SystemExit(f"{rel} changed since the freeze")

    if args.calib_policy_check:
        for run in args.calib_policy_check:
            z = np.load(Path(run) / "pred_calib.npz")
            decim = int(json.loads((Path(run) / "results.json").read_text())["args"]["decim"])
            recs = sorted(k[3:] for k in z.files if k.startswith("gt_"))
            for name, full in (("truncated", False), ("full_length", True)):
                m = score(freeze, z, recs, decim, full)
                print(f"{run} {name:11s} acc {m['frame_accuracy']:.4f} mF1 {m['frame_macro_f1']:.4f} "
                      f"F1@50 {m['f1_50']:.4f} edit {m['edit_score']:.2f} target {m['target_macro_f1']:.4f} "
                      f"bgFP {m['background_false_positive_rate']:.4f}")
            print("  frames", m["frames"])
        return

    baseline = []
    for record in freeze["baseline"]["reports"]:
        path = ROOT / record["path"]
        if sha256_file(path) != record["sha256"]:
            raise SystemExit(f"baseline report drifted: {path}")
        baseline.append(json.loads(path.read_text()))

    seeds = {}
    for seed in freeze["seeds"]:
        res, z, calib, receipt = load_seed(freeze, seed)
        sel = [r for r in selection_recordings() if r[:3] in SELECTION_SUBJECTS]
        decim = int(res["args"]["decim"])
        seeds[seed] = {
            "report": {"split": "winner_only", "seed": seed, "metrics": score(freeze, z, sel, decim)},
            "calib_check": score(freeze, z, calib, decim),
            "device": receipt["device"],
        }
        m = seeds[seed]["report"]["metrics"]
        print(f"seed {seed}: acc {m['frame_accuracy']:.4f} mF1 {m['frame_macro_f1']:.4f} F1@50 {m['f1_50']:.4f} "
              f"edit {m['edit_score']:.1f} target {m['target_macro_f1']:.4f} bgFP {m['background_false_positive_rate']:.3f}")

    winner = mean_metrics([seeds[s]["report"] for s in freeze["seeds"]])
    base = mean_metrics(baseline)
    gate = promotion(winner, base)
    report = {
        "freeze_sha256": sha256_file(SELECTION_FREEZE),
        "decoder": freeze["decoder"],
        "winner_mean": winner,
        "baseline_mean": base,
        "deltas": {k: winner[k] - base[k] for k in winner if isinstance(winner[k], float) and k != "short_action_recall"},
        "promotion": gate,
        "seeds": seeds,
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("promotion passed:", gate["passed"])
    for name, ok in gate["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")


if __name__ == "__main__":
    main()
