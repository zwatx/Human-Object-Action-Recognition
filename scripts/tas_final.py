"""Score the one-shot final evaluation (P02/P05/P06/P07) of the frozen causal TAS recipe.

Reads outputs/tas/final_{variant}_s{seed} for every frozen variant and seed. All six runs are
validated against their claims, receipts and docs/tas_results/final_freeze.json before any metric is
computed; the report is then written once, to its fixed path.

The three seeds' probabilities are averaged (seed ensemble) and decoded with the frozen decoder.
Frame policy (fixed in the freeze, as for P15/P16): every recording is scored on the full-length
ground-truth stream; the TAS streams end up to 29 frames early and the last causal prediction is
held over those frames.

The B40 / true-S3 reference cannot be scored on these subjects (its checkpoints are not available),
so the report has no promotion gate: it records the frozen recipe's numbers, the all12 vs fit8
comparison and the fit8 P13/P14 reproduction check.

Usage: PYTHONPATH=src python scripts/tas_final.py --freeze-sha256 <sha256 of the pushed freeze>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tas_causal import (  # noqa: E402
    BG, CALIBRATION_SUBJECTS, FINAL_CACHE, FINAL_CLAIMS, FINAL_MAX_TAIL, ROOT, dev_recordings, final_out,
    load_final_freeze, sha256_file, stream_metrics,
)
from tas_decode import decode  # noqa: E402

REPORT = ROOT / "outputs/tas/final_report.json"
ARTIFACTS = {"pred_final.npz", "results.json"}
SUMMARY = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
           "background_false_positive_rate", "onset_latency_median_s")


def fail(msg):
    raise SystemExit(f"refused, nothing scored: {msg}")


def validate_run(freeze, freeze_sha, manifest_sha, variant, seed):
    """Check one run's claim, receipt, artifact digests, arguments and recording lists.

    Reads JSON metadata only; no label or prediction array is loaded here."""
    who = f"{variant} seed {seed}"
    paths = {n: FINAL_CLAIMS / f"{variant}_seed{seed}{n}" for n in (".json", ".receipt.json")}
    if missing := [str(p) for p in paths.values() if not p.is_file()]:
        fail(f"{who}: missing {missing}")
    claim, receipt = (json.loads(p.read_text()) for p in paths.values())
    for name, record in (("claim", claim), ("receipt", receipt)):
        if (record.get("variant"), record.get("seed"), record.get("freeze_sha256"), record.get("manifest_sha256")) != (
                variant, seed, freeze_sha, manifest_sha):
            fail(f"{who}: {name} does not match this freeze, cache manifest, variant and seed")
    if set(receipt["artifacts_sha256"]) != ARTIFACTS:
        fail(f"{who}: receipt must bind exactly {sorted(ARTIFACTS)}")
    out = final_out(variant, seed)
    for name, digest in receipt["artifacts_sha256"].items():
        if not (out / name).is_file() or sha256_file(out / name) != digest:
            fail(f"{who}: {name} does not match its receipt")
    res = json.loads((out / "results.json").read_text())
    drift = {k: v for k, v in freeze["cv_args"].items() if res["args"].get(k) != v}
    if drift or res["args"]["seed"] != seed or res["args"]["variant"] != variant:
        fail(f"{who}: run args differ from the freeze: {drift}")
    fold = res["folds"]["final"]
    check = sorted(r for r in dev_recordings() if r[:3] in CALIBRATION_SUBJECTS) if variant == "fit8" else []
    if sorted(fold["train_recordings"]) != sorted(freeze["training_recordings"][variant]):
        fail(f"{who}: training recordings differ from the freeze")
    if sorted(fold["test_recordings"]) != sorted(check + freeze["evaluation_recordings"]):
        fail(f"{who}: test recordings differ from the freeze")
    if variant == "fit8" and "calib_check" not in fold:
        fail(f"{who}: missing P13/P14 reproduction check")
    return {"decim": int(res["args"]["decim"]), "device": receipt["device"], "calib_check": fold.get("calib_check"),
            "expected": sorted(check + freeze["evaluation_recordings"])}


def load_arrays(freeze, variant, seed, run, gts):
    """Load one validated run's probabilities and enforce the frame policy."""
    who = f"{variant} seed {seed}"
    z = np.load(final_out(variant, seed) / "pred_final.npz")
    if sorted(k[3:] for k in z.files if k.startswith("gt_")) != run["expected"]:
        fail(f"{who}: saved recordings differ from the freeze")
    probs, frames = {}, {}
    for r in freeze["evaluation_recordings"]:
        cached, gt, prob = z[f"gt_{r}"], gts[r], z[f"prob15_{r}"].astype(np.float64)
        tail = len(gt) - len(cached)
        if not 0 <= tail <= FINAL_MAX_TAIL or not np.array_equal(gt[: len(cached)], cached):
            fail(f"{who} {r}: cached labels are not a prefix of the full stream (tail {tail})")
        expected = (-(-len(cached) // run["decim"]), BG + 1)
        if prob.shape != expected or not np.isfinite(prob).all():
            fail(f"{who} {r}: probabilities have shape {prob.shape}, expected {expected}")
        probs[r], frames[r] = prob, {"scored": len(gt), "tail_held": tail}
    return probs, frames


def report(gts, preds):
    m = stream_metrics(gts, preds)
    m["by_subject"] = {s: stream_metrics({r: gts[r] for r in gts if r[:3] == s},
                                         {r: preds[r] for r in gts if r[:3] == s})
                       for s in sorted({r[:3] for r in gts})}
    m["by_recording"] = {r: stream_metrics({r: gts[r]}, {r: preds[r]}) for r in gts}
    return m


def decoded(gts, probs, decim, method, params):
    return {r: decode(probs[r], np.zeros(len(probs[r])), len(gts[r]), method, params, decim) for r in gts}


def line(name, m):
    return f"  {name:22s} " + " ".join(
        f"{k[:10]}={m[k]:.4f}" if m[k] is not None else f"{k[:10]}=NA" for k in SUMMARY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-sha256", required=True, help="sha256 of the pushed final freeze")
    args = ap.parse_args()
    if REPORT.exists():
        fail(f"{REPORT} exists; the final report is written once")
    freeze, freeze_sha = load_final_freeze(args.freeze_sha256)
    recs = freeze["evaluation_recordings"]
    manifest_sha = sha256_file(FINAL_CACHE / "manifest.json")
    # 1. Every run's metadata, before any protected array is read.
    runs = {v: {s: validate_run(freeze, freeze_sha, manifest_sha, v, s) for s in freeze["seeds"]}
            for v in freeze["variants"]}
    if len({run["decim"] for v in runs.values() for run in v.values()}) != 1:
        fail("runs disagree on decim")
    # 2. Scoring streams (verified once) and every run's arrays, with the frame policy enforced.
    gts = {}
    for r in recs:
        path = ROOT / freeze["gt_streams"]["dir"] / f"{r}.npz"
        if sha256_file(path) != freeze["gt_streams"]["sha256"][r]:
            fail(f"ground-truth stream drifted: {path}")
        gts[r] = np.load(path)["gt"]
    for v, seeds in runs.items():
        for s, run in seeds.items():
            run["probs"], run["frames"] = load_arrays(freeze, v, s, run, gts)
    if any(run["frames"] != runs[freeze["variants"][0]][freeze["seeds"][0]]["frames"]
           for v in runs.values() for run in v.values()):
        fail("runs disagree on frame counts")
    # 3. Metrics.

    primary = (freeze["decoder"]["method"], tuple(freeze["decoder"]["params"]))
    secondary = (freeze["secondary_decoder"]["method"], tuple(freeze["secondary_decoder"]["params"]))
    out = {"freeze_sha256": freeze_sha, "manifest_sha256": manifest_sha, "decoder": freeze["decoder"],
           "secondary_decoder": freeze["secondary_decoder"],
           "raw_note": "per-seed raw = argmax of the saved float16 probabilities",
           "frames": runs[freeze["variants"][0]][freeze["seeds"][0]]["frames"], "variants": {}}
    preds = {}
    for variant, seeds in runs.items():
        decim = next(iter(seeds.values()))["decim"]
        v = {"devices": {s: run["device"] for s, run in seeds.items()}, "seeds": {}}
        for s, run in seeds.items():
            v["seeds"][s] = {"raw": report(gts, decoded(gts, run["probs"], decim, "argmax", ())),
                             "primary": report(gts, decoded(gts, run["probs"], decim, *primary))}
        ens = {r: np.mean([run["probs"][r] for run in seeds.values()], 0) for r in recs}
        v["ensemble_raw"] = report(gts, decoded(gts, ens, decim, "argmax", ()))
        v["ensemble_secondary"] = report(gts, decoded(gts, ens, decim, *secondary))
        preds[variant] = decoded(gts, ens, decim, *primary)
        v["ensemble_primary"] = report(gts, preds[variant])
        if variant == "fit8":
            # fit8 trains exactly like the calib-fold controls, so P13/P14 should match them.
            v["calib_reproduction"] = {
                s: {k: {"run": seeds[s]["calib_check"][k], "control": c} for k, c in freeze["reproduction_check"][str(s)].items()}
                for s in freeze["seeds"]}
        out["variants"][variant] = v
    a, b = out["variants"]["all12"]["ensemble_primary"], out["variants"]["fit8"]["ensemble_primary"]
    paired = {}
    for k in ("frame_macro_f1", "target_macro_f1", "edit_score", "f1_50"):
        d = [a["by_recording"][r][k] - b["by_recording"][r][k] for r in recs]
        paired[k] = {"mean_delta": float(np.mean(d)), "all12_better": int(sum(x > 0 for x in d)), "recordings": len(d)}
    out["all12_vs_fit8"] = {
        "pooled_delta": {k: a[k] - b[k] for k in SUMMARY if a[k] is not None and b[k] is not None},
        "paired_by_recording": paired,
    }
    with open(REPORT, "x") as handle:
        json.dump(out, handle, indent=2, default=float)
    for variant, v in out["variants"].items():
        print(variant)
        for s in freeze["seeds"]:
            print(line(f"seed {s} raw", v["seeds"][s]["raw"]))
        for name in ("ensemble_raw", "ensemble_secondary", "ensemble_primary"):
            print(line(name, v[name]))
    print("fit8 P13/P14 reproduction:", out["variants"]["fit8"]["calib_reproduction"])
    print("all12 - fit8 (primary):", {k: round(x, 4) for k, x in out["all12_vs_fit8"]["pooled_delta"].items()})
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
