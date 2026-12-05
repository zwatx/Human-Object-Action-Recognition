"""Score the one-shot final evaluation (P02/P05/P06/P07) of the frozen causal TAS recipe.

Reads outputs/tas/final_{variant}_s{seed} for every frozen variant and seed, checks each run
against its claim, receipt and docs/tas_results/final_freeze.json, averages the three seeds'
probabilities (seed ensemble), applies the frozen decoder and writes one report.

Frame policy (fixed in the freeze, as for P15/P16): every recording is scored on the full-length
ground-truth stream; the TAS streams end up to 29 frames early and the last causal prediction is
held over those frames.

The B40 / true-S3 reference cannot be scored on these subjects (its checkpoints are not available),
so the report has no promotion gate: it records the frozen recipe's numbers, the fit8 vs all12
comparison and the fit8 P13/P14 reproduction check.

Usage: PYTHONPATH=src python scripts/tas_final.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tas_causal import (  # noqa: E402
    CALIBRATION_SUBJECTS, FINAL_CLAIMS, FINAL_FREEZE, ROOT, dev_recordings, final_out,
    final_recordings, sha256_file, stream_metrics,
)
from tas_decode import decode  # noqa: E402

SUMMARY = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
           "background_false_positive_rate", "onset_latency_median_s")


def full_gt(freeze, rec):
    path = ROOT / freeze["gt_streams"]["dir"] / f"{rec}.npz"
    if sha256_file(path) != freeze["gt_streams"]["sha256"][rec]:
        raise SystemExit(f"ground-truth stream drifted: {path}")
    return np.load(path)["gt"]


def load_run(freeze, variant, seed):
    freeze_sha = sha256_file(FINAL_FREEZE)
    claim = json.loads((FINAL_CLAIMS / f"{variant}_seed{seed}.json").read_text())
    receipt = json.loads((FINAL_CLAIMS / f"{variant}_seed{seed}.receipt.json").read_text())
    if claim["freeze_sha256"] != freeze_sha or receipt["freeze_sha256"] != freeze_sha:
        raise SystemExit(f"{variant} seed {seed}: claim/receipt were made under a different freeze")
    out = final_out(variant, seed)
    for name, digest in receipt["artifacts_sha256"].items():
        if sha256_file(out / name) != digest:
            raise SystemExit(f"{variant} seed {seed}: {name} does not match its receipt")
    res = json.loads((out / "results.json").read_text())
    drift = {k: v for k, v in freeze["cv_args"].items() if res["args"].get(k) != v}
    if drift or res["args"]["seed"] != seed or res["args"]["variant"] != variant:
        raise SystemExit(f"{variant} seed {seed}: run args differ from the freeze: {drift}")
    z = np.load(out / "pred_final.npz")
    recs = sorted(k[3:] for k in z.files if k.startswith("gt_"))
    check = sorted(r for r in dev_recordings() if r[:3] in CALIBRATION_SUBJECTS) if variant == "fit8" else []
    if recs != sorted(check + final_recordings()) or final_recordings() != freeze["evaluation_recordings"]:
        raise SystemExit(f"{variant} seed {seed}: scored recordings differ from the freeze: {recs}")
    return res, z, int(res["args"]["decim"]), receipt["device"]


def decoded(freeze, probs, recs, decim, method, params):
    gts, preds = {}, {}
    for r in recs:
        gts[r] = full_gt(freeze, r)
        preds[r] = decode(probs[r], np.zeros(len(probs[r])), len(gts[r]), method, params, decim)
    return gts, preds


def report(gts, preds):
    m = stream_metrics(gts, preds)
    m["by_subject"] = {s: stream_metrics({r: gts[r] for r in gts if r[:3] == s},
                                         {r: preds[r] for r in gts if r[:3] == s})
                       for s in sorted({r[:3] for r in gts})}
    m["by_recording"] = {r: stream_metrics({r: gts[r]}, {r: preds[r]}) for r in gts}
    return m


def line(name, m):
    return f"  {name:28s} " + " ".join(
        f"{k[:10]}={m[k]:.4f}" if m[k] is not None else f"{k[:10]}=NA" for k in SUMMARY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tas/final_report.json")
    args = ap.parse_args()
    freeze = json.loads(FINAL_FREEZE.read_text())
    for rel, digest in freeze["code_sha256"].items():
        if sha256_file(ROOT / rel) != digest:
            raise SystemExit(f"{rel} changed since the final freeze")
    recs = freeze["evaluation_recordings"]
    primary = (freeze["decoder"]["method"], tuple(freeze["decoder"]["params"]))
    secondary = (freeze["secondary_decoder"]["method"], tuple(freeze["secondary_decoder"]["params"]))
    out = {"freeze_sha256": sha256_file(FINAL_FREEZE), "decoder": freeze["decoder"],
           "secondary_decoder": freeze["secondary_decoder"], "variants": {}}
    preds_primary = {}
    for variant in freeze["variants"]:
        runs = {s: load_run(freeze, variant, s) for s in freeze["seeds"]}
        decims = {d for _, _, d, _ in runs.values()}
        if len(decims) != 1:
            raise SystemExit(f"{variant}: seeds disagree on decim")
        decim = decims.pop()
        v = {"devices": {s: r[3] for s, r in runs.items()}, "seeds": {}, "frames": {}}
        for r in recs:  # cached (window-rebuilt) labels must be a prefix of the full-length stream
            cached, gt = runs[freeze["seeds"][0]][1][f"gt_{r}"], full_gt(freeze, r)
            v["frames"][r] = {"scored": len(gt), "tail_held": len(gt) - len(cached),
                              "gt_prefix_mismatch": int((gt[: len(cached)] != cached[: len(gt)]).sum())}
        print(variant)
        for s, (res, z, _, _) in runs.items():
            probs = {r: z[f"prob15_{r}"].astype(np.float64) for r in recs}
            v["seeds"][s] = {"raw": report(*decoded(freeze, probs, recs, decim, "argmax", ())),
                             "primary": report(*decoded(freeze, probs, recs, decim, *primary))}
            if variant == "fit8":
                v["seeds"][s]["calib_check"] = res["folds"]["final"]["calib_check"]
            print(line(f"seed {s} raw", v["seeds"][s]["raw"]))
        ens = {r: np.mean([z[f"prob15_{r}"].astype(np.float64) for _, z, _, _ in runs.values()], 0) for r in recs}
        v["ensemble_raw"] = report(*decoded(freeze, ens, recs, decim, "argmax", ()))
        v["ensemble_secondary"] = report(*decoded(freeze, ens, recs, decim, *secondary))
        gts, preds_primary[variant] = decoded(freeze, ens, recs, decim, *primary)
        v["ensemble_primary"] = report(gts, preds_primary[variant])
        for name in ("ensemble_raw", "ensemble_secondary", "ensemble_primary"):
            print(line(name, v[name]))
        if variant == "fit8":
            # The fit8 model trains exactly like the calib-fold controls, so P13/P14 must match them.
            v["calib_reproduction"] = {
                s: {k: (v["seeds"][s]["calib_check"][k], freeze["reproduction_check"][str(s)][k])
                    for k in freeze["reproduction_check"][str(s)]}
                for s in freeze["seeds"]}
            print("  calib reproduction (run, control):", v["calib_reproduction"])
        out["variants"][variant] = v
    if {"fit8", "all12"} <= set(out["variants"]):
        a, b = out["variants"]["all12"]["ensemble_primary"], out["variants"]["fit8"]["ensemble_primary"]
        paired = {}
        for k in ("frame_macro_f1", "target_macro_f1", "edit_score", "f1_50"):
            d = [a["by_recording"][r][k] - b["by_recording"][r][k] for r in recs]
            paired[k] = {"mean_delta": float(np.mean(d)), "all12_better": int(sum(x > 0 for x in d)),
                         "recordings": len(d)}
        out["all12_vs_fit8"] = {"pooled_delta": {k: a[k] - b[k] for k in SUMMARY if a[k] is not None and b[k] is not None},
                                "paired_by_recording": paired}
        print("all12 - fit8 (primary):", {k: round(x, 4) for k, x in out["all12_vs_fit8"]["pooled_delta"].items()})
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
