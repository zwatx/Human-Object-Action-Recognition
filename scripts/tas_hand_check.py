"""Second look at the protected final subjects: does the suit's hand rotation help?

The final subjects (P02/P05/P06/P07) were opened once already (docs/tas_results/final_freeze.json). The
owner approved one more, clearly labelled check on the four final recordings whose raw BVH is local
(P02_R02, P05_R03, P07_R01, P07_R02). Everything is fixed in docs/tas_results/hand_check_freeze.json
before any final array is read:

  hand12  causal TAS models (3 seeds) trained on the 12 non-final subjects with palm rotation where a raw
          BVH exists (`tas_causal.py cv --folds all12 --hand-orient data/tas_cache_bvh --save-model`);
  body    the all12 models already scored in the first final evaluation (their saved probabilities);
  masked  hand12 without the hand modality (rotation zeroed, availability flag off): the effect of
          supplying hand rotation to the same models.

All three use the 3-seed probability mean and the frozen CUSUM(0.5, 0.5, 0) decoder, scored on the
full-length ground-truth streams (the last causal prediction is held over the tail), paired by recording.

Usage: PYTHONPATH=src python scripts/tas_hand_check.py --freeze-sha256 <sha256 of the pushed freeze>
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tas_causal import (  # noqa: E402
    ALIGN_TOL_CM, BG, FINAL_CACHE, ROOT, aligned_prefix, build_model, frame_features, palm_frames, sha256_file,
    stream_metrics,
)
from tas_decode import decode  # noqa: E402
from tas_final import validate_run  # noqa: E402

FREEZE = ROOT / "docs/tas_results/hand_check_freeze.json"
CLAIM = ROOT / "outputs/tas/hand_check_claim.json"
REPORT = ROOT / "outputs/tas/hand_check_report.json"
RECS = ["P02_R02", "P05_R03", "P07_R01", "P07_R02"]  # the final recordings with a local raw BVH
SEEDS = [0, 1, 2]
# The 15 development recordings with a local raw BVH (finger-joint cache), as used in Round 4/5.
HAND_RECS = ["P03_R03", "P04_R02", "P08_R02", "P08_R03", "P08_R04", "P09_R01", "P09_R02", "P09_R03", "P10_R02",
             "P10_R03", "P12_R01", "P12_R02", "P13_R02", "P14_R01", "P14_R02"]
PROBE_REC = "P09_R01"  # development recording used for the pre-claim inference/scoring probe
FINAL_FREEZE_SHA = "2b892392ca7ff3919e743162fc836de95a36da216364caa2cc7936409dd50cb9"  # pushed in 201739c
CODE = ["scripts/tas_causal.py", "scripts/tas_decode.py", "scripts/tas_final.py", "scripts/tas_hand_check.py",
        "src/har/bvh.py", "src/har/online_decoding.py", "src/har/stream_eval.py", "src/har/prepare_data.py"]
DECODER = {"method": "cusum", "params": [0.5, 0.5, 0.0]}
RUN_ONLY_ARGS = ("seed", "out", "device")  # differ by run; everything else must equal the frozen recipe
FREEZE_KEYS = ("kind", "decision", "recordings", "seeds", "final_freeze_sha256", "final_manifest_sha256",
               "train_args", "training_recordings", "training_inputs_sha256", "models_sha256",
               "body_predictions_sha256", "bvh_sha256", "final_cache_sha256", "gt_streams", "code_sha256",
               "decoder", "align_tol_cm", "primary", "comparisons")
SUMMARY = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
           "background_false_positive_rate", "onset_latency_median_s")
UP = 1  # BVH is y-up, as in tas_causal.py


def fail(msg):
    raise SystemExit(f"refused, nothing scored: {msg}")


def features(ckpt, pos, names, hand):
    """Rebuild exactly the features `tas_causal.py cv` computes for an unaugmented recording."""
    args = ckpt["args"]
    names = [str(n) for n in names]
    kept = ckpt["kept_names"]
    x = frame_features(pos[:, [names.index(n) for n in kept]].astype(np.float32), UP, kept.index("Hips"),
                       ckpt["kept_parent"], args["decim"], args["abs_root"])
    if args["hand_orient"]:
        h = hand[:: args["decim"]].reshape(len(x), 18) if hand is not None else np.zeros((len(x), 18), np.float32)
        x = np.concatenate([x, h, np.full((len(x), 1), float(hand is not None), np.float32)], 1)
    return (x - ckpt["mu"]) / ckpt["sd"]


def predict(ckpt, x):
    import torch

    a = ckpt["args"]
    model = build_model(ckpt["in_dim"], a["hidden"], a["stages"], a["layers"], a["dropout"],
                        boundary_head=a["boundary_weight"] > 0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        outs, _ = model(torch.tensor(x, dtype=torch.float32).T[None])
        return torch.softmax(outs[-1][0], 0).T.numpy().astype(np.float64)


def model_path(s):
    return f"outputs/tas/r5_hand12_s{s}/model_all12.pt"


def body_path(s):
    return f"outputs/tas/final_all12_s{s}/pred_final.npz"


def body_provenance():
    """The all12 body runs exactly as validated by the first final scorer (claims, receipts, digests).

    Reads JSON metadata only. Returns (final freeze, final cache manifest digest)."""
    raw = (ROOT / "docs/tas_results/final_freeze.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINAL_FREEZE_SHA:
        fail("final_freeze.json is not the pushed first-look freeze")
    final = json.loads(raw)
    manifest_path = FINAL_CACHE / "manifest.json"
    if json.loads(manifest_path.read_text())["freeze_sha256"] != FINAL_FREEZE_SHA:
        fail("final cache manifest was not built under the first-look freeze")
    manifest_sha = sha256_file(manifest_path)
    for s in SEEDS:
        validate_run(final, FINAL_FREEZE_SHA, manifest_sha, "all12", s)
    return final, manifest_sha


def check_models(freeze):
    """Every checkpoint must be the frozen hand12 recipe on the frozen inputs."""
    import torch

    ckpts = {}
    for s in SEEDS:
        c = torch.load(ROOT / model_path(s), weights_only=False)
        args = {k: v for k, v in c["args"].items() if k not in RUN_ONLY_ARGS}
        if c["args"]["seed"] != s or args != freeze["train_args"]:
            fail(f"seed {s}: model arguments differ from the frozen recipe")
        if sorted(c["train_recordings"]) != freeze["training_recordings"] or c["input_sha256"] != freeze["training_inputs_sha256"]:
            fail(f"seed {s}: model was trained on different recordings or input files")
        ckpts[s] = c
    return ckpts


def expected_shape(n30, decim):
    return (-(-n30 // decim), BG + 1)


def checked(prob, shape, what):
    if prob.shape != shape or not np.isfinite(prob).all():
        raise RuntimeError(f"{what}: probabilities have shape {prob.shape} (expected {shape}) or are not finite")
    return prob


def probe(ckpts, decim):
    """Before the claim: run every checkpoint (hand present and masked), the frozen decoder and the metrics on
    a slice of a development recording, so a load, inference or scoring failure cannot burn the one shot."""
    z = np.load(ROOT / "data/tas_cache" / f"{PROBE_REC}.npz")
    b = np.load(ROOT / "data/tas_cache_bvh" / f"{PROBE_REC}.npz")
    n = 900
    pos, gt = z["pos"][:n], z["gt"][:n]
    hand = palm_frames(b["pos"][:n], b["names"])
    for s, c in ckpts.items():
        for h in (hand, None):
            p = checked(predict(c, features(c, pos, z["names"], h)), expected_shape(n, decim), f"probe seed {s}")
            pred = decode(p, np.zeros(len(p)), n, DECODER["method"], tuple(DECODER["params"]), decim)
            stream_metrics({PROBE_REC: gt}, {PROBE_REC: pred})


def load_freeze(expected):
    raw = FREEZE.read_bytes()  # hash and parse the same bytes
    if hashlib.sha256(raw).hexdigest() != expected:
        fail("freeze file does not match --freeze-sha256 (use the digest of the pushed freeze)")
    freeze = json.loads(raw)
    exact = {
        "keys": (sorted(freeze), sorted(FREEZE_KEYS)),
        "kind": (freeze["kind"], "tas_hand_check_freeze"),
        "recordings": (freeze["recordings"], RECS),
        "seeds": (freeze["seeds"], SEEDS),
        "final freeze": (freeze["final_freeze_sha256"], FINAL_FREEZE_SHA),
        "models": (sorted(freeze["models_sha256"]), sorted(model_path(s) for s in SEEDS)),
        "body predictions": (sorted(freeze["body_predictions_sha256"]), sorted(body_path(s) for s in SEEDS)),
        "bvh": (sorted(freeze["bvh_sha256"]), RECS),
        "final cache": (sorted(freeze["final_cache_sha256"]), RECS),
        "gt streams": (sorted(freeze["gt_streams"]["sha256"]), RECS),
        "code": (sorted(freeze["code_sha256"]), sorted(CODE)),
        "decoder": (freeze["decoder"], DECODER),
        "alignment tolerance": (freeze["align_tol_cm"], ALIGN_TOL_CM),
        "hand-orient cache": (freeze["train_args"].get("hand_orient"), "data/tas_cache_bvh"),
        "training fold": (freeze["train_args"].get("folds"), "all12"),
        "hand recordings": (sorted(freeze["training_inputs_sha256"].get("hand", {})), HAND_RECS),
    }
    if bad := [k for k, (a, b) in exact.items() if a != b]:
        fail(f"freeze does not pin the approved check: {bad}")
    checks = {**freeze["code_sha256"], **freeze["models_sha256"], **freeze["body_predictions_sha256"],
              **{f"data/InHARD/Online/Skeleton/{r}.bvh": d for r, d in freeze["bvh_sha256"].items()},
              **{str((FINAL_CACHE / f"{r}.npz").relative_to(ROOT)): d for r, d in freeze["final_cache_sha256"].items()},
              **{f"{freeze['gt_streams']['dir']}/{r}.npz": d for r, d in freeze["gt_streams"]["sha256"].items()}}
    for rel, digest in checks.items():
        if not (ROOT / rel).is_file() or sha256_file(ROOT / rel) != digest:
            fail(f"{rel} differs from the freeze")
    return freeze


def main():
    import torch

    from har import bvh
    from har.prepare_data import OUT_FPS

    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-sha256", required=True)
    args = ap.parse_args()
    for p in (CLAIM, REPORT):
        if p.exists():
            fail(f"{p} exists: this check runs once")
    freeze = load_freeze(args.freeze_sha256)
    recs, seeds = RECS, SEEDS
    _, manifest_sha = body_provenance()
    if manifest_sha != freeze["final_manifest_sha256"]:
        fail("final cache manifest differs from the freeze")
    ckpts = check_models(freeze)
    decim = freeze["train_args"]["decim"]
    try:
        probe(ckpts, decim)
    except Exception as exc:  # noqa: BLE001
        fail(f"pre-claim probe failed: {exc!r}")
    # Claim before any final array is read: from here on, an error is recorded, not retried.
    with open(CLAIM, "x") as h:
        json.dump({"freeze_sha256": args.freeze_sha256, "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, h)
    report = {"freeze_sha256": args.freeze_sha256, "label": "second look at the final subjects", "status": "aborted"}
    try:
        gts, probs, align = {}, {"hand12": {}, "masked": {}, "body": {}}, {}
        body = {s: np.load(ROOT / f"outputs/tas/final_all12_s{s}/pred_final.npz") for s in seeds}
        for r in recs:
            gts[r] = np.load(ROOT / freeze["gt_streams"]["dir"] / f"{r}.npz")["gt"]
            z = np.load(FINAL_CACHE / f"{r}.npz")
            pos, names = z["pos"], [str(n) for n in z["names"]]
            tail = len(gts[r]) - len(pos)
            if not 0 <= tail <= 29 or not np.array_equal(z["gt"], gts[r][: len(pos)]):
                raise RuntimeError(f"{r}: final cache is not a prefix of the scoring stream (tail {tail})")
            mocap = bvh.load(str(ROOT / f"data/InHARD/Online/Skeleton/{r}.bvh"))
            step = max(1, round((1.0 / mocap.frame_time) / OUT_FPS))
            raw = mocap.world_positions()[::step].astype(np.float32)[: len(pos)]
            bnames = list(mocap.joint_names)
            if len(raw) != len(pos):
                raise RuntimeError(f"{r}: BVH is shorter than the final cache")
            # The window cache is the BVH up to one constant translation (same check as in training).
            worst = aligned_prefix(pos, names, raw, bnames)
            align[r] = {"max_residual_cm": worst, "tail_held": tail}
            if worst > freeze["align_tol_cm"]:
                raise RuntimeError(f"{r}: BVH and final cache are not frame-aligned (residual {worst:.2f} cm)")
            hand = palm_frames(raw, bnames)
            if not np.isfinite(hand).all():
                raise RuntimeError(f"{r}: non-finite palm frames")
            shape = expected_shape(len(pos), decim)
            for s, c in ckpts.items():
                # Round to float16 like the saved body probabilities, so all arms are decoded alike.
                for arm, h in (("hand12", hand), ("masked", None)):
                    p = predict(c, features(c, pos, names, h)).astype(np.float16).astype(np.float64)
                    probs[arm].setdefault(r, []).append(checked(p, shape, f"{arm} seed {s} {r}"))
                probs["body"].setdefault(r, []).append(
                    checked(body[s][f"prob15_{r}"].astype(np.float64), shape, f"body seed {s} {r}"))
        method, params = freeze["decoder"]["method"], tuple(freeze["decoder"]["params"])
        res = {}
        for arm, pr in probs.items():
            ens = {r: np.mean(pr[r], 0) for r in recs}
            for dec, (m, p) in {"raw": ("argmax", ()), "primary": (method, params)}.items():
                pred = {r: decode(ens[r], np.zeros(len(ens[r])), len(gts[r]), m, p, decim) for r in recs}
                pooled = stream_metrics(gts, pred)
                res.setdefault(arm, {})[dec] = {
                    "pooled": {k: pooled[k] for k in SUMMARY} | {"per_class_f1": pooled["per_class_f1"]},
                    "by_recording": {r: {k: v[k] for k in SUMMARY} for r, v in
                                     ((r, stream_metrics({r: gts[r]}, {r: pred[r]})) for r in recs)}}
        paired = {}
        for a, b in (("hand12", "body"), ("hand12", "masked")):
            for k in ("frame_macro_f1", "target_macro_f1", "edit_score", "f1_50", "background_false_positive_rate"):
                d = [res[a]["primary"]["by_recording"][r][k] - res[b]["primary"]["by_recording"][r][k] for r in recs]
                paired.setdefault(f"{a}-{b}", {})[k] = {"mean_delta": float(np.mean(d)), "per_recording": d}
        report.update(status="scored", alignment=align, arms=res, paired=paired,
                      pooled_delta={f"{a}-{b}": {k: res[a]["primary"]["pooled"][k] - res[b]["primary"]["pooled"][k]
                                                 for k in SUMMARY if res[a]["primary"]["pooled"][k] is not None
                                                 and res[b]["primary"]["pooled"][k] is not None}
                                    for a, b in (("hand12", "body"), ("hand12", "masked"))})
    except Exception as exc:  # noqa: BLE001 - recorded in the write-once report, then re-raised
        report["error"] = repr(exc)
        raise
    finally:
        with open(REPORT, "x") as h:
            json.dump(report, h, indent=2, default=float)
    for arm in res:
        print(f"{arm:7s}", " ".join(f"{k[:10]}={res[arm]['primary']['pooled'][k]:.4f}" for k in SUMMARY
                                    if res[arm]["primary"]["pooled"][k] is not None))
    print(json.dumps(report["pooled_delta"], indent=1))
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
