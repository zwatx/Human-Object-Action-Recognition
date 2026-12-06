"""Write docs/tas_results/hand_check_freeze.json on the Mac. Reads metadata and file bytes only; no final-subject
values are decoded.

Run from the repo root after the three hand12 models are trained:
    PYTHONPATH=src python docs/tas_results/hand_check/make_hand_check_freeze.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import torch  # noqa: E402
from tas_causal import ALIGN_TOL_CM, SELECTION_CACHE, dev_recordings, selection_recordings, sha256_file  # noqa: E402
from tas_hand_check import (  # noqa: E402
    CODE, DECODER, FINAL_FREEZE_SHA, HAND_RECS, RECS, RUN_ONLY_ARGS, SEEDS, body_path, body_provenance, model_path,
)


def sha(rel):
    return sha256_file(ROOT / rel)


# The approved hand12 recipe: control settings (s2_smooth03) + hand rotation, trained once on all 12 subjects.
TRAIN_ARGS = {
    "cmd": "cv", "cache": "data/tas_cache", "extra_cache": None, "pretrain_epochs": 0, "holdout_calib": False,
    "open_selection": False, "open_final": False, "variant": None, "freeze_sha256": None, "folds": "all12",
    "train_set": "all_fit", "drop_subjects": None, "fingers": False, "decim": 2, "hidden": 96, "stages": 3,
    "layers": 11, "dropout": 0.3, "epochs": 40, "steps_per_epoch": 25, "batch": 8, "crop": 1800, "lr": 0.002,
    "weight_decay": 0.01, "smooth": 0.3, "boundary_weight": 0.0, "boundary_radius": 2, "class_weight_power": 0.5,
    "yaw_aug": 25.0, "abs_root": False, "jitter": 2.0, "anchor": "none", "rec_norm": "none",
    "hand_orient": "data/tas_cache_bvh", "hand_drop": 0.25, "save_model": True,
}

final, manifest_sha = body_provenance()  # first-look claims/receipts for the all12 body runs
manifest = json.loads((ROOT / "data/tas_cache_final/manifest.json").read_text())
if set(RECS) - set(final["evaluation_recordings"]):
    raise SystemExit("recordings are not final recordings")
cache = {r: sha(f"data/tas_cache_final/{r}.npz") for r in RECS}
if any(cache[r] != manifest["recordings_sha256"][r] for r in RECS):
    raise SystemExit("final cache differs from its manifest")
gt_dir = final["gt_streams"]["dir"]
gt = {r: sha(f"{gt_dir}/{r}.npz") for r in RECS}
if any(gt[r] != final["gt_streams"]["sha256"][r] for r in RECS):
    raise SystemExit("ground-truth streams differ from the final freeze")

# Training inputs: the same dev/selection files the first look used, plus the 15 raw-BVH hand files.
training = sorted(dev_recordings() + selection_recordings())
body_inputs = {**final["dev_cache_sha256"], **final["selection_cache_sha256"]}
if sorted(body_inputs) != training:
    raise SystemExit("first-look freeze does not cover the 12-subject training set")
for r in training:
    src = SELECTION_CACHE / f"{r}.npz" if r in final["selection_cache_sha256"] else ROOT / "data/tas_cache" / f"{r}.npz"
    if sha256_file(src) != body_inputs[r]:
        raise SystemExit(f"{r}: training input differs from the first-look freeze")
hand_inputs = {p.stem: sha256_file(p) for p in sorted((ROOT / "data/tas_cache_bvh").glob("*.npz"))}
if sorted(hand_inputs) != HAND_RECS or set(HAND_RECS) - set(dev_recordings()):
    raise SystemExit("hand cache is not the 15 development raw-BVH recordings")
inputs = {"body": dict(sorted(body_inputs.items())), "hand": hand_inputs}
for s in SEEDS:
    c = torch.load(ROOT / model_path(s), weights_only=False)
    args = {k: v for k, v in c["args"].items() if k not in RUN_ONLY_ARGS}
    if c["args"]["seed"] != s or args != TRAIN_ARGS:
        raise SystemExit(f"seed {s}: model args differ from the recipe: "
                         f"{ {k: (args.get(k), TRAIN_ARGS.get(k)) for k in set(args) | set(TRAIN_ARGS) if args.get(k) != TRAIN_ARGS.get(k)} }")
    if sorted(c["train_recordings"]) != training or c["input_sha256"] != inputs:
        raise SystemExit(f"seed {s}: model training inputs differ from the frozen files")

freeze = {
    "kind": "tas_hand_check_freeze",
    "decision": ("Second look at the protected final subjects, approved by the project owner on 2026-12-05: "
                 "does the mocap suit's hand rotation help? Fixed before any final array is read; run once, "
                 "reported whatever the result. Labelled a second look: the final subjects were opened once "
                 "before (final_freeze.json)."),
    "recordings": RECS,
    "seeds": SEEDS,
    "final_freeze_sha256": FINAL_FREEZE_SHA,
    "final_manifest_sha256": manifest_sha,
    "train_args": TRAIN_ARGS,
    "training_recordings": training,
    "training_inputs_sha256": inputs,
    "models_sha256": {model_path(s): sha(model_path(s)) for s in SEEDS},
    "body_predictions_sha256": {body_path(s): sha(body_path(s)) for s in SEEDS},
    "bvh_sha256": {r: sha(f"data/InHARD/Online/Skeleton/{r}.bvh") for r in RECS},
    "final_cache_sha256": cache,
    "gt_streams": {"dir": gt_dir, "sha256": gt},
    "code_sha256": {p: sha(p) for p in CODE},
    "decoder": DECODER,
    "align_tol_cm": ALIGN_TOL_CM,
    "primary": ("hand12 vs body (the scored all12 models), 3-seed mean + decoder, pooled over the 4 recordings "
                "and paired by recording: target macro-F1 and frame macro-F1; also edit, F1@50, BG FP"),
    "comparisons": ["hand12 vs body: hand rotation plus retraining",
                    "hand12 vs masked (same models without the hand modality): the effect of supplying it"],
}
(ROOT / "docs/tas_results/hand_check_freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
print("wrote freeze for", RECS)
