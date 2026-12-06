"""Rehearsal of scripts/tas_hand_check.py on DEVELOPMENT data only (no final file is read).

1. Feature equivalence: the scorer's features()+predict() on a model saved by a short `cv --folds f1
   --hand-orient ... --save-model` run must reproduce that run's saved probabilities (hand present: P03_R03,
   hand absent: P01_R01).
2. End to end: main() with module paths redirected to a temp dir where dev recordings P09_R01/P10_R02 play the
   final recordings (cache copy, ground truth with a 10-frame tail, body probabilities from s2_smooth03 f3).

Run from the repo root after the f1 smoke run exists:
    PYTHONPATH=src:scripts python outputs/tas/r5/hand_smoke.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

import tas_hand_check as m
from tas_causal import palm_frames

T = Path("outputs/tas/r5/hand_smoke")
run = T / "f1run"
ckpt = torch.load(run / "model_f1.pt", weights_only=False)
z = np.load(run / "pred_f1.npz")
for rec in ("P03_R03", "P01_R01"):
    c = np.load(f"data/tas_cache/{rec}.npz")
    hand = None
    if Path(f"data/tas_cache_bvh/{rec}.npz").exists():
        b = np.load(f"data/tas_cache_bvh/{rec}.npz")
        hand = palm_frames(b["pos"][: len(c["pos"])], b["names"])
    p = m.predict(ckpt, m.features(ckpt, c["pos"], c["names"], hand))
    saved = z[f"prob15_{rec}"].astype(np.float64)
    print(rec, "hand" if hand is not None else "no hand", "shape", p.shape, saved.shape,
          "max |diff| %.2e" % np.abs(p - saved).max(), "argmax agree %.4f" % (p.argmax(1) == saved.argmax(1)).mean())

# 2. end to end on fake "final" = dev recordings
fake = ["P09_R01", "P10_R02"]
work = T / "e2e"
shutil.rmtree(work, ignore_errors=True)
(work / "cache").mkdir(parents=True)
(work / "gt").mkdir()
for r in fake:
    shutil.copy(f"data/tas_cache/{r}.npz", work / "cache" / f"{r}.npz")
    g = np.load(f"data/tas_cache/{r}.npz")["gt"]
    np.savez(work / "gt" / f"{r}.npz", gt=np.r_[g, np.full(10, g[-1])])
for s, name in enumerate(("s2_smooth03", "s2_smooth03_s1", "s2_smooth03_s2")):
    f3 = np.load(f"outputs/tas/{name}/pred_f3.npz")
    np.savez(work / f"body_s{s}.npz", **{f"prob15_{r}": f3[f"prob15_{r}"] for r in fake})
m.RECS = fake
m.FINAL_CACHE = (work / "cache").resolve()
m.CLAIM, m.REPORT = (work / "claim.json").resolve(), (work / "report.json").resolve()
m.body_path = lambda s: str((work / f"body_s{s}.npz").resolve())
m.load_freeze = lambda e: {"train_args": {"decim": 2}, "final_manifest_sha256": "x",
                           "gt_streams": {"dir": str((work / "gt").resolve())}, "decoder": m.DECODER,
                           "align_tol_cm": 1.0}
m.body_provenance = lambda: (None, "x")
m.check_models = lambda f: {s: ckpt for s in m.SEEDS}
sys.argv = ["tas_hand_check.py", "--freeze-sha256", "x"]
m.main()
print("claim and report exist:", m.CLAIM.exists(), m.REPORT.exists())
try:
    m.main()
except SystemExit as e:
    print("second run refused:", e)
