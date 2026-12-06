"""Write docs/tas_results/hand_check_freeze.json on the Mac. Hashes files only; reads no final-subject values.

Run from the repo root after the three hand12 models are trained:
    PYTHONPATH=src python docs/tas_results/hand_check/make_hand_check_freeze.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECS = ["P02_R02", "P05_R03", "P07_R01", "P07_R02"]  # final recordings with a local raw BVH
SEEDS = [0, 1, 2]
CODE = ["scripts/tas_causal.py", "scripts/tas_decode.py", "scripts/tas_hand_check.py", "src/har/bvh.py",
        "src/har/online_decoding.py", "src/har/stream_eval.py", "src/har/prepare_data.py"]


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


final = json.loads((ROOT / "docs/tas_results/final_freeze.json").read_text())
manifest = json.loads((ROOT / "data/tas_cache_final/manifest.json").read_text())
if sorted(set(RECS) - set(final["evaluation_recordings"])):
    raise SystemExit("recordings are not final recordings")
cache = {r: sha(f"data/tas_cache_final/{r}.npz") for r in RECS}
if any(cache[r] != manifest["recordings_sha256"][r] for r in RECS):
    raise SystemExit("final cache differs from its manifest")
gt_dir = final["gt_streams"]["dir"]
gt = {r: sha(f"{gt_dir}/{r}.npz") for r in RECS}
if any(gt[r] != final["gt_streams"]["sha256"][r] for r in RECS):
    raise SystemExit("ground-truth streams differ from the final freeze")
freeze = {
    "kind": "tas_hand_check_freeze",
    "decision": ("Second look at the protected final subjects, approved by the project owner on 2026-12-05: "
                 "does the mocap suit's hand rotation help? Fixed before any final array is read; run once, "
                 "reported whatever the result. Labelled a second look: the final subjects were opened once "
                 "before (final_freeze.json)."),
    "recordings": RECS,
    "seeds": SEEDS,
    "models_sha256": {f"outputs/tas/r5_hand12_s{s}/model_all12.pt": sha(f"outputs/tas/r5_hand12_s{s}/model_all12.pt")
                      for s in SEEDS},
    "body_predictions_sha256": {f"outputs/tas/final_all12_s{s}/pred_final.npz":
                                sha(f"outputs/tas/final_all12_s{s}/pred_final.npz") for s in SEEDS},
    "bvh_sha256": {r: sha(f"data/InHARD/Online/Skeleton/{r}.bvh") for r in RECS},
    "final_cache_sha256": cache,
    "gt_streams": {"dir": gt_dir, "sha256": gt},
    "code_sha256": {p: sha(p) for p in CODE},
    "decoder": {"method": "cusum", "params": [0.5, 0.5, 0.0], "source": "final_freeze.json decoder"},
    "max_offset_sd_cm": 2.0,
    "primary": ("hand12 vs body (the scored all12 models), 3-seed mean + decoder, pooled over the 4 recordings "
                "and paired by recording: target macro-F1 and frame macro-F1; also edit, F1@50, BG FP"),
    "comparisons": ["hand12 vs body: hand rotation plus retraining",
                    "hand12 vs masked (same models, hand input hidden): the hand rotation alone"],
}
(ROOT / "docs/tas_results/hand_check_freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
print("wrote freeze for", RECS)
