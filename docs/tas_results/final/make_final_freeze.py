"""Write docs/tas_results/final_freeze.json on the Mac. Hashes files only; reads no final-subject values."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root / "src"), str(root / "scripts")]
from tas_causal import (  # noqa: E402
    FINAL_WINDOW_FILES, SELECTION_CACHE, dev_recordings, final_recordings, label_sources, selection_recordings,
)


def sha(p):
    return hashlib.sha256((root / p).read_bytes()).hexdigest()


code = ["scripts/tas_causal.py", "scripts/tas_decode.py", "scripts/tas_final.py", "src/har/online_decoding.py",
        "src/har/stream_eval.py", "src/har/protocol.py", "src/har/prepare_data.py"]
# The control runs and the P15/P16 opening are pinned by the committed selection freeze; adopt only
# inputs that still match it.
sel_freeze = json.loads((root / "docs/tas_results/selection_freeze.json").read_text())
sel_manifest = json.loads((SELECTION_CACHE / "manifest.json").read_text())
if sel_manifest["windows_sha256"] != sel_freeze["windows_sha256"]:
    raise SystemExit("selection cache not from the frozen windows")
sel_sha = {r: sha(f"data/tas_cache_selection/{r}.npz") for r in selection_recordings()}
if sel_sha != sel_manifest["recordings_sha256"]:
    raise SystemExit("selection cache differs from its manifest")
repro = {}
for s, name in ((0, "s2_smooth03"), (1, "s2_smooth03_s1"), (2, "s2_smooth03_s2")):
    m = json.loads((root / f"docs/tas_results/{name}.results.json").read_text())["folds"]["calib"]
    repro[str(s)] = {k: m[k] for k in ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1")}
dev = dev_recordings()
dev_sha = {r: sha(f"data/tas_cache/{r}.npz") for r in dev}
if dev_sha != sel_freeze["dev_cache_sha256"]:
    raise SystemExit("development cache differs from the one the controls used")
fit = [r for r in dev if r[:3] not in ("P13", "P14")]
freeze = {
    "kind": "tas_final_freeze",
    "frozen_on": "2026-12-05",
    "decision": ("One-shot evaluation of the frozen causal TAS recipe on the protected final subjects "
                 "P02/P05/P06/P07, approved by the project owner on 2026-12-05. Each (variant, seed) is "
                 "trained and evaluated once; no setting is changed after opening, whatever the result. "
                 "No unopened split remains afterwards."),
    "recipe_source": ("docs/tas_results/README.md, Round 4: 3-seed ensemble of the control recipe "
                      "(s2_smooth03 settings) + CUSUM decoder selected on holdout-calib f1-f4"),
    "cv_args": {
        "cache": "data/tas_cache", "extra_cache": None, "train_set": "all_fit", "fingers": False,
        "holdout_calib": False, "drop_subjects": None, "pretrain_epochs": 0, "open_selection": False,
        "open_final": True, "decim": 2, "hidden": 96, "stages": 3, "layers": 11, "dropout": 0.3,
        "epochs": 40, "steps_per_epoch": 25, "batch": 8, "crop": 1800, "lr": 0.002, "weight_decay": 0.01,
        "smooth": 0.3, "boundary_weight": 0.0, "boundary_radius": 2, "class_weight_power": 0.5,
        "yaw_aug": 25.0, "abs_root": False, "jitter": 2.0, "folds": "final",
    },
    "variants": ["fit8", "all12"],
    "seeds": [0, 1, 2],
    "training_recordings": {
        "fit8": fit,
        "all12": dev + selection_recordings(),
    },
    "evaluation_recordings": final_recordings(),
    "primary_result": "all12, mean of the 3 seeds' probabilities, decoded with `decoder`",
    "comparisons": [
        "all12 vs fit8 (same decoder): effect of 4 more training subjects, paired by recording",
        "fit8 is the recipe compared with B40 on P13/P14 and P15/P16; B40 itself cannot be scored here "
        "because its checkpoints are not available",
    ],
    "reproduction_check": repro,
    "reproduction_check_meaning": ("fit8 trains exactly like the calib-fold controls s2_smooth03{,_s1,_s2}; "
                                   "its P13/P14 re-scoring (truncated frames, raw argmax) should match these "
                                   "values. Not a gate: a mismatch is reported, not acted on."),
    "windows_sha256": {n: sha(f"data/processed_xsubject_t1/{n}") for n in FINAL_WINDOW_FILES},
    "frame_policy": ("Score every recording on the full-length ground-truth stream (gt_streams). TAS streams "
                     "rebuilt from windows end up to 29 frames (<1 s) early; the last causal prediction is held "
                     "over those frames."),
    "dev_cache_sha256": dev_sha,
    "label_sources_sha256": {n: sha(p.relative_to(root)) for n, p in label_sources(root / "data/InHARD").items()},
    "selection_cache_sha256": sel_sha,
    "gt_streams": {"dir": "data/processed_xsubject_phase16/streams",
                   "sha256": {r: sha(f"data/processed_xsubject_phase16/streams/{r}.npz") for r in final_recordings()}},
    "decoder": {
        "method": "cusum", "params": [0.5, 0.5, 0.0],
        "meaning": ("scripts/tas_decode.py cusum: switch label once a class's accumulated log-evidence over the "
                    "current label exceeds 0.5, drift 0.5, no background offset; applied to the 3-seed mean"),
        "selected_by": ("docs/tas_results/round4_decoders.json (grid v2, constrained rule, holdout-calib f1-f4 "
                        "3-seed ensemble)"),
    },
    "secondary_decoder": {"method": "mop", "params": [4, 1.0, 0.0],
                          "meaning": "the decoder frozen for P15/P16; reported for continuity"},
    "known_differences": [
        "fit8 is evaluated on 9 final recordings plus the P13/P14 reproduction check; all12 on the 9 only",
        "this freeze was generated by hashing the final window archive and ground-truth files (bytes only, "
        "no values decoded); the final cache is built once, after this freeze is committed",
    ],
    "run_commands": {
        "prepare": ("PYTHONPATH=src python scripts/tas_causal.py prepare --source windows --open-final "
                    "--cache data/tas_cache_final --freeze-sha256 FREEZE"),
        "train": ("PYTHONPATH=src python scripts/tas_causal.py cv --folds final --open-final --smooth 0.3 "
                  "--variant {fit8,all12} --seed {0,1,2} --out outputs/tas/final_{variant}_s{seed} --freeze-sha256 FREEZE"),
        "score": "PYTHONPATH=src python scripts/tas_final.py --freeze-sha256 FREEZE",
        "FREEZE": "sha256 of this file as committed and pushed",
    },
    "code_sha256": {p: sha(p) for p in code},
}
(root / "docs/tas_results/final_freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
print("wrote freeze;", len(freeze["dev_cache_sha256"]), "dev,", len(sel_sha), "selection,",
      len(freeze["gt_streams"]["sha256"]), "final gt")
