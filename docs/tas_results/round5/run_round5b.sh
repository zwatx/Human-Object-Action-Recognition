#!/bin/bash
# Round 5b: causal running normalisation and partial hand orientation, interleaved by seed.
cd ~/Developer/HAR; export PYTHONPATH=src
for s in 0 1 2; do
  .venv/bin/python scripts/tas_causal.py cv --out outputs/tas/r5_rncausal_s$s --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal
  .venv/bin/python scripts/tas_causal.py cv --out outputs/tas/r5_hand_s$s --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --hand-orient data/tas_cache_bvh
done
echo ROUND5B_DONE
