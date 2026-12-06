#!/bin/bash
# Round 5c: causal running normalisation + partial hand rotation (combined), 3 seeds.
cd ~/Developer/HAR; export PYTHONPATH=src
for s in 0 1 2; do
  .venv/bin/python scripts/tas_causal.py cv --out outputs/tas/r5_combo_s$s --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal --hand-orient data/tas_cache_bvh
done
echo COMBO_DONE
