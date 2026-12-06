#!/bin/bash
# Round 5 oracle screen: anchor and per-recording normalisation, interleaved by seed.
cd ~/Developer/HAR; export PYTHONPATH=src
for s in 0 1 2; do
  .venv/bin/python scripts/tas_causal.py cv --out outputs/tas/r5_anchor_s$s --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --anchor oracle
  .venv/bin/python scripts/tas_causal.py cv --out outputs/tas/r5_recnorm_s$s --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm oracle
done
echo SCREEN_DONE
