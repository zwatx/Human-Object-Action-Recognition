#!/bin/bash
# After round 5b: install the reviewed scripts, then train hand12 (all 12 subjects, hand rotation) x3 seeds.
cd ~/Developer/HAR; export PYTHONPATH=src
until grep -q ROUND5B_DONE outputs/tas/r5/round5b.log; do sleep 30; done
cp r5code/scripts/tas_causal.py r5code/scripts/tas_decode.py r5code/scripts/tas_final.py r5code/scripts/tas_hand_check.py scripts/
for s in 0 1 2; do
  .venv/bin/python scripts/tas_causal.py cv --folds all12 --hand-orient data/tas_cache_bvh --smooth 0.3 --save-model --seed $s --out outputs/tas/r5_hand12_s$s
done
echo HAND12_DONE
