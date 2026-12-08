#!/bin/bash
# Round 6 diagnostic: seen-worker upper bound (fold "within"), control recipe and causal running normalisation.
cd ~/Developer/HAR/r6code || exit 1
export PYTHONPATH=src
for s in 0 1 2; do
  for v in ctrl rn; do
    extra=""; [ $v = rn ] && extra="--rec-norm causal"
    out=outputs/tas/r6_within_${v}_s$s
    [ -f $out/results.json ] || .venv/bin/python scripts/tas_causal.py cv --folds within --smooth 0.3 --seed $s $extra --out $out
  done
done
echo WITHIN_DONE
