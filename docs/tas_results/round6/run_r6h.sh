#!/bin/bash
# Round 6h: leftover screens on the causal-normalisation recipe (paired baseline r5_rncausal), seed 0 first.
cd ~/Developer/HAR || exit 1
export PYTHONPATH=src
if pmset -g ps | head -1 | grep -q "AC Power"; then caffeinate -i -s -w $$ & fi
for s in ${1:-0}; do
  for v in lead2 bone ep15; do
    case $v in
      bone) extra="--bone-aug 0.08";;
      lead2) extra="--label-lead 2";;
      ep15) extra="--epochs 15";;
    esac
    out=outputs/tas/r6_${v}_s$s
    [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal $extra
    echo "FINISHED $v s$s"
  done
done
echo R6H_DONE
