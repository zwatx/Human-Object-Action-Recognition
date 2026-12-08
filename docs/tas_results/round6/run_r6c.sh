#!/bin/bash
# Round 6c: enrolment from the session's action order only (forced alignment of out-of-fold posteriors).
cd ~/Developer/HAR/r6ccode || exit 1
export PYTHONPATH=src
if pmset -g ps | head -1 | grep -q "AC Power"; then caffeinate -i -s -w $$ & fi
until grep -q "R6B_DONE" ../outputs/tas/r6/r6b.log; do sleep 20; done
T=outputs/tas/r5_rncausal_s0+outputs/tas/r5_rncausal_s1+outputs/tas/r5_rncausal_s2
for s in ${1:-0}; do
  out=outputs/tas/r6_entrall_s$s
  [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal --enrol tr:all --pseudo $T
  echo "FINISHED trall s$s"
done
echo R6C_DONE
