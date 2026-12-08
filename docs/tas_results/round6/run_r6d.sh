#!/bin/bash
# Round 6d: demonstration-budget enrolment (K labelled segments per action), then more seeds for the
# enrolment arms that survived seed 0. Usage: run_r6d.sh "<variant:seed ...>"
cd ~/Developer/HAR/r6dcode || exit 1
export PYTHONPATH=src
if pmset -g ps | head -1 | grep -q "AC Power"; then caffeinate -i -s -w $$ & fi
for job in $1; do
  v=${job%%:*}; s=${job##*:}
  case $v in
    gtall) extra="--enrol gt:all";;
    gt3) extra="--enrol gt:3";;
    gt1) extra="--enrol gt:1";;
    shot1) extra="--enrol shot:1 --enrol-rep 3";;
    shot3) extra="--enrol shot:3 --enrol-rep 3";;
    shot1r1) extra="--enrol shot:1";;
  esac
  out=outputs/tas/r6_en${v}_s$s
  [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal $extra
  echo "FINISHED $v s$s"
done
echo R6D_DONE
