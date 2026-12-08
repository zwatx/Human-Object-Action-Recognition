#!/bin/bash
# Round 6d: demonstration-budget enrolment (K labelled segments per action), then more seeds for the
# enrolment arms that survived seed 0. Usage: run_r6d.sh "<variant:seed ...>"
cd ~/Developer/HAR/r6fcode || exit 1
export PYTHONPATH=src
if pmset -g ps | head -1 | grep -q "AC Power"; then caffeinate -i -s -w $$ & fi
while pgrep -f "tas_causal.py cv" >/dev/null; do sleep 20; done  # a run left by an earlier chain
for job in $1; do
  v=${job%%:*}; s=${job##*:}
  case $v in
    gtall) extra="--enrol gt:all";;
    gt3) extra="--enrol gt:3";;
    gt1) extra="--enrol gt:1";;
    shot1) extra="--enrol shot:1 --enrol-rep 3";;
    shot3) extra="--enrol shot:3 --enrol-rep 3";;
    trshot1) extra="--enrol trshot:1 --enrol-rep 3 --pseudo outputs/tas/r6_enshot1_s0+outputs/tas/r6_enshot1_s1+outputs/tas/r6_enshot1_s2";;
    xA) extra="--enrol gt:all --enrol-subjects P01,P04,P09,P11,P14";;  # first subject of each fold only
    xB) extra="--enrol gt:all --enrol-subjects P03,P08,P10,P12";;      # second subject of each fold only
  esac
  out=outputs/tas/r6_en${v}_s$s
  [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal $extra
  echo "FINISHED $v s$s"
done
echo R6D_DONE
