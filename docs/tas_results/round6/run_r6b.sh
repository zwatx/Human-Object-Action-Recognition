#!/bin/bash
# Round 6b: worker enrolment on the causal-normalisation recipe. Starts after the seed-0 self-training screen of 6a, which it
# then stops (6a seeds 1-2 are re-queued later if a variant survives). Seeds from $1 (default "0").
cd ~/Developer/HAR/r6bcode || exit 1
export PYTHONPATH=src
if pmset -g ps | head -1 | grep -q "AC Power"; then caffeinate -i -s -w $$ & fi
until grep -q "FINISHED pl s0" ../outputs/tas/r6/r6a.log; do sleep 20; done
pkill -f run_r6a.sh; sleep 1; pkill -f "out outputs/tas/r6_(pl|bone|lead2|ep15)_"; sleep 3
for d in ../outputs/tas/r6_pl_s* ../outputs/tas/r6_bone_s* ../outputs/tas/r6_lead2_s* ../outputs/tas/r6_ep15_s*; do [ -f $d/pred_calib.npz ] || rm -rf $d; done
T=outputs/tas/r5_rncausal_s0+outputs/tas/r5_rncausal_s1+outputs/tas/r5_rncausal_s2
for s in ${1:-0}; do
  for v in gtall gt3 plall gt1; do
    case $v in
      gtall) extra="--enrol gt:all";;
      gt3) extra="--enrol gt:3";;
      gt1) extra="--enrol gt:1";;
      plall) extra="--enrol pl:all --pseudo $T";;
    esac
    out=outputs/tas/r6_en${v}_s$s
    [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal $extra
    echo "FINISHED $v s$s"
  done
done
echo R6B_DONE
