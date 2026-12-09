#!/bin/bash
# One-shot test on the final workers P02/P05/P06/P07 (heldout_protocol.md). Run once, from the repository root.
set -e
cd "$(git rev-parse --show-toplevel)"; export PYTHONPATH=src
T="python scripts/tas_fine.py cv --folds final --open-heldout"
W="--heads coarse,fine,op --crop 0 --batch 4"
run() { [ -f "$1/results.json" ] || $T --out "$@"; }  # a finished training is kept, never repeated
for s in 0 1 2; do  # one training at a time: each needs about 9 GB
  { run outputs/tas/r7h_flat_s$s --heads fine --seed $s
    run outputs/tas/r7h_mhfull_s$s $W --seed $s
    run outputs/tas/r7h_mhfulldelay8_s$s $W --delay 8 --seed $s
    run outputs/tas/r7h_mhfullenroldelay8_s$s $W --delay 8 --enrol --seed $s; } >> outputs/tas/r7h_train_s$s.log 2>&1
done
E=outputs/tas/r7/eval_heldout; mkdir -p $E
D="python scripts/tas_fine.py decode --folds final"
ev() { # name variant "seeds" decode-flags...
  local name=$1 v=$2 seeds=$3 runs="" s; shift 3
  for s in $seeds; do runs="$runs outputs/tas/r7h_${v}_s$s"; done
  $D --runs $runs "$@" --tag $name --out $E/$name.json 2>&1 | grep -v Warn > $E/$name.log
}
G="--decoder graph --pows fine=1,op=1 --obs-pow 0.3"
for s in 0 1 2; do
  ev flat_s${s}_argmax flat $s --decoder argmax --pows fine=1
  ev mhfull_s${s}_argmax mhfull $s --decoder argmax
  ev mhfull_s${s}_oracleprim mhfull $s --decoder hier --pows fine=1,coarse=1 --oracle coarse
  ev mhfulldelay8_s${s}_argmax mhfulldelay8 $s --decoder argmax
  ev mhfulldelay8_s${s}_graph8 mhfulldelay8 $s $G --lag 8
  ev mhfulldelay8_s${s}_graph8free mhfulldelay8 $s --decoder graph --pows fine=1 --obs-pow 0.3 --lag 8 --no-order
  ev mhfulldelay8_s${s}_enrolrecs_graph8 mhfulldelay8 $s $G --lag 8 --enrol --enrolled-only
  ev mhfullenroldelay8_s${s}_graph8 mhfullenroldelay8 $s $G --lag 8 --enrol
done
ev mhfulldelay8_e3_graph8 mhfulldelay8 "0 1 2" $G --lag 8
