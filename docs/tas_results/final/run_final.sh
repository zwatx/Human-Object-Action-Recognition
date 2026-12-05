#!/bin/bash
# One-shot final runs (freeze 2b892392ca7ff3919e743162fc836de95a36da216364caa2cc7936409dd50cb9). Each (variant, seed) runs once; never rerun.
cd ~/Developer/HAR; export PYTHONPATH=src; P=.venv/bin/python
run() { $P scripts/tas_causal.py cv --folds final --open-final --smooth 0.3 --variant $1 --seed $2 --out outputs/tas/final_$1_s$2 --freeze-sha256 2b892392ca7ff3919e743162fc836de95a36da216364caa2cc7936409dd50cb9 > outputs/tas/final_logs/$1_s$2.log 2>&1; }
run fit8 0 & run all12 0 & wait
run fit8 1 & run all12 1 & wait
run fit8 2 & run all12 2 & wait
echo FINAL_RUNS_DONE
