#!/bin/bash
# Round 6a screens on the causal-normalisation recipe (r5_rncausal is the paired baseline), seed-interleaved.
# pl: transductive self-training on ensemble pseudo-labels; bone: bone-length augmentation;
# lead2: anticipatory targets (2 model frames = 0.13 s); ep15: shorter training (overfitting check).
cd ~/Developer/HAR/r6code || exit 1
export PYTHONPATH=src
until grep -q WITHIN_DONE ../outputs/tas/r6/within.log; do sleep 20; done
T=outputs/tas/r5_rncausal_s0+outputs/tas/r5_rncausal_s1+outputs/tas/r5_rncausal_s2
for s in 0 1 2; do
  for v in pl bone lead2 ep15; do
    [ -f ../outputs/tas/r6/skip_$v ] && continue
    case $v in
      pl) extra="--pseudo $T";;
      bone) extra="--bone-aug 0.08";;
      lead2) extra="--label-lead 2";;
      ep15) extra="--epochs 15";;
    esac
    out=outputs/tas/r6_${v}_s$s
    [ -f $out/pred_calib.npz ] || .venv/bin/python scripts/tas_causal.py cv --out $out --folds f1,f2,f3,f4,calib --seed $s --smooth 0.3 --holdout-calib --rec-norm causal $extra
    echo "FINISHED $v s$s"
  done
done
echo R6A_DONE
