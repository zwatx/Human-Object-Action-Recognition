#!/usr/bin/env bash
# Phase 3: frozen RGB hand-crop embedding fused into ST-GCN.
# Prereq: data/rgb_crops complete (scripts/run_phase3_rgb.py finished).
# Runs: extract+align embeddings, then fusion x {clip, dinov2} x {official,
# xsubject} x 3 seeds, aggregate, and McNemar vs the Phase 0 baseline and the
# Phase 1 balanced control (pre-registered comparison).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

for model in clip dinov2; do
  "$PY" -m har.embed extract --model "$model"
  for data_dir in data/processed data/processed_xsubject; do
    "$PY" -m har.embed align --model "$model" --data "$data_dir"
  done
done

for model in clip dinov2; do
  "$PY" scripts/rgb_probe.py --model "$model"
done

for model in clip dinov2; do
  for split in official xsubject; do
    data_dir=data/processed
    [[ "$split" == xsubject ]] && data_dir=data/processed_xsubject
    for seed in 0 1 2; do
      run=outputs/phase3/${split}_${model}_s${seed}
      if [[ -f "$run/report.json" ]]; then
        echo "skip $run"
      else
        "$PY" -m har.train --data "$data_dir" --out "$run" --epochs 60 --seed "$seed" \
          --rgb-features "$data_dir/rgb_${model}.npz"
        "$PY" -m har.evaluate --data "$data_dir" --run "$run" --quick
      fi
    done
    "$PY" -m har.aggregate \
      --runs outputs/phase3/${split}_${model}_s{0,1,2} \
      --out outputs/phase3/${split}_${model}_summary.json
    "$PY" -m har.compare \
      --run-a outputs/phase0/${split}_s0 \
      --run-b outputs/phase3/${split}_${model}_s0 \
      --out outputs/phase3/mcnemar_${split}_${model}_vs_baseline.json
    "$PY" -m har.compare \
      --run-a outputs/phase1/controls/${split}_balanced_s0 \
      --run-b outputs/phase3/${split}_${model}_s0 \
      --out outputs/phase3/mcnemar_${split}_${model}_vs_balanced.json
  done
done
echo "PHASE3 SWEEP DONE"
