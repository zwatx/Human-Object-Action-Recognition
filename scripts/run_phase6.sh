#!/usr/bin/env bash
# Phase 6: verb-protected (factorized) fusion on IKEA ASM (docs/phase6_plan.md).
# Gates: same-verb conf <=8%, cross-verb <=16% (or sig. below 19.5%), top-1 >=61,
# shuffled control must still fail. Prereq: Phase 4/5 runs + rgb_dinov2*.npz.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

for seed in 0 1 2; do
  run=outputs/phase6/factorized_dinov2_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/ikea_asm/processed --out "$run" --epochs 60 --seed "$seed" \
      --rgb-features data/ikea_asm/processed/rgb_dinov2.npz --factorized-head
    "$PY" -m har.evaluate --data data/ikea_asm/processed --run "$run" --quick
  fi
done

for seed in 0 1 2; do
  run=outputs/phase6/factorized_shuffled_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/ikea_asm/processed --out "$run" --epochs 60 --seed "$seed" \
      --rgb-features data/ikea_asm/processed/rgb_dinov2_shuffled_s${seed}.npz --factorized-head
    "$PY" -m har.evaluate --data data/ikea_asm/processed --run "$run" --quick
  fi
done

"$PY" -m har.aggregate \
  --runs outputs/phase6/factorized_dinov2_s{0,1,2} \
  --out outputs/phase6/factorized_dinov2_summary.json
"$PY" -m har.aggregate \
  --runs outputs/phase6/factorized_shuffled_s{0,1,2} \
  --out outputs/phase6/factorized_shuffled_summary.json
"$PY" -m har.compare \
  --run-a outputs/phase4/baseline_s0 \
  --run-b outputs/phase6/factorized_dinov2_s0 \
  --out outputs/phase6/mcnemar_factorized_vs_baseline.json
"$PY" -m har.compare \
  --run-a outputs/phase4/fusion_dinov2_s0 \
  --run-b outputs/phase6/factorized_dinov2_s0 \
  --out outputs/phase6/mcnemar_factorized_vs_fusion.json
"$PY" -m har.compare \
  --run-a outputs/phase4/baseline_s0 \
  --run-b outputs/phase6/factorized_shuffled_s0 \
  --out outputs/phase6/mcnemar_factorized_shuffled_vs_baseline.json
"$PY" scripts/verb_transitions.py \
  --data data/ikea_asm/processed \
  --run-a 'outputs/phase4/fusion_dinov2_s{seed}' \
  --run-b 'outputs/phase6/factorized_dinov2_s{seed}' \
  --out outputs/phase6/transitions_fusion_to_factorized.json

echo "PHASE6 DONE"
