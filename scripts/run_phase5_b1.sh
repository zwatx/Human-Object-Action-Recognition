#!/usr/bin/env bash
# Phase 5 B1: shuffled-RGB control on IKEA ASM (docs/phase5_plan.html §3).
# Same fusion architecture, wrong-segment embeddings (per-seed permutation).
# Gate: top-1 and pooled same-verb confusion must revert to ~ skeleton baseline.
# Prereq: outputs/phase4 runs and data/ikea_asm/processed/rgb_dinov2.npz exist.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

for seed in 0 1 2; do
  "$PY" scripts/shuffle_rgb_features.py --data data/ikea_asm/processed \
    --model dinov2 --seed "$seed"
done

for seed in 0 1 2; do
  run=outputs/phase5/shuffled_dinov2_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/ikea_asm/processed --out "$run" --epochs 60 --seed "$seed" \
      --rgb-features data/ikea_asm/processed/rgb_dinov2_shuffled_s${seed}.npz
    "$PY" -m har.evaluate --data data/ikea_asm/processed --run "$run" --quick
  fi
done

"$PY" -m har.aggregate \
  --runs outputs/phase5/shuffled_dinov2_s{0,1,2} \
  --out outputs/phase5/shuffled_dinov2_summary.json
"$PY" -m har.compare \
  --run-a outputs/phase4/baseline_s0 \
  --run-b outputs/phase5/shuffled_dinov2_s0 \
  --out outputs/phase5/mcnemar_shuffled_vs_baseline.json
"$PY" -m har.compare \
  --run-a outputs/phase5/shuffled_dinov2_s0 \
  --run-b outputs/phase4/fusion_dinov2_s0 \
  --out outputs/phase5/mcnemar_fusion_vs_shuffled.json

echo "PHASE5 B1 DONE"
