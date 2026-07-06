#!/usr/bin/env bash
# Phase 9 group A seed-0 sweep (docs/post_phase8_execution_plan.md Step C).
# Closed grid R1-R5, E1, A1, A2, D1 per dataset + T1 (eval-only TTA on the
# existing factorized s0 checkpoints). Selection happens outside this script.
# Usage: scripts/run_phase9_sweep.sh [ikea|inhard|tta]  (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

train_one() {  # train_one <data> <rgb> <out> <extra flags...>
  local data=$1 rgb=$2 run=$3; shift 3
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data "$data" --out "$run" --epochs 60 --seed 0 \
      --rgb-features "$rgb" --factorized-head "$@"
    "$PY" -m har.evaluate --data "$data" --run "$run" --quick
  fi
}

sweep() {  # sweep <prefix> <data> <rgb> <augfmt>
  local p=$1 data=$2 rgb=$3 augfmt=$4
  train_one "$data" "$rgb" "outputs/phase9/${p}_r1_s0" --lr 0.025
  train_one "$data" "$rgb" "outputs/phase9/${p}_r2_s0" --lr 0.1
  train_one "$data" "$rgb" "outputs/phase9/${p}_r3_s0" --weight-decay 5e-4
  if [[ ! -f "outputs/phase9/${p}_r4_s0/report.json" ]]; then
    "$PY" -m har.train --data "$data" --out "outputs/phase9/${p}_r4_s0" --epochs 90 --seed 0 \
      --rgb-features "$rgb" --factorized-head
    "$PY" -m har.evaluate --data "$data" --run "outputs/phase9/${p}_r4_s0" --quick
  else echo "skip outputs/phase9/${p}_r4_s0"; fi
  train_one "$data" "$rgb" "outputs/phase9/${p}_r5_s0" --lr 0.1 --warmup-epochs 5
  train_one "$data" "$rgb" "outputs/phase9/${p}_e1_s0" --ema 0.999
  train_one "$data" "$rgb" "outputs/phase9/${p}_a1_s0" --augment light --augment-format "$augfmt"
  train_one "$data" "$rgb" "outputs/phase9/${p}_a2_s0" --augment medium --augment-format "$augfmt"
  train_one "$data" "$rgb" "outputs/phase9/${p}_d1_s0" --duration-feature
}

what=${1:-all}
if [[ $what == ikea || $what == all ]]; then
  sweep ikea data/ikea_asm/processed data/ikea_asm/processed/rgb_dinov2.npz 2dconf
fi
if [[ $what == inhard || $what == all ]]; then
  sweep inhard data/processed_xsubject data/processed_xsubject/rgb_dinov2.npz 3d
fi
if [[ $what == tta || $what == all ]]; then
  # T1: eval-only TTA on the current final s0 checkpoints (writes *_tta files)
  "$PY" -m har.evaluate --data data/ikea_asm/processed --run outputs/phase6/factorized_dinov2_s0 --quick --tta
  "$PY" -m har.evaluate --data data/processed_xsubject --run outputs/phase7/factorized_dinov2_s0 --quick --tta
fi
echo "PHASE9 SWEEP DONE ($what)"
