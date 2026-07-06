#!/usr/bin/env bash
# Phase 13 seed-0 sweep (docs/post_phase9_execution_plan.md Step 2, closed grid).
# IKEA rows on the promoted cand. 7 recipe (lr 0.1, warmup 5, wd 5e-4, 90 ep).
# S4's data dir comes from the Step 1b screen decision; pass it as $2.
# Usage: scripts/run_phase13_sweep.sh [ikea|inhard_winner] [s4_data_dir] [winner_flags...]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

IKEA_DATA=data/ikea_asm/processed
IKEA_RGB=data/ikea_asm/processed/rgb_dinov2.npz
C7="--lr 0.1 --warmup-epochs 5 --weight-decay 5e-4 --epochs 90"

train_one() {  # train_one <data> <out> <extra flags...>
  local data=$1 run=$2; shift 2
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data "$data" --out "$run" --seed 0 \
      --rgb-features "$IKEA_RGB" --factorized-head $C7 "$@"
    "$PY" -m har.evaluate --data "$data" --run "$run" --quick
  fi
}

what=${1:-ikea}
if [[ $what == ikea ]]; then
  train_one "$IKEA_DATA" outputs/phase13/ikea_s1_s0 --skeleton-streams joint,bone --stream-format 2dconf
  train_one "$IKEA_DATA" outputs/phase13/ikea_s2_s0 --skeleton-streams joint,vel --stream-format 2dconf
  train_one "$IKEA_DATA" outputs/phase13/ikea_s3_s0 --skeleton-streams joint,bone,vel --stream-format 2dconf
  s4_data=${2:?pass the Step 1b smoothed data dir for S4}
  train_one "$s4_data" outputs/phase13/ikea_s4_s0 --skeleton-streams joint,vel --stream-format 2dconf
  train_one "$IKEA_DATA" outputs/phase13/ikea_g1_s0 --adaptive-graph
fi
if [[ $what == inhard_winner ]]; then
  # winning IKEA config re-run on InHARD's own recipe (3d format, no conf gate)
  shift
  run=outputs/phase13/inhard_winner_s0
  if [[ -f "$run/report.json" ]]; then echo "skip $run"; else
    "$PY" -m har.train --data data/processed_xsubject --out "$run" --seed 0 \
      --rgb-features data/processed_xsubject/rgb_dinov2.npz --factorized-head "$@"
    "$PY" -m har.evaluate --data data/processed_xsubject --run "$run" --quick
  fi
fi
echo "PHASE13 SWEEP DONE ($what)"
