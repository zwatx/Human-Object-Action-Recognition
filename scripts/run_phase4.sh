#!/usr/bin/env bash
# Phase 4: IKEA ASM validation of frozen DINOv2 wrist-crop fusion into ST-GCN.
# Prereqs: .venv ready; data downloads handled by har.ikea_prepare and
# scripts/run_phase4_rgb.py. Supports a locally downloaded RGB zip via
# PHASE4_LOCAL_ZIP=/path/to/ikea_asm_dataset_RGB_top.zip or --local-zip <path>.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

local_zip="${PHASE4_LOCAL_ZIP:-}"
if [[ "${1:-}" == "--local-zip" ]]; then
  if [[ $# -lt 2 ]]; then
    echo "usage: scripts/run_phase4.sh [--local-zip /path/to/ikea_asm_dataset_RGB_top.zip]" >&2
    exit 2
  fi
  local_zip="$2"
  shift 2
fi
if [[ $# -ne 0 ]]; then
  echo "usage: scripts/run_phase4.sh [--local-zip /path/to/ikea_asm_dataset_RGB_top.zip]" >&2
  exit 2
fi

if [[ -f data/ikea_asm/processed/train.npz ]]; then
  echo "skip ikea_prepare"
else
  "$PY" -m har.ikea_prepare
fi

if find data/ikea_asm/rgb_crops -mindepth 1 -maxdepth 1 -type d 2>/dev/null | grep -q .; then
  echo "skip phase4 rgb crops"
else
  rgb_args=()
  if [[ -n "$local_zip" ]]; then
    rgb_args+=(--local-zip "$local_zip")
  fi
  "$PY" scripts/run_phase4_rgb.py "${rgb_args[@]}"
fi

"$PY" -m har.embed extract --model dinov2 --crops data/ikea_asm/rgb_crops --out data/ikea_asm/rgb_features
"$PY" -m har.embed align --model dinov2 --features data/ikea_asm/rgb_features --data data/ikea_asm/processed

for seed in 0 1 2; do
  run=outputs/phase4/baseline_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/ikea_asm/processed --out "$run" --epochs 60 --seed "$seed"
    "$PY" -m har.evaluate --data data/ikea_asm/processed --run "$run" --quick
  fi
done

for seed in 0 1 2; do
  run=outputs/phase4/fusion_dinov2_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/ikea_asm/processed --out "$run" --epochs 60 --seed "$seed" \
      --rgb-features data/ikea_asm/processed/rgb_dinov2.npz
    "$PY" -m har.evaluate --data data/ikea_asm/processed --run "$run" --quick
  fi
done

"$PY" -m har.aggregate \
  --runs outputs/phase4/baseline_s{0,1,2} \
  --out outputs/phase4/baseline_summary.json
"$PY" -m har.aggregate \
  --runs outputs/phase4/fusion_dinov2_s{0,1,2} \
  --out outputs/phase4/fusion_dinov2_summary.json
"$PY" -m har.compare \
  --run-a outputs/phase4/baseline_s0 \
  --run-b outputs/phase4/fusion_dinov2_s0 \
  --out outputs/phase4/mcnemar_fusion_vs_baseline.json
"$PY" scripts/rgb_probe.py --model dinov2 \
  --splits ikea=data/ikea_asm/processed \
  --out outputs/phase4/rgb_probe_dinov2.json

echo "PHASE4 SWEEP DONE"
