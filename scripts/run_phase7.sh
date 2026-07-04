#!/usr/bin/env bash
# Phase 7: factorized fusion replication on InHARD xsubject (docs/phase7_plan.md).
# Gates pre-registered: same-verb conf <=5.5%, cross-verb <=6.6% (or sig. below
# fusion), top-1 >=82.0 and not sig. below fusion. No shuffled control (scoped).
# Prereqs: outputs/phase0/xsubject_s0, outputs/phase3/xsubject_dinov2_s0,
# data/processed_xsubject/{rgb_dinov2.npz,verb_groups.json}.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

for seed in 0 1 2; do
  run=outputs/phase7/factorized_dinov2_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train --data data/processed_xsubject --out "$run" --epochs 60 --seed "$seed" \
      --rgb-features data/processed_xsubject/rgb_dinov2.npz --factorized-head
    "$PY" -m har.evaluate --data data/processed_xsubject --run "$run" --quick
  fi
done

"$PY" -m har.aggregate \
  --runs outputs/phase7/factorized_dinov2_s{0,1,2} \
  --out outputs/phase7/factorized_dinov2_summary.json
"$PY" -m har.compare \
  --run-a outputs/phase0/xsubject_s0 \
  --run-b outputs/phase7/factorized_dinov2_s0 \
  --out outputs/phase7/mcnemar_factorized_vs_baseline.json
"$PY" -m har.compare \
  --run-a outputs/phase3/xsubject_dinov2_s0 \
  --run-b outputs/phase7/factorized_dinov2_s0 \
  --out outputs/phase7/mcnemar_factorized_vs_fusion.json

echo "PHASE7 DONE"
