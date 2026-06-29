#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

if [[ ! -f data/processed_xsubject/val.npz ]]; then
  "$PY" -m har.prepare_data --split xsubject
fi

for split in official xsubject; do
  if [[ "$split" == official ]]; then
    data_dir=data/processed
  else
    data_dir=data/processed_xsubject
  fi
  for seed in 0 1 2; do
    run=outputs/phase0/${split}_s${seed}
    if [[ -f "$run/report.json" ]]; then
      echo "skip $run"
    else
      "$PY" -m har.train --data "$data_dir" --out "$run" --epochs 60 --seed "$seed"
      "$PY" -m har.evaluate --data "$data_dir" --run "$run" --quick
    fi
  done
  "$PY" -m har.aggregate \
    --runs outputs/phase0/${split}_s0 outputs/phase0/${split}_s1 outputs/phase0/${split}_s2 \
    --out outputs/phase0/${split}_summary.json
done

"$PY" -m har.compare \
  --run-a outputs/phase0/official_s0 \
  --run-b outputs/phase0/official_s1 \
  --out outputs/phase0/mcnemar_seed_noise.json
