#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=src

has_prog() {
  "$PY" -c 'import numpy as np, sys; z=np.load(sys.argv[1]); raise SystemExit(0 if "prog" in z else 1)' "$1"
}

for data_dir in data/processed data/processed_xsubject; do
  split=official
  [[ "$data_dir" == data/processed_xsubject ]] && split=xsubject
  if [[ ! -f "$data_dir/train.npz" ]] || ! has_prog "$data_dir/train.npz"; then
    "$PY" -m har.prepare_data --split "$split"
  fi
done

for seed in 0 1 2; do
  run=outputs/phase1/progress/xsubject_prog_s${seed}
  if [[ -f "$run/report.json" ]]; then
    echo "skip $run"
  else
    "$PY" -m har.train \
      --data data/processed_xsubject \
      --out "$run" \
      --epochs 60 \
      --seed "$seed" \
      --progress-head
    "$PY" -m har.evaluate --data data/processed_xsubject --run "$run" --quick
  fi
done

"$PY" -m har.aggregate \
  --runs \
  outputs/phase1/progress/xsubject_prog_s0 \
  outputs/phase1/progress/xsubject_prog_s1 \
  outputs/phase1/progress/xsubject_prog_s2 \
  --out outputs/phase1/progress/xsubject_prog_summary.json

"$PY" -m har.stream_eval \
  --data data/processed_xsubject \
  --run outputs/phase0/xsubject_s0 \
  --data-root data/InHARD \
  --split xsubject \
  --out outputs/phase1/stream/baseline

"$PY" -m har.stream_eval \
  --data data/processed_xsubject \
  --run outputs/phase1/progress/xsubject_prog_s0 \
  --data-root data/InHARD \
  --split xsubject \
  --out outputs/phase1/stream/progress

for split in official xsubject; do
  if [[ "$split" == official ]]; then
    data_dir=data/processed
  else
    data_dir=data/processed_xsubject
  fi
  for cfg in balanced logitadj; do
    extra=()
    if [[ "$cfg" == balanced ]]; then
      extra+=(--balanced-sampler)
    else
      extra+=(--logit-adjust 1.0)
    fi
    for seed in 0 1 2; do
      run=outputs/phase1/controls/${split}_${cfg}_s${seed}
      if [[ -f "$run/report.json" ]]; then
        echo "skip $run"
      else
        "$PY" -m har.train --data "$data_dir" --out "$run" --epochs 60 --seed "$seed" "${extra[@]}"
        "$PY" -m har.evaluate --data "$data_dir" --run "$run" --quick
      fi
    done
    "$PY" -m har.aggregate \
      --runs \
      outputs/phase1/controls/${split}_${cfg}_s0 \
      outputs/phase1/controls/${split}_${cfg}_s1 \
      outputs/phase1/controls/${split}_${cfg}_s2 \
      --out outputs/phase1/controls/${split}_${cfg}_summary.json
    "$PY" -m har.compare \
      --run-a outputs/phase0/${split}_s0 \
      --run-b outputs/phase1/controls/${split}_${cfg}_s0 \
      --out outputs/phase1/controls/mcnemar_${split}_${cfg}.json
  done
done
