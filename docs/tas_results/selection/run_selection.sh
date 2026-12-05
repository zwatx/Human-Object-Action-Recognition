#!/bin/bash
# One-shot P15/P16 evaluation of the frozen recipe (docs/tas_results/selection_freeze.json, commit 8f64f67).
set -e
cd ~/Developer/HAR
export PYTHONPATH=src
P=.venv/bin/python
$P scripts/tas_causal.py prepare --source windows --open-selection --cache data/tas_cache_selection
for s in 0 1 2; do
  $P scripts/tas_causal.py cv --folds selection --open-selection --smooth 0.3 --seed $s --out outputs/tas/selection_s$s
done
$P scripts/tas_selection.py
echo SELECTION_DONE
