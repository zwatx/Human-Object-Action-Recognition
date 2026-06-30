# Phase 0 — Honest evaluation baseline (2026-07-01)

Fixes the two flaws in the run1 evaluation before any model comparison: the leaky
"official" split and single-run, small-n per-class metrics. All future results
should be reported against the numbers below.

## Setup

- **Splits.** `official` = the vhavard/InHARD S_train/S_val recording split
  (leaky: 8 of 9 val subjects also appear in training; only P02 is unseen).
  `xsubject` = strict cross-subject split, val subjects **P02, P05, P06, P07**
  (1214 clips ≈ 25%; all 13 classes and expert recordings on both sides; P02
  stays unseen as in the official split). Built with
  `python -m har.prepare_data --split xsubject`.
- **Seeds.** 3 seeds per split (0/1/2), 60 epochs, identical hyperparameters to
  run1. Reproduce everything with `scripts/run_phase0.sh` (resumes from
  completed runs). Aggregates: `outputs/phase0/{official,xsubject}_summary.json`.
- **Pooled object-identity metric** (`har.evaluate.object_identity_metrics`):
  over all take/put-X clips (X ∈ screwdriver, measuring rod, component,
  subsystem; val n=608 official / n=527 xsubject) report verb recall
  (predicted class in the same verb group), object accuracy given correct verb,
  and the headline **object confusion rate** = P(correct verb, wrong object).
  This replaces per-class claims on n=12 classes (1 clip = 8.3 acc pts).

## Results (mean ± population std over 3 seeds)

| metric | official (leaky) | cross-subject |
|---|---|---|
| val accuracy | **83.3 ± 0.8 %** | **76.6 ± 1.5 %** |
| macro-F1 | 0.749 ± 0.004 | 0.691 ± 0.018 |
| verb recall (pooled take/put) | 92.8 ± 0.3 % | 86.1 ± 6.3 % |
| object acc given correct verb | 84.9 ± 0.4 % | 84.6 ± 0.6 % |
| **object confusion rate** | **14.0 ± 0.4 %** | **13.3 ± 1.3 %** |

Per-seed accuracies — official: 83.5 / 82.3 / 84.1; xsubject: 74.9 / 78.5 / 76.5.
