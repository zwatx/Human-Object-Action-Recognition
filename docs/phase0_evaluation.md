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

> **Metric correction (2026-07-02, `docs/phase3_metric_fix_proposal.md`):** the
> pooled implementation above merged Take and Put-down into one super-group, so
> Take↔Put-down verb swaps were counted as object confusion. Under the corrected
> definition (same-verb only, matching P(correct verb, wrong object)) the
> baseline is: official confusion **9.0 ± 0.3 %** / cross-verb 4.9 ± 0.1 %,
> xsubject confusion **6.7 ± 0.7 %** / cross-verb 6.6 ± 1.5 %; object acc given
> verb 89.7 % / 91.5 %; verb recall 87.9 % / 79.6 %. Finding 2 stands: the
> corrected rate is still split-stable and n≈600. Reports and summaries under
> `outputs/phase0/` were recomputed from saved predictions; the table above
> keeps the original numbers for the historical record (the old value is now
> reported as `takeput_supergroup_confusion_rate`).

## Findings

1. **Subject leakage was worth ~6.7 accuracy points.** The honest cross-subject
   baseline is **76.6%**, not 82.7% (run1). Report both splits, but treat
   xsubject as the number that matters for generalization claims.
2. **Object-identity confusion survives the split fix and is metric-stable.**
   ~1 in 7 take/put clips gets the verb right but the object wrong on *both*
   splits (14.0% / 13.3%), and object-acc-given-verb is split-invariant
   (84.9% vs 84.6%). This confirms Gap 1 is a real, appearance-shaped problem —
   the skeleton carries the verb, not the noun — and it is now measured with
   n≈600 rather than n=12.
3. **Seed noise is exactly as feared.** Official-split seeds span 82.3–84.1%
   (±0.9 pts around the mean); xsubject spans 74.9–78.5%. Any future
   single-seed improvement under ~2 pts is unattributable.
4. **McNemar demo (seed 0 vs seed 1, official):** a 1.3-pt overall accuracy gap
   between two *identical* models is not significant (b=71, c=52, p=0.10);
   the pooled take/put gap of 1.5 pts likewise (p=0.24). See
   `outputs/phase0/mcnemar_seed_noise.json`. Every future A-vs-B claim must
   pass `python -m har.compare --run-a … --run-b …` on the same val set.

## Rules going forward

- Train ≥3 seeds; report mean ± std on **both** splits.
- Judge object-identity progress on the **pooled confusion rate**, never on
  single small classes.
- Back any "model A beats model B" claim with the paired McNemar test
  (overall + pooled rows).
