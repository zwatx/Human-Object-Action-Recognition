# Phase 6 — Verb-protected (factorized) fusion: 3 of 4 gates pass; gate 1 misses by 0.25

*2026-07-03. Executed per `docs/phase6_plan.md` (gates pre-registered before
training). IKEA ASM, 3 seeds, same data/optimizer as Phase 4.*

## Verdict

**The factorized head reverses fusion's cross-verb regression and beats
Phase 4 fusion on top-1 — on every seed, not just the mean.** Composing
`log p(family | fused) + log p(object | family, fused)` (families = verb
groups + singletons for ungrouped classes; `--factorized-head`) brings
cross-verb errors back to a level statistically indistinguishable from
the baseline (14.8 ± 0.6 vs 16.0 ± 1.2; seed-0 paired event test p=0.80 —
"restored", not "improved"), lifts pooled verb recall 67.6 → 69.9 →
**76.3**, and adds +3.9 top-1 over concat fusion. Same-verb confusion is
preserved on the seed-0 paired test (b=c=20, p=1.0) but the 3-seed mean,
8.3 ± 0.8% (8.25 unrounded), misses the pre-registered ≤ 8.0% point target —
gate 1 is honestly a narrow MISS. Step 3 (temporal attention over crops) is **not
triggered** — gate 2 resolved without it.

## Gate scorecard (3 seeds, mean ± population std; paired tests are seed-0)

| gate | target | factorized result | verdict |
|---|---|---|---|
| 1 same-verb confusion | ≤ 8% pooled | 8.3 ± 0.8 (mean 8.25; fusion 7.2 ± 0.6); seed-0 paired confusion-event vs fusion b=20/c=20, p=1.0 | **MISS by 0.25** on the pre-registered threshold; unchanged vs fusion on the seed-0 paired test |
| 2 cross-verb | ≤ 16%, or sig. < 19.5% | **14.8 ± 0.6**; seed-0 event McNemar vs fusion p=3.1e-5, vs baseline p=0.80 (restored, not improved) | pass |
| 3 top-1 | ≥ 61–63% | **66.9 ± 1.4** (fusion 63.0 ± 2.0); beats fusion on every seed; seed-0 overall McNemar vs fusion p=0.013 | pass |
| 4 shuffled control | must not reproduce the object-cue gain | confusion 20.9 ± 2.0 (does not reproduce; worse than baseline's 19.0, seed-0 event p=0.011). Top-1 53.6 ± 2.8 does sit above baseline 51.0 (pooled exact-label p=7e-4) — the regularization bump, as in Phase 5 B1 | pass (narrow claim: the object-cue mechanism does not survive shuffling) |

Full metrics (Phase 4 baseline / Phase 4 fusion / Phase 6 factorized):
top-1 51.0 / 63.0 / **66.9**; macro-F1 0.225 / 0.373 / **0.394**;
same-verb confusion 19.0 / 7.2 / 8.3; cross-verb 16.0 / 19.5 / **14.8**;
pooled verb recall 67.6 / 69.9 / **76.3**.

## Mechanism (descriptive, transition table fusion → factorized)

`outputs/phase6/transitions_fusion_to_factorized.json`: the align leak
closes — pick up → align errors fall 17.3 → 6.9% (baseline level was
5.1%), and pick-up correct rises 60.3 → 71.2% — consistent with the
family bottleneck doing what the plan predicted: part evidence can no
longer buy per-class logit mass across a family boundary. These
per-family transition rates and subgroup p-values are descriptive /
exploratory (uncorrected); the inferential claims are the pooled paired
tests in the scorecard.

## Honest notes

1. **Within-family confusion ticks up where cross-verb mass returns**:
   pick up same-family-wrong-object 12.3 → 14.0% — clips forced back into
   the right family land on the wrong object some of the time. Net
   strongly positive (pick-up exact-label 0.605 → 0.744, p=1.1e-14).
2. **Attach degrades slightly** (0.552 → 0.531, p=0.76, n=145; attach →
   pick up rises 12.4 → 19.1%) — still the occlusion-limited family; no
   family-head fix can supply an invisible part.
3. **Shuffled control under the factorized head is *worse* than baseline
   on confusion** (19.0 → 20.9; seed-0 event p=0.011): with wrong-segment
   features the object head must pick within-family from noise. The
   regularization bump on pooled exact-label persists (p=7e-4), as in
   Phase 5 B1 — gate 4's claim is scoped to the mechanism, not to
   "no gain anywhere".
4. **Gate 1 is a miss, reported as such.** The pre-registered rule is a
   hard ≤ 8.0% threshold with no paired-test escape hatch; the 3-seed
   mean is 8.25%. The seed-0 paired test (zero net movement vs fusion,
   b=c=20) supports "confusion preserved" as a *description*, not a gate
   pass. If gate 1 must pass as written, the honest options are more
   seeds (the miss is within 1σ of the target) or accepting the trade
   explicitly.

## Artifacts & reproduction

`outputs/phase6/`: factorized_dinov2_s{0,1,2}, factorized_shuffled_s{0,1,2},
both summaries, mcnemar_factorized_vs_{baseline,fusion}.json,
mcnemar_factorized_shuffled_vs_baseline.json,
transitions_fusion_to_factorized.json, cross_verb_transitions.json (step 1).

```bash
scripts/run_phase6.sh   # trains all 6 runs, aggregates, compares, transitions
```

Implementation: `src/har/model.py` (`load_class_families`, factorized head,
composed log-probs drop into the existing CE/argmax paths),
`har.compare` gained `pooled_cross_verb_event`. Implemented by gpt-5.5
codex per model routing; reviewed + MPS-verified by Fable; trained on MPS
(~10 s/epoch).

## Paper implication (decision pending)

This upgrades the method claim: same recipe, one architectural sentence
("the classifier is factorized over verb families"), and the H3 caveat is
substantially addressed — cross-verb is restored to a level
indistinguishable from baseline (not improved past it) while top-1 gains
+15.9 over the skeleton baseline and +3.9 over concat fusion (every
seed). The verb-recall gain (67.6 → 76.3) is the strongest new
mechanism-consistent number. Whether to fold Phase 6 into the WACV draft
or hold it for the ICRA swing is Zachary's call with the advisor.
*[Update 2026-07-04: resolved — Phase 7 (`docs/phase7_results.md`) passed
the pre-registered transfer check and draft v2 folds the factorized head in
as the final model. Confusion figures in this doc were corrected from
8.2 to 8.3 (mean 8.2516; the original rounding was wrong).]*
