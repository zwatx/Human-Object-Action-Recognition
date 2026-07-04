# Advisor note — Phase 6 result and one framing decision (2026-07-03)

One page. There is one decision to make; everything else is status.

## The decision

**Should the WACV draft present the Phase 6 factorized head as the final
method, or stay with the simpler Phase 4/5 concat-fusion story?**

My recommendation: fold Phase 6 in, framed as a two-stage result — concat
fusion exposes a cross-verb leak, the factorized head closes it. The draft as
it stands is submittable but knowingly behind the repo's strongest result.

## What Phase 6 did

Same recipe as Phase 4 (IKEA ASM, 3 seeds, frozen DINOv2 hand-crop embeddings
fused into ST-GCN), one architectural change: the classifier is factorized
over verb families — `log p(family | fused) + log p(object | family, fused)`.
Gates were pre-registered before training.

## Scorecard (3 seeds, mean ± population std; paired tests seed-0)

| gate | target | result | verdict |
|---|---|---|---|
| same-verb confusion | ≤ 8.0% | 8.3 ± 0.8 (mean 8.25; concat fusion: 7.2 ± 0.6) | **miss by 0.25** |
| cross-verb errors | ≤ 16%, or sig. < fusion's 19.5% | **14.8 ± 0.6** (p=3.1e-5 vs fusion; indistinguishable from baseline) | pass |
| top-1 | ≥ 61–63% | **66.9 ± 1.4** (fusion 63.0 ± 2.0; beats fusion on every seed) | pass |
| shuffled-RGB control | must not reproduce the object-cue gain | does not reproduce (confusion 20.9 vs baseline 19.0) | pass |

Net vs the skeleton baseline: top-1 51.0 → 66.9, pooled verb recall
67.6 → 76.3, cross-verb restored to baseline level. The one honest cost: the
factorized head gives back ~1 point of same-verb object confusion vs concat
fusion (7.2 → 8.3; mean 8.25), which misses the pre-registered ≤ 8.0%
threshold by 0.25. I propose reporting that miss as-is rather than adding
seeds to chase the threshold.

## What is in flight

- **Phase 7 (gates frozen, runs launching):** the same factorized recipe on InHARD xsubject,
  3 seeds, gates pre-registered in `docs/phase7_plan.md` before training.
  This closes the "identical recipe on both datasets" loop. All outcomes are
  reportable; a fixed decision mapping ties each outcome to the paper framing.
- Paper draft and generated tables will be synced to the final method once
  the framing is locked (target: end of July; WACV R2 deadline 08-28).
- Known cosmetic gap: the method figure still draws the concat classifier;
  the caption covers the factorized head, and the SVG update is queued.

## What I am *not* proposing

No new architectures, datasets, detectors, or streaming work before
submission. The remaining risk is execution, not direction.

If you're fine with the fold-in, no meeting needed — a one-line reply works.
If you'd rather keep the Phase 4/5 story, the draft stays as-is and Phase 6/7
become a "late-breaking" paragraph or future work.
