# Advisor note — Phases 6–7 results and the final-method framing (2026-07-04)

> **Historical note, superseded for current status.** This July 4 snapshot
> predates the completed finish-line sprint and Phase 15 scientific correction.
> See `docs/finish_line_experiment_ledger.md` and the July 10 Finish Line plan;
> the pre-v3 live-RGB comparison is withdrawn, corrected S1 completed, and S1
> was not promoted after missing the registered three-seed F1@50 gate.

One page. There is one sign-off to give; everything else is status.
*(Revised 2026-07-04: the 07-03 version framed the fold-in as an open
decision pending Phase 7. Phase 7 has since run; the pre-registered decision
mapping resolved it. This version asks for sign-off on that resolution.)*

## The ask

**The WACV draft now presents the Phase 6 factorized head as the final
method on both datasets, framed as a two-stage result: concat fusion
exposes a cross-verb leak, the factorized head closes it.**

This was not chosen after seeing results: the Phase 7 replication's gates
and a decision mapping from gate outcomes to paper framing were
pre-registered before training (`docs/phase7_plan.md`, committed first).
The observed outcome (gates 1 and 3 pass, gate 2 misses) maps to "factorized
remains the final method; InHARD reported as parity." The draft, generated
tables, and method figure are already synced to that framing.

If you're fine with it, a one-line reply works — no meeting needed. If you'd
rather keep the simpler Phase 4/5 concat-fusion story, the two-stage framing
reverts and Phase 6/7 become a late-breaking paragraph; nothing else breaks.

## Phase 6 — factorized head on IKEA ASM (3 seeds; paired tests seed-0)

Same recipe as Phase 4 (frozen DINOv2 hand-crop embeddings fused into
ST-GCN), one change: the classifier is factorized over verb families —
log p(family | fused) + log p(object | family, fused). Gates pre-registered.

| gate | target | result | verdict |
|---|---|---|---|
| same-verb confusion | ≤ 8.0% | 8.3 ± 0.8 (mean 8.25; concat fusion: 7.2 ± 0.6) | **miss by 0.25** |
| cross-verb errors | ≤ 16%, or sig. < fusion's 19.5% | **14.8 ± 0.6** (p=3.1e-5 vs fusion; indistinguishable from baseline) | pass |
| top-1 | ≥ 61–63% | **66.9 ± 1.4** (fusion 63.0 ± 2.0; beats fusion on every seed) | pass |
| shuffled-RGB control | must not reproduce the object-cue gain | does not reproduce (confusion 20.9 vs baseline 19.0) | pass |

Net vs the skeleton baseline: top-1 50.9 → 66.9, pooled verb recall
67.6 → 76.3, cross-verb restored to baseline level. The honest cost: ~1
point of same-verb confusion vs concat fusion (7.2 → 8.3), missing the
pre-registered ≤ 8.0% by 0.25. Reported as a miss; no seeds added to chase it.

## Phase 7 — InHARD replication (3 seeds, xsubject; gates pre-registered)

Identical recipe on InHARD. Outcome: **transfer at parity, and the
IKEA-specific cross-verb repair does not replicate** — coherent with the
plan's own asymmetry note (InHARD's leak was small to begin with:
6.6 → 7.7%, vs IKEA's 16.0 → 19.5%).

| gate | target | result | verdict |
|---|---|---|---|
| same-verb confusion | ≤ 5.5% | **5.1 ± 0.7** (fusion 4.4 ± 0.7, baseline 6.7 ± 0.7) | pass |
| cross-verb | ≤ 6.6%, or sig. < fusion | 7.7 ± 1.5 (fusion 7.7 ± 0.9; p=0.19) | **MISS — parity, not restored** |
| top-1 | ≥ 82.0%, not sig. below fusion | **83.1 ± 1.0** (fusion 83.3 ± 0.1; p=0.61) | pass |

So the paper claims verb-boundary restoration **on IKEA only** and
transfer-without-damage on InHARD; details in `docs/phase7_results.md`,
including the sharpest subgroup movement (Put-down exact-label regression vs
fusion, exploratory, kept visible in the honest notes).

## Packaging status (historical July 4 snapshot)

- Draft v2 (`docs/paper/draft.md`) is synced to the two-stage framing.
- All tables regenerate from run reports (`scripts/make_paper_tables.py`);
  the method figure now draws the factorized head.
- No new architectures, datasets, detectors, or streaming work before
  submission (WACV R2 deadline 08-28). Remaining work is review and polish.
