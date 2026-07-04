# Phase 7 plan — InHARD xsubject factorized-fusion replication (pre-registered)

*2026-07-03. Gates registered before any Phase 7 training run. This is the one
remaining experiment in `docs/post_phase6_proposal_plan.md` (Workstream 2): does
the Phase 6 verb-protected head transfer to InHARD under the identical recipe?*

## Question

Phase 6 established on IKEA ASM that factorizing the fusion classifier over
verb families reverses concat fusion's cross-verb regression while improving
top-1. The paper currently leans on "identical recipe on both datasets." Does
the factorized head, run unchanged on InHARD xsubject, preserve the Phase 3
fusion result and close fusion's (small) cross-verb tick-up?

## Frozen inputs (no researcher degrees of freedom)

**Verb families.** The factorized head requires `verb_groups.json` in the data
directory. For InHARD this is derived **mechanically** from the pre-registered
Phase 0 evaluation groups (`VERB_GROUPS` in `src/har/evaluate.py`, used by every
pooled metric since Phase 0): Take × {screwdriver, measuring rod, component,
subsystem}, Put down × {same four}. All other 5 classes become singleton
families automatically (`load_class_families`). No new grouping decisions were
made for this phase.

Frozen at `data/processed_xsubject/verb_groups.json` before any training.

**Invariance check (run 2026-07-03, before registration):** re-running
`har.evaluate --quick` on `outputs/phase3/xsubject_dinov2_s0` with the file
present produces a `report.json` identical to the saved one — the file only
enables the factorized head; it changes no existing metric, because
`evaluate`/`compare` fall back to the same `VERB_GROUPS` when it is absent.

**Recipe.** Identical to Phase 3 fusion except `--factorized-head`:
60 epochs, same optimizer/schedule/batch size, seeds {0, 1, 2},
`--rgb-features data/processed_xsubject/rgb_dinov2.npz`, MPS. xsubject split
only (the official split's leak was established in Phase 0 and it carries no
inferential weight).

## Reference points (3 seeds, mean ± population std, xsubject)

| metric | Phase 0 baseline | Phase 3 DINOv2 fusion |
|---|---|---|
| top-1 | 76.6 ± 1.5 | 83.3 ± 0.1 |
| macro-F1 | 0.691 ± 0.018 | 0.783 ± 0.011 |
| pooled verb recall | 79.6 ± 4.8 | 84.3 ± 2.2 |
| same-verb object confusion | 6.7 ± 0.7 | 4.4 ± 0.7 |
| cross-verb rate | 6.6 ± 1.5 | 7.7 ± 0.9 |

Note the asymmetry with IKEA: fusion's cross-verb regression on InHARD is small
(6.6 → 7.7) compared with IKEA's (16.0 → 19.5). The realistic best case here is
parity-to-slight-improvement, and the gates are set accordingly — this phase
tests *transfer without damage*, not a second large win.

## Pre-registered gates (3 seeds; paired tests are seed-0, per the Phase 0 rule)

| gate | target | rationale |
|---|---|---|
| **1 — same-verb confusion preserved** | pooled ≤ **5.5%** | fusion is 4.4 ± 0.7; allowance mirrors the ~1-pt give-back the factorized head showed on IKEA (7.2 → 8.2); must in any case stay below the 6.7% baseline |
| **2 — cross-verb restored** | pooled ≤ **6.6%** (baseline mean), OR seed-0 paired cross-verb event McNemar vs fusion p < 0.05 in the reducing direction | same form as IKEA gate 2 ("back to baseline level, or significantly below fusion") |
| **3 — top-1 preserved** | mean ≥ **82.0%**, AND seed-0 overall McNemar vs Phase 3 fusion not significantly worse (if direction is negative, p ≥ 0.05) | fusion is 83.3 ± 0.1; ~1.3-pt tolerance for routing through the family bottleneck; a *gain* is not required for the transfer claim |

Directionality convention (registered to close a residual degree of freedom):
`har.compare` reports a two-sided exact binomial p; the *direction* for gate 2
("reducing") and gate 3 ("not worse") is read off the reported `acc_a`/`acc_b`
(equivalently the `b`/`c` discordant counts) of the seed-0 pair, not chosen
after seeing results.

No shuffled-RGB control on InHARD. The object-cue mechanism claim was
established and controlled on IKEA (Phases 5–6); Phase 7 is a
transfer/replication check, and doubling the run count adds no inferential
weight to any pre-registered claim. This scope decision is registered here so
it cannot become a quiet omission later.

## Decision mapping (fixed before results; resolves Gate A of the proposal plan)

1. **All three gates pass** → factorized fusion is the single final method on
   both datasets; the paper claims "same recipe, both datasets."
2. **Gate 3 passes; gate 1 or 2 misses narrowly** → factorized remains the
   final method (IKEA carries the statistically powered claim); the InHARD
   result is reported as parity with the miss stated plainly, as in Phase 6.
3. **Gate 3 fails** (top-1 mean < 82.0 or significantly below fusion), **or
   confusion exceeds the 6.7% baseline** → the factorized head is reported as
   an IKEA-only refinement, concat fusion remains the cross-dataset recipe,
   and Gate A of `docs/post_phase6_proposal_plan.md` reopens with the advisor.

All outcomes are reportable; none is silently droppable.

## Runs and artifacts

```bash
scripts/run_phase7.sh   # trains 3 seeds, aggregates, McNemar vs baseline + fusion
```

Expected artifacts under `outputs/phase7/`:
`factorized_dinov2_s{0,1,2}/`, `factorized_dinov2_summary.json`,
`mcnemar_factorized_vs_baseline.json` (vs `outputs/phase0/xsubject_s0`),
`mcnemar_factorized_vs_fusion.json` (vs `outputs/phase3/xsubject_dinov2_s0`).

Results note: `docs/phase7_results.md`, gate scorecard first, same format as
Phase 6.
