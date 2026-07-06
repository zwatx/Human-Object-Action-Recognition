# Phase 9 candidate 0 — IKEA tiny-class label/data audit

*2026-07-04. Plan: docs/post_phase8_execution_plan.md Step A. Evidence:
processed split metadata, pooled 3-seed confusions from
`outputs/phase6/factorized_dinov2_s{0,1,2}/val_preds.npz`, and visual
inspection of the existing wide hand-region crops
(`data/ikea_asm/rgb_crops`), which show the full workspace and are adequate
for label verification. Deviation from plan: no video fetch was performed —
the crops sufficed, and Drive quota is reserved for Phase 12's
re-extraction.*

## Verdicts

Categories (train counts in parentheses; "0.0" = zero accuracy on all seeds):

**clean-scarce — labels correct, unlearnable from this train split; excluded
as targets for augmentation/rebalancing claims:**

| class | train | val | note |
|---|---:|---:|---|
| lay down table top (0.0) | 1 | 6 | effectively zero-shot: 1 train seg (TV bench), val spans 3 furniture types |
| lay down back panel (0.0) | 3 | 4 | |
| lay down front panel | 5 | 8 | median duration 0.9 s train |
| lay down side panel (0.0) | 8 | 1 | median duration 0.6 s |
| push table top (0.0) | 6 | 1 | |

**clean-learnable — labels correct, enough train mass that recipe levers can
plausibly move them (the legitimate Step C/F targets):**

| class | train | val | dominant confusion |
|---|---:|---:|---|
| pick up front panel (0.0) | 17 | 13 | pick up leg / pick up side panel (same-verb, look-alike flat parts) |
| lay down leg (0.0) | 20 | 3 | pick up leg (temporal inverse) |
| lay down bottom panel | 13 | 8 | position the drawer right side up |
| lay down shelf | 11 | 2 | pick up shelf (temporal inverse) |
| flip shelf (0.0) | 8 | 3 | pick up shelf |
| pick up table top | 6 | 8 | pick up leg |
| position the drawer right side up | 42 | 20 | already 58% |

**noisy-suspect:**

| class | train | val | note |
|---|---:|---:|---|
| push table (0.0) | 9 | 4 | inspected val crops show hands positioning upright legs, not clearly pushing a table; label semantics unclear |

## Findings

1. **Labels are overwhelmingly legitimate.** Inspected segments for
   pick up front panel, lay down table top / back panel / front panel,
   flip shelf, lay down leg, pick up table top all show the named
   interaction. This is not an annotation-noise story.
2. **The zero-accuracy classes fail for two structural reasons:**
   (a) *temporal-inverse confusion* — every `lay down X` is predicted as
   `pick up X` or another pick-up (the motion is the mirror image; matches
   Phase 8's lay down → pick up 42.7%); (b) *look-alike parts* — front /
   side / bottom panels and table tops are near-identical flat boards, so
   rare-part pick-ups collapse onto `pick up leg`/`pick up side panel`.
3. **Expectation adjustment (the audit's headline):** the "11.2% of IKEA
   errors are tiny-class" overlay decomposes into
   clean-scarce ≈ 1.07 IKEA-pts ceiling (unfixable without new data),
   clean-learnable ≈ 2.42 pts, noisy ≈ 0.22 pts (3-seed means, 1832 val
   clips). Realistic tiny-class recovery from augmentation/rebalancing is
   therefore **≤ ~1 IKEA point (≤ ~0.5 two-eval average)**, not the naive
   5.8-pt ungrouped ceiling. Phase 9's main value must come from the general
   recipe retune; Phase 12 (pose quality → verb/direction discrimination)
   remains the lever that attacks the temporal-inverse failures, which the
   audit confirms as the dominant tiny-class mechanism.
4. Duration extremes exist (2-frame `lay down front panel` train segment,
   0.25 s `lay down bottom panel`) but are not broken segments — just short.

## Consequences for later steps

- Step C (A1/A2 augmentation) and Step F (imbalance re-test) report
  tiny-class movement on the **clean-learnable** set only; clean-scarce and
  noisy-suspect classes stay in eval but are not claimed.
- Temporal-direction sensitivity (lay down ↔ pick up) is confirmed as a
  verb-stream problem → strengthens Phase 12 and, later, Phase 13's velocity
  stream.
- `push table` semantics flagged; not worth further effort (4 val clips).
