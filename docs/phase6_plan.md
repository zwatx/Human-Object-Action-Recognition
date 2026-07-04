# Phase 6 plan — verb-protected fusion (pre-registered)

*2026-07-03. Direction set by Zachary after Phase 5: attack the H3 caveat
(cross-verb errors rise 16.0 → 19.5% under fusion on IKEA ASM) with
verb-protected / factorized fusion — NOT temporal attention, NOT a bigger
backbone. Venue context: WACV 2027 Round 2 (deadline 2026-08-28 AoE) is the
default target and does not require Phase 6; Phase 6 is the "swing up to
ICRA 2027" lever (deadline 2026-09-15 PT).*

## Rationale

The failure is not that RGB lacks expressivity; it is that the object cue
is allowed to perturb the verb boundary. The fix operationalizes the
paper's own thesis: skeleton carries the verb, appearance supplies the
noun — so the architecture should let RGB influence only the noun.

## Pre-registered gates (IKEA ASM, 3 seeds, vs Phase 4 fusion)

1. **Same-verb confusion stays near fusion:** ≤ 8% pooled.
2. **Cross-verb returns toward baseline:** ≤ 16%, or at minimum
   significantly below 19.5% (McNemar on the cross-verb event, seed-0 pair).
3. **Top-1 does not collapse:** ≥ 61–63%.
4. **Shuffled-RGB control still fails** under the new architecture — the
   result must remain object-cue-driven.

## Implementation order

1. **Diagnostics first (no training).** Per-family transition table from
   saved `val_preds.npz`: for each true family, where do errors go —
   same-family wrong object, each other family, or ungrouped classes
   (`cross_verb_rate` counts only other-family predictions; ungrouped
   destinations are the unreported remainder). Identify exactly where the
   +3.5-point cross-verb increase lives (expected: pick up ↔ lay down).
2. **Factorized / verb-gated fusion.** Skeleton stream predicts the verb
   family; RGB contributes only to object-within-family; combine into
   action logits. Smallest variant first (e.g. block the RGB pathway's
   gradient/logit contribution across families) before anything elaborate.
3. **Temporal attention over the K=8 crops ONLY IF** gating passes gates
   1/3/4 but leaves direction errors (gate 2) unresolved. Frame embeddings
   may be mostly static object appearance; attention is not guaranteed to
   see direction.

## Step 1 results (2026-07-03, outputs/phase6/cross_verb_transitions.json)

The +3.5-pt cross-verb rise does NOT live in pick up ↔ lay down direction
swaps (minor: +0.7 pooled pts, n=32). It is **part-evidence leaking into
the align family**: pick up → align 5.1 → 17.3% (+5.9 pooled pts, the
dominant term) and attach → align 9.4 → 21.1% (+1.4), partly offset by
align's own cross-verb errors falling (−3.8). Mechanism: align classes
name the same parts ("align side panel holes…"), and the verb-agnostic
object cue boosts every class naming the part in hand. Two design
consequences for step 2:

1. The gate must specifically stop part evidence from crossing the
   family boundary (the align leak), not model temporal direction —
   step 3 (temporal attention) looks even less necessary than assumed.
2. **Do not hard-gate the family decision to the skeleton alone**: fusion
   also *fixes* family errors (attach's ungrouped-class errors drop
   29.0 → 6.9%; pooled verb recall 67.6 → 69.9). Factorize as
   p(family | fused) × p(object | family, fused-with-RGB-dominant) so RGB
   still informs the family softly but cannot add per-class logit mass
   across families.

## Non-goals

Bigger backbones, detectors, new datasets, untrimmed/streaming work — all
still out of scope (Phase 5 non-goals carry over).
