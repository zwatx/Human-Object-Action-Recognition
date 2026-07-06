# Phase 11 results — cand. 6 (imbalance re-test) + cand. 7 (registered combo)

*2026-07-05. Plan: docs/post_phase8_execution_plan.md Step F. Runs:
`outputs/phase11/`. All candidates trained on the promoted r5 recipe
(warmup 5 + lr 0.1) so comparisons are against `outputs/phase9/ikea_r5_s0`
(72.87, macro-F1 0.412). Tiny-class sets from docs/phase9_audit.md;
"learnable" = the 7 clean-learnable classes (57 val clips), "scarce" = the 5
clean-scarce classes (20 val clips), which are excluded from claims.*

## Verdict

**No promotion.** Phase 1's InHARD finding — rebalancing buys minority
recall only at head-class expense — replicates on IKEA's severe 31-class
imbalance. The registered success criterion (tiny-class recall and macro-F1
up **without** top-1 or confusion damage) fails for every candidate:

| run | top-1 s0 | macro-F1 | learnable recall | scarce | cross-verb |
|---|---:|---:|---:|---:|---:|
| r5 (comparison) | **72.87** | 0.412 | 0.228 | 0.000 | 0.116 |
| L1 logit-adjust τ=0.5 | 70.03 | **0.429** | 0.281 | 0.050 | 0.149 |
| L2 logit-adjust τ=1.0 | 68.78 | 0.412 | 0.281 | 0.000 | 0.150 |
| B1 balanced sampler | 63.05 | 0.373 | 0.281 | 0.000 | 0.137 |
| CB1 class-balanced CE β=0.9999 | 21.34 | 0.120 | 0.035 | 0.050 | 0.330 |

- **L1 is the only interesting row**: +1.7 macro-F1 and +5.3 pts
  clean-learnable recall (≈3 clips on 57), but it pays −2.8 top-1 (≈52
  clips) and pushes cross-verb from 0.116 to 0.149 — past the registered
  ±1.5-pt materiality bound. The trade is quantitatively bad and
  confusion-side unacceptable.
- **CB1 collapses** (21.3): with min class count 1, β=0.9999
  effective-number weights span ~3 orders of magnitude and destabilize
  training under the lr-0.1 recipe. Recorded as incompatible rather than
  tuned further (closed list).
- The audit predicted the realistic tiny-class ceiling at ≤ ~1 IKEA point;
  L1 captured about a third of that while losing 2.8 points elsewhere —
  the audit's expectation-setting held.

## Disposition

- Logit adjustment stays available behind `--logit-adjust` (now compatible
  with the factorized head) for any future macro-F1-first operating point;
  it is not the headline model.
- The remaining tiny-class error mass is temporal-inverse verb confusion
  (lay down ↔ pick up), which no reweighting can fix — consistent with
  Phase 8/12 evidence that this is verb-stream temporal structure, now
  Phase 13's problem.

## Candidate 7 — lr 0.1 + warmup 5 + wd 5e-4 + 90 epochs (registered rev 3)

*2026-07-05, post-Phase 8-pass addendum. Plan: plan rev 3 Phase 11 cand. 7 +
docs/post_phase9_execution_plan.md Step 1a. Runs (pre-existing):
`outputs/phase9/ikea_c1_s{0,1,2}`. Comparison model: phase9 r5 (the current
best promoted IKEA model). No new training.*

### Verdict

**PROMOTED (IKEA only): 71.1 → 74.6 ± 0.8. Two-eval average 77.1 → 78.9.**
Promotion carries an explicit rule-8 waiver (below) — rules 1–7 pass; rule
8's sequencing was not satisfied and is waived at registration.

The combination Phase 9's review correctly excluded on process grounds
passes the registered gates: the confusion regression that was significant
against the *phase6 baseline* (p = 0.0076) is **not significant against
r5** (p = 0.45), because r5 itself already carries the same
verb-recall-driven same-verb shift. Every candidate seed (min 73.58) beats
every r5 seed (max 72.87).

| 3-seed means | r5 (promoted) | cand. 7 | Δ |
|---|---:|---:|---:|
| top-1 | 71.1 ± 1.3 | **74.6 ± 0.8** | +3.5 |
| macro-F1 | 0.410 ± 0.017 | 0.413 ± 0.009 | +0.003 |
| pooled verb recall | 0.798 | 0.827 | +0.029 |
| object-acc-given-verb | 0.892 | 0.895 | +0.003 |
| same-verb confusion | 8.6 ± 0.3 | 8.7 ± 0.4 | +0.1 |
| cross-verb | 13.0 ± 1.0 | 11.9 ± 0.4 | **−1.1** |

### Gates (rules 1–7 pass; rule 8 waived at registration)

- Seed-0 McNemar vs r5 s0 (`outputs/phase11/mcnemar_c7_vs_r5.json`):
  exact-label b=96 c=147 **p = 0.0013** (improved); pooled_confusion_event
  b=25 c=19 p = 0.45 (not significantly worse); pooled_cross_verb_event
  b=56 c=58 p = 0.93 (flat). All three clean.
- macro-F1 0.413 vs floor 0.380: passed.
- ±1.5-pt confusion guardrail on 3-seed means: same-verb +0.11 (pass),
  cross-verb −1.1 (improved).
- Recipe-only change → shuffled-RGB control not triggered (rule 6); latency
  unchanged; 90 epochs affects training cost only (~14 min vs 9.5).
- IKEA-only (rule 1): InHARD untouched at 83.1 ± 1.0.
- Headline vs frozen Phase 7 reference (rule 7): IKEA 66.9 → 74.6 (+7.7),
  macro-F1 0.394 → 0.413, cross-verb 14.8 → 11.9, same-verb 8.3 → 8.7. The
  same-verb drift (+0.4 vs reference) is the disclosed cost: verb recall
  0.762 → 0.827 pushes more segments into the within-family object decision;
  conditional object accuracy is flat (0.90 → 0.89 s0, 0.892 → 0.895 mean).
- Seed-0 driver detail, both directions: the gain concentrates where the
  error budget said the headroom is — attach recall 0.51 → 0.67
  (p = 2.0e-4), align 0.75 → 0.86 (p = 1.8e-7) — while **pick up, the
  largest family (n = 590), regresses 0.768 → 0.746** (b = 41, c = 28,
  p = 0.15, not significant). flip is flat; lay down / push stay at 0
  (b = c = 0). No per-family floor exists in the rules; the pick-up dip is
  disclosed here and covered in aggregate by the clean pooled events above.

### Caveat — post-hoc registration and the rule-8 waiver

This candidate was registered *after* its numbers were known (it originated
as Phase 9's off-rule exploration), which is exactly the selection-bias
pattern the sweep discipline exists to prevent. Rule 8's
select-then-confirm sequencing therefore **cannot be claimed and is not
claimed**; plan rev 3 waives it for this candidate only, with the
mitigations recorded there: no additional seeds beyond the pre-existing
three, every other rule applied unweakened, waiver carried in this note.
Registration was still the right call because the evidence standard is
otherwise unchanged — paired seed-0 gates vs the current promoted model
plus 3-seed means — and the alternative (leaving later phases to compare
against a model that loses to this one on every seed) misstates the actual
state of the art. The residual risk is the shared val set, which is the
project-wide caveat (docs/phase9_results.md), not specific to this
candidate. Downstream comparisons now use cand. 7 as the IKEA comparison
model.

### Consequences

- Current best promoted model: InHARD = phase7 factorized (unchanged);
  **IKEA = phase11 cand. 7** (`outputs/phase9/ikea_c1_s*`). Two-eval average
  78.9 — numerically past the strong band's 78.0 threshold, but the strong
  band is **not claimed**: its definition also requires same-verb confusion
  below half the IKEA baseline (< 4.15), which no current model approaches.
- Post-Phase 9 pass Step 1b (Phase 12 cand. 5) and Phase 13 now train and
  compare against the cand. 7 recipe/model, not r5.
