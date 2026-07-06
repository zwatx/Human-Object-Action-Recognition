# Phase 11 candidate 6 results — IKEA imbalance re-test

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
