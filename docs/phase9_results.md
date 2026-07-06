# Phase 9 results — training-recipe sweep (group A) + DINOv3 status

*2026-07-05. Plan: docs/post_phase8_execution_plan.md Steps C/D under plan
rev 2. Runs: `outputs/phase9/`. Baselines: phase6/7 factorized s0 (sweep
comparisons) and the frozen Phase 7 reference (headline claims). Audit
context: docs/phase9_audit.md. This note replaces an earlier draft that was
rejected at review for a sweep-discipline violation (see "Selection
correction" below).*

## Headline

**Promoted (IKEA only): r5 — warmup 5 epochs + lr 0.1; everything else
unchanged (60 epochs, wd 1e-4, same architecture/features/data).**

| | IKEA top-1 | macro-F1 | same-verb conf. | cross-verb |
|---|---:|---:|---:|---:|
| Phase 7 reference | 66.9 ± 1.4 | 0.394 ± 0.014 | 8.3 ± 0.8 | 14.8 ± 0.6 |
| **Phase 9 r5** | **71.1 ± 1.3** | **0.410 ± 0.017** | 8.6 ± 0.3 | **13.0 ± 1.0** |

InHARD is untouched (no lever cleared its bar): 83.1 ± 1.0, inherited from
the Phase 7 promoted model, not retrained here. Two-eval average:
(83.1 + 71.1) / 2 = **77.1** (was 75.0). This clears the plan's *minimum
useful improvement* band (≥ 76.5). It does **not** clear the *strong* band,
whose definition also requires same-verb confusion below half the IKEA
baseline (< 4.15); no Phase 9 lever approaches that.

The concat-era hyperparameters were undertuned for the factorized head on
IKEA, as the plan suspected: LR warmup alone unlocks a higher learning rate
that the head could not survive cold (lr 0.1 without warmup collapses to
49.4).

## Seed-0 sweep (IKEA; baseline s0 = 66.48)

| id | change | top-1 | Δ | same-verb | cross-verb | verdict |
|---|---|---:|---:|---:|---:|---|
| r1 | lr 0.025 | 66.27 | −0.2 | 0.075 | 0.184 | – |
| r2 | lr 0.1 (no warmup) | 49.40 | −17.1 | 0.213 | 0.165 | diverges |
| r3 | wd 5e-4 | 67.96 | +1.5 | 0.078 | 0.158 | win |
| r4 | epochs 90 | 68.61 | +2.1 | 0.082 | 0.160 | win |
| r5 | warmup 5 + lr 0.1 | 72.87 | +6.4 | 0.084 | 0.116 | win, **selected** |
| e1 | EMA 0.999 | 60.70 | −5.8 | 0.094 | 0.159 | – |
| a1 | aug light | 65.50 | −1.0 | 0.083 | 0.158 | – |
| a2 | aug medium | 66.32 | −0.2 | 0.075 | 0.161 | – |
| d1 | duration | 73.36 | +6.9 | 0.057 | **0.186** | excluded: cross-verb materially worse |
| T1 | TTA (eval-only) | 65.83 | −0.7 | 0.074 | 0.157 | dead |
| C1 | rule combination (lr 0.05 + warmup 5 + wd 5e-4 + 90 ep) | 72.76 | +6.3 | 0.085 | 0.127 | loses to r5 by 0.11 |

InHARD seed-0: best lever +0.25 (duration; below the +0.3 threshold), all
others ≤ 0; TTA −0.5. **InHARD keeps its recipe** — consistent with Phase 8's
near-ceiling reading.

Guardrail operationalization (disclosed): the plan's Step C guardrail says
confusion metrics must not be "materially worse" without pre-registering a
number. At analysis time this was operationalized as ±1.5 top-1-equivalent
points on each confusion rate, applied uniformly to every lever: d1's
cross-verb +3.6 (0.150 → 0.186, a 24% relative reopening of the leak the
factorized head exists to close) fails it; r5's same-verb +0.9 passes it.
The number is recorded here so later phases inherit it pre-registered.

Rule clause (e) — T1 stacking: evaluated on the selected candidate as the
rule requires. r5 + TTA: 72.22 vs 72.87 plain (`report_tta.json` in the r5
s0 run dir); TTA degrades every configuration it touched (baseline −0.7,
r5 −0.65, InHARD −0.5) and is therefore evaluated-and-not-adopted; no
latency pricing is owed for a rejected lever.

## Selection correction (review-gate catch)

The first draft promoted a combination trained with **lr 0.1** + wd 5e-4 +
90 epochs (74.6 ± 0.8). Review (gpt-5.5) rejected it: the pre-registered C1
rule decides lr from R1/R2 vs baseline — both lost, so the licensed lr is
0.05, and R5 contributes only its warmup. The rule-conformant C1 was then
trained (72.76) and lost to r5 (72.87), so **r5 is the selected candidate**.
The off-rule lr-0.1 combination is retained on disk
(`outputs/phase9/ikea_c1_s{0,1,2}`) as an *exploratory* result: 74.6 ± 0.8,
but its seed-0 `pooled_confusion_event` is significantly **worse** than
baseline (p = 0.0076), unlike r5's (p = 0.13, no significant change). A
future plan revision may pre-register it properly (e.g. as a Phase 11
candidate); it is not promoted here.

## Gates (r5, per promotion rules 1–8)

- 3-seed IKEA: 72.87 / 69.71 / 70.69 → **71.1 ± 1.3**; every seed beats the
  best baseline seed (68.9). Selected on seed 0, confirmed on seeds 1–2,
  promoted on the mean.
- Seed-0 McNemar vs phase6 factorized s0 (`mcnemar_r5_vs_phase6.json`):
  exact-label b=98 c=215 **p = 3.3e-11** (improved);
  pooled_confusion_event p = 0.13 (not significantly worse);
  pooled_cross_verb_event **p = 1.4e-4** (improved). All three clean.
- macro-F1 0.410 vs floor 0.380: passed.
- Recipe-only change → shuffled-RGB control not triggered (rule 6); latency
  unchanged by construction.
- Descriptive: seed-0 pooled verb recall 0.7622 → 0.8023 (r5 s0 report);
  object-acc-given-verb 0.9014 → 0.8951 seed-0, i.e. slightly worse
  conditionally (3-seed means 0.892 → 0.892, flat). Same-verb confusion
  8.3 → 8.6 mean is therefore *mostly* the denominator effect of +4 pts verb
  recall — seed-0 cross-verb errors drop 184 → 142 while same-verb
  confusions rise 92 → 103 — plus a small real conditional regression. The
  event-level McNemar above says the combined effect is not statistically
  significant (p = 0.13).

## Caveat — selection overfitting

There is no held-out test set anywhere in this project; selection and
confirmation share the val sets (plan rev 2 acknowledges this). The 3-seed
confirmation controls variance, not selection bias: r5's mean (71.1) sits
1.8 pts below its selected seed-0 (72.9), which is that bias made visible.
Claims are therefore anchored to the 3-seed mean, and the same-val caveat
applies to every phase in this project equally.

## Other findings

- **Duration (d1): strongest single seed-0 lever (+6.9) but reopens the
  cross-verb leak (0.150 → 0.186)** — the exact failure mode the factorized
  head closed. Not promoted. If revisited, it belongs inside the factorized
  structure (e.g. family-conditional input), pre-registered in a plan
  revision.
- **EMA, skeleton augmentation (both formats), and TTA all lose** at these
  training scales. Closed out.
- **DINOv3 (Step D): blocked.** `facebook/dinov3-vitb16-pretrain-lvd1689m`
  is license-gated; no HF token locally (401 on file download). Unblock:
  accept the license on the HF model page, `hf auth login`, add the entry to
  `har.embed MODELS`, rerun Step D. No unofficial mirror substituted.

## Consequences

- Current best promoted model: InHARD = phase7 factorized (unchanged);
  **IKEA = phase9 r5**. Later phases compare against r5 on IKEA; headline
  claims also cite the frozen Phase 7 reference.
- Phase 12's E3 isolation control retrains IKEA **with the r5 recipe**.
- The audit's clean-scarce classes stayed at 0.0 through a +4-pt recipe gain
  (lay down / push families: b=c=0 in the McNemar table) — more evidence
  that only new data or verb-side (Phase 12) gains can move them.
