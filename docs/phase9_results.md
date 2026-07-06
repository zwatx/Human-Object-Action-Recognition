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
- **DINOv3 (Step D): blocked at the time of this note.**
  `facebook/dinov3-vitb16-pretrain-lvd1689m` is license-gated; no HF token
  locally (401 on file download). Unblock: accept the license on the HF
  model page, `hf auth login`, add the entry to `har.embed MODELS`, rerun
  Step D. No unofficial mirror substituted. *Resolved 2026-07-05/06 — see
  the Step D addendum below.*

## Consequences

- Current best promoted model: InHARD = phase7 factorized (unchanged);
  **IKEA = phase9 r5**. Later phases compare against r5 on IKEA; headline
  claims also cite the frozen Phase 7 reference.
- Phase 12's E3 isolation control retrains IKEA **with the r5 recipe**.
- The audit's clean-scarce classes stayed at 0.0 through a +4-pt recipe gain
  (lay down / push families: b=c=0 in the McNemar table) — more evidence
  that only new data or verb-side (Phase 12) gains can move them.

## Step D addendum (2026-07-05/06) — DINOv3 unblocked and PROMOTED (IKEA)

*User accepted the gated license (`hf auth` user zwatx). `dinov3` added to
`har.embed MODELS`; embeddings extracted from the existing crops for all 38
InHARD recordings and 370 IKEA scans; `align` reported 0 missing samples on
both datasets. Comparison model: the Phase 13 S3 promotion (IKEA
78.95 ± 0.38); IKEA candidate = same S3 config with `rgb_dinov3.npz`.
Runs: `outputs/phase9/ikea_dinov3_s3_s{0,1,2}`, `inhard_dinov3_s0`,
`ikea_dinov3_shuffled_s0`.*

**PROMOTED (IKEA only): DINOv3 features under the S3 streams config.
IKEA 78.95 → 80.79 ± 0.51. Two-eval average 81.0 → 81.9** (vs the frozen
Phase 7 reference: 75.0 → 81.9; IKEA 66.9 → 80.79). The gain is
object-stream-shaped, matching the post-S3 error budget: 3-seed
object-acc-given-verb 0.903 → 0.925, same-verb confusion 8.4 → 6.4,
cross-verb flat (9.75 → 9.75), verb recall 0.866 → 0.857 (disclosed: a
−0.9-pt dip, not a gated metric, and the exact-label McNemar absorbs it).

Gates (rules 1–8, no waivers):

- Seed-0 select (81.22), seeds 1–2 confirm (81.06 / 80.08), promoted on the
  mean; every candidate seed beats every S3 seed (max 79.48).
- Seed-0 McNemar vs S3 s0 (`outputs/phase9/mcnemar_dinov3_vs_s3.json`):
  exact-label b=80 c=125 **p = 0.002** (improved); pooled_confusion_event
  b=23 c=47 **p = 0.0056 — significantly improved**, the first candidate in
  the project to significantly *reduce* object-confusion events;
  pooled_cross_verb_event p = 0.92 (flat).
- macro-F1 0.473 ± 0.012 vs floor 0.380: passed.
- **Shuffled-RGB control re-run (rule 6, RGB pathway changed):**
  `ikea_dinov3_shuffled_s0` = 67.74 vs 81.22 real — the gain collapses by
  13.5 points; the capacity/regularization explanation stays dead.
- Cost: dinov3 (ViT-B/16) embeds at 1.11× dinov2 (ViT-B/14) per crop
  (CPU batch-32: 164.3 vs 147.9 ms/crop); embedding dim unchanged (768),
  so training/inference cost is otherwise identical.
- Per-family caveats (seed 0), disclosed: flip regresses 0.843 → 0.780
  (p = 0.077, n.s. but the largest adverse family move), align 0.902 → 0.892
  (p = 0.69), and the tiny lay-down family trades verb recall up for
  object-given-verb down (0.667 → 0.375 on 32 clips, object confusion
  0.031 → 0.156) — the exact-label gains concentrate in pick up and attach.
  The pooled confusion event is still significantly *better* (p = 0.0056);
  these are within-noise family redistributions on the val set, noted so the
  next error-budget pass starts honest.
- IKEA-only (rule 1): **InHARD seed-0 loses** (83.11 vs 83.94, macro-F1
  0.792 vs 0.800, same-verb 6.3 vs 4.7, cross-verb 9.9 vs 7.0) — recorded
  as a negative control, InHARD keeps phase7 factorized + dinov2.
  Consistent with every post-Phase-7 InHARD lever failing.
- Current best promoted model after this addendum: InHARD = phase7
  factorized (dinov2); **IKEA = S3 streams + DINOv3**
  (`outputs/phase9/ikea_dinov3_s3_s*`), scoreboard stage `dinov3_s3`.

## Group B addendum (2026-07-06) — efficiency sweep

*Plan: group B candidates 7–10 + docs/post_phase9_execution_plan.md Step 3.
Variants built by `scripts/make_efficiency_features.py` on the promoted
substrate (IKEA = dinov3, InHARD = dinov2); IKEA runs use the promoted S3
config, seed 0. Runs: `outputs/phase9/ikea_eff_*_s0`, `inhard_eff_fp16q_s0`.*

| variant (IKEA s0; baseline 81.22) | top-1 | macro-F1 | same-verb | cross-verb |
|---|---:|---:|---:|---:|
| fp16-quantized features | **81.55** | 0.486 | 0.068 | 0.088 |
| PCA-384 | 71.83 | 0.385 | 0.076 | 0.136 |
| PCA-256 | 76.42 | 0.427 | 0.076 | 0.122 |
| PCA-128 | 78.77 | 0.446 | 0.063 | 0.116 |

- **fp16 passes the ≤0.5-pt criterion on both datasets**: IKEA +0.33
  (81.55 vs 81.22), InHARD +0.16 (84.10 vs 83.94 seed-0,
  `outputs/phase9/inhard_eff_fp16q_s0`, its own recipe + dinov2 substrate).
  The `*_fp16q.npz` files used in these runs store float32 by design (they
  isolate the quantization accuracy cost); true-float16 caches were then
  written and verified (`*_f16store.npz`: cast back to float32 they equal
  the fp16q tensors bitwise, so the accuracy results transfer exactly), at
  a measured **1.86×** on-disk saving vs the compressed fp32 originals
  (16.4 → 8.8 MB IKEA, 13.7 → 7.4 MB InHARD). Marked the efficiency
  default per the plan's decision gate; consuming the f16 files needs a
  one-line cast at load, not yet wired into `har.train`. *Storage* is the
  only axis this moves — compute is unchanged. (Process notes: one review
  round caught this section claiming the pass while the InHARD leg was
  still mid-training, another caught "exact 2× saving" asserted without a
  true-fp16 artifact; both claims were withdrawn and are now backed by
  final artifacts.)
- **PCA fails at every dimension**, non-monotonically (384 loses 9.4 pts,
  128 loses 2.5): under the promoted lr-0.1 recipe, PCA-rotated features
  destabilize training rather than degrade gracefully. Recorded as observed;
  no recipe re-tuning chased (closed list — a PCA-specific recipe would be a
  new candidate requiring registration, and nothing bottlenecks on the
  768-d width today).
- **ViT-S (candidate 7): skipped per its own precondition** — the plan
  scoped it "if available locally"; only ViT-B weights are cached.
- Candidate 8 (crop count K) and Phase 10 aggregation share a missing
  prerequisite: per-crop embeddings are not cached (`har.embed` mean-pools
  at extract time). Feasibility recorded — a one-time `--per-crop` extract
  mode over the cached crops (≥6 frames/segment on disk) unlocks both —
  and deferred to the Phase 10 scope decision.
- Honest framing: at 16 MB per feature cache, storage was never a real
  constraint; the fp16 result matters as a documented free default, and the
  PCA result matters as a negative (the embedding does not compress
  linearly without cost). Cache-format timing (candidate 10) is moot at
  these sizes and was not separately benchmarked.
