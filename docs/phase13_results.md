# Phase 13 results — skeleton-stream upgrades

*2026-07-05. Plan: plan rev 3 Phase 13 (closed candidates 1–5) +
docs/post_phase9_execution_plan.md Step 2 (grid, win rule, and combination
rule fixed before any run). Runs: `outputs/phase13/`. IKEA comparison model:
the promoted Phase 11 cand. 7 (s0 = 75.66, 3-seed 74.6 ± 0.8) on
`data/ikea_asm/processed` with the c7 recipe (lr 0.1, warmup 5, wd 5e-4,
90 epochs). Implementation gate passed before the sweep: flags-off 2-epoch
CPU history bitwise-identical to pre-change code; codex review of the diff
(one REJECT round — TTA/online-delay derive-order, parents.json train/eval
asymmetry, stream_eval raw-window feed — all fixed and re-ACCEPTed).*

## Verdict

**PROMOTED (IKEA only): joint + bone + velocity input streams (S3) on the
old Keypoint-RCNN poses. IKEA 74.6 → 78.95 ± 0.38. Two-eval average
78.9 → 81.0.** InHARD is untouched: the same streams *lose* there (negative
control below), so InHARD keeps the Phase 7 factorized model at 83.1 ± 1.0.

Against the frozen Phase 7 reference (rule 7): IKEA 66.9 → 78.95 (+12.1),
two-eval average 75.0 → 81.0. This crosses the plan's stretch-band top-1
threshold (average ≥ 80.0) with the macro-F1 floor satisfied on both
datasets; the *strong*-band same-verb condition (< 4.15) remains unmet
(8.4) and no band beyond the top-1 leg is claimed.

## Seed-0 sweep (IKEA; baseline c7 s0 = 75.66; win rule ≥ +0.3, ±1.5-pt
confusion guardrail)

| id | change | top-1 | Δ | verb rec | obj\|verb | same-verb | cross-verb | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S1 | + bone | 76.31 | +0.65 | 0.852 | 0.900 | 0.085 | 0.096 | win |
| S2 | + velocity | 77.78 | +2.12 | 0.850 | 0.905 | 0.081 | 0.114 | win |
| S3 | + bone + velocity | **78.77** | **+3.11** | 0.863 | 0.903 | 0.084 | 0.099 | win, **selected** |
| S4 | velocity on smoothed input | 77.18 | +1.52 | 0.848 | 0.905 | 0.081 | 0.121 | win, loses to S3 |
| G1 | adaptive graph | 75.44 | −0.22 | 0.847 | 0.895 | 0.089 | 0.105 | – |

Rule outcomes: best stream row = S3; G1 lost, so the SC combination row is
skipped and the CTR-GCN gate (candidate 3, opened only if G1 wins) stays
closed. S4 (candidate 5) answers its narrowed question: velocity does not
prefer the smoothed substrate (77.18 vs 77.78 on raw) — consistent with
Step 1b, smoothing the already-smooth old poses removes signal.

## Gates (promotion rules 1–8, no waivers)

- Sweep discipline (rule 8): chosen on seed 0, confirmed on seeds 1–2,
  promoted on the 3-seed mean. Fully sequenced this time.
- 3-seed IKEA: 78.77 / 78.60 / 79.48 → **78.95 ± 0.38**; every seed beats
  every cand. 7 seed (max 75.66).
- Seed-0 McNemar vs cand. 7 (`outputs/phase13/mcnemar_s3_vs_c7.json`):
  exact-label b=61 c=118 **p = 2.5e-05** (improved); pooled_confusion_event
  b=15 c=21 p = 0.41 (not worse); pooled_cross_verb_event b=41 c=60
  p = 0.073 (trending better). All three clean.
- macro-F1 **0.456 ± 0.010** vs floor 0.380: passed with the largest
  macro-F1 jump of the project (cand. 7 was 0.413).
- 3-seed confusion means vs cand. 7: same-verb 8.7 → 8.4 (better),
  cross-verb 11.9 → 9.7 (better), verb recall 0.827 → 0.866,
  object-acc-given-verb 0.895 → 0.903. No traded regression anywhere in the
  pooled metrics.
- Per-family (seed 0), both directions: pick up 0.746 → 0.775 (p = 0.027;
  cand. 7's disclosed pick-up dip is reversed), align 0.855 → 0.902
  (p = 0.008), lay down 0 → 0.0625 (2 clips, p = 0.5 — not significant,
  but every pre-Phase-13 model held this class at exactly 0.0 across all
  seeds, and every bone/velocity row in this sweep moves it to 1–2/32:
  S1 and G1 1/32, S3 and S4 2/32, consistent with velocity supplying the
  temporal-inversion cue the Phase 9 audit said it lacked), attach
  0.662 → 0.648 (p = 0.81, n.s.), flip 0.858 → 0.843 (p = 0.73, n.s.).
  Disclosed: attach/flip move slightly down within noise.
- Cost (rule: price params + latency; artifact
  `outputs/phase13/cost_s3.json`): +904 params (+0.03%); CPU batch-1
  forward including on-the-fly stream derivation is within measurement
  noise of cand. 7 (15.4 vs 15.7 ms in the persisted run; an earlier
  measurement gave +0.04 ms in the other direction). Effectively free.
- RGB pathway untouched (skeleton input channels only) → shuffled-RGB
  control not triggered (rule 6).

## InHARD negative control (candidate 4 comparison)

The same config (joint,bone,vel, 3d format, InHARD recipe) seed-0:
81.30 vs baseline s0 83.94 (macro-F1 0.776 vs 0.800, verb recall 0.829 vs
0.839). Streams hurt InHARD — clean BVH mocap already encodes stable
kinematics, and the added channels only dilute; consistent with Phase 9
(every recipe lever also failed there) and Phase 8's near-ceiling reading.
IKEA-only promotion per the per-dataset rules; InHARD numbers unchanged.

## Consequences

- Current best promoted model: InHARD = phase7 factorized (unchanged);
  **IKEA = phase13 S3** (`outputs/phase13/ikea_s3_s*`). Scoreboard final
  stage updated (`streams_s3`).
- The Phase 12 arc completes coherently: pose *quality* was not the verb
  bottleneck (E3), input smoothing was not either (cand. 5), but temporal
  *representation* was (S2/S3) — the E3c verb-recall signal pointed at the
  right mechanism on the wrong side of the model.
- NTU-60 pretraining (Phase 12 cand. 4) stays registered: it is directly
  compatible with S3 (same ST-GCN, wider first conv is the only delta) and
  is now more attractive, but remains unscoped in this pass.
- Remaining IKEA error mass shifts further toward object-side buckets;
  the Phase 10 decision (Step 4) should rerun the scoreboard error budget
  on S3 before choosing scope.
