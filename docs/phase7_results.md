# Phase 7 — InHARD factorized replication: gates 1 & 3 pass, gate 2 misses; parity confirmed

*2026-07-04. Executed per `docs/phase7_plan.md` (gates and decision mapping
pre-registered and committed at `10ac0d2` before training). InHARD xsubject,
3 seeds, identical recipe to Phase 3 fusion plus `--factorized-head`.*

## Verdict

**The factorized head transfers to InHARD without damage — parity with
Phase 3 fusion on every pooled metric — but the IKEA-specific cross-verb
repair does not replicate.** Top-1 83.1 ± 1.0 vs fusion's 83.3 ± 0.1 (seed-0
paired overall p = 0.61, factorized nominally higher), same-verb confusion
5.1 ± 0.7 vs 4.4 ± 0.7, cross-verb 7.7 ± 1.5 vs 7.7 ± 0.9 — unchanged, so
gate 2's restoration target is a **miss**. Per the pre-registered decision
mapping (case 2: gate 3 passes, gate 2 misses), **factorized fusion remains
the final method on both datasets**, with InHARD reported as parity.

This outcome is coherent with the Phase 7 plan's own asymmetry note: InHARD's
cross-verb regression under concat fusion was small to begin with (6.6 → 7.7,
vs IKEA's 16.0 → 19.5), so there was little leak for the family bottleneck to
close. The head's value is established on IKEA, where the leak existed; on
InHARD it costs nothing.

## Gate scorecard (3 seeds, mean ± population std; paired tests are seed-0)

| gate | target | factorized result | verdict |
|---|---|---|---|
| 1 same-verb confusion | ≤ 5.5% pooled | **5.1 ± 0.7** (fusion 4.4 ± 0.7, baseline 6.7 ± 0.7); vs fusion event b=15/c=18, p=0.73 | pass |
| 2 cross-verb | ≤ 6.6%, or seed-0 event vs fusion p < 0.05 reducing | 7.7 ± 1.5 (fusion 7.7 ± 0.9); seed-0 vs fusion reducing (8.7 → 7.0%) but p=0.19; vs baseline still elevated (4.5 → 7.0% seed-0, p=0.066) | **MISS** — cross-verb stays at fusion's level, not restored to baseline |
| 3 top-1 | ≥ 82.0%, and seed-0 not sig. below fusion | **83.1 ± 1.0** (per-seed 83.9 / 81.7 / 83.6); seed-0 vs fusion 83.4 → 83.9, p=0.61 | pass |

Full metrics (Phase 0 baseline / Phase 3 fusion / Phase 7 factorized),
xsubject: top-1 76.6 / 83.3 / **83.1**; macro-F1 0.691 / 0.783 / **0.786**;
same-verb confusion 6.7 / 4.4 / **5.1**; cross-verb 6.6 / 7.7 / **7.7**;
pooled verb recall 79.6 / 84.3 / **83.6**.

Vs baseline the factorized model remains decisively better everywhere it
should be: seed-0 overall McNemar p = 3.7e-12, pooled exact-label p = 5.0e-9,
confusion event p = 0.020 (9 entering / 23 leaving) — the InHARD event-level
confusion test that was underpowered for concat fusion in Phase 3 (p = 0.099)
reaches significance here, a small bonus, though the cross-dataset claim
continues to rest on IKEA's power.

## Honest notes

1. **Gate 2 is a miss, reported as such.** The restoration effect that
   defined Phase 6 on IKEA does not appear on InHARD: cross-verb is
   statistically indistinguishable from concat fusion (p=0.19) and remains
   marginally elevated vs baseline (p=0.066, uncorrected). The paper should
   claim verb-boundary restoration **on IKEA only**, and transfer-without-
   damage on InHARD.
2. **Within-family movement is not uniform** (descriptive, seed-0,
   uncorrected): vs fusion, Take exact-label improves 0.714 → 0.777
   (p=0.024) while Put down degrades 0.892 → 0.806 (p=2e-4); the two net out
   (pooled exact-label p=0.67). The Put-down regression is the sharpest
   subgroup movement in either direction across Phases 6–7 and should be
   kept visible in the paper's honest-notes; with n=258 and no correction it
   is exploratory, not inferential.
3. **Seed 1 is the weak seed** (81.7 top-1, confusion 6.1%) — within the
   registered tolerances, noted for provenance.
4. The directionality convention registered in the plan was applied: gate 2
   and gate 3 directions were read from the reported `acc_a`/`acc_b` of the
   seed-0 pairs.

## Decision (per the pre-registered mapping)

Case 2. **Factorized fusion is the final method in the paper on both
datasets.** IKEA ASM carries the powered claims (confusion reduction,
verb-boundary restoration); InHARD carries HRC-domain transfer at parity.
Gate A of `docs/post_phase6_proposal_plan.md` resolves to **fold Phase 6 in**,
pending only advisor sign-off on the framing
(`docs/advisor_note_phase6.md`).

## Artifacts & reproduction

`outputs/phase7/`: factorized_dinov2_s{0,1,2}/, factorized_dinov2_summary.json,
mcnemar_factorized_vs_baseline.json, mcnemar_factorized_vs_fusion.json.

```bash
scripts/run_phase7.sh   # trains 3 seeds, aggregates, McNemar vs baseline + fusion
```

Families: `data/processed_xsubject/verb_groups.json` (frozen pre-run, tracked
in git; mechanical copy of the Phase 0 `VERB_GROUPS`).
