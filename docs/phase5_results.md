# Phase 5 — Crystallize the result: fixes, sanity ablations, paper assets

*2026-07-03. Executing `docs/phase5_plan.html`: Workstream A (reporting
integrity) → B (two ablations) → C (paper assets). No new architecture.*

## Workstream A — reporting integrity (done)

- **A1.** `har.compare` now also runs the McNemar H1 actually hypothesizes:
  per-clip binary event "prediction is a same-verb object confusion"
  (`pooled_confusion_event` row). IKEA seed-0 pair: non-confusion endpoint
  0.836 → 0.925, 156 clips leave confusion vs 47 entering,
  **p = 7.4e-15** — H1 is *stronger* under the honest test. H1 wording in
  `phase4_results.md` now names both tests. **Paper caveat:** the same
  event-level test on InHARD xsubject seed-0 is NOT significant
  (24 vs 13 discordant, p = 0.099) — InHARD lacks event-level power at
  n=527 pooled clips. The "IKEA = statistical proof, InHARD = HRC
  demonstration" framing is mandatory, not stylistic.
- **A2.** `scripts/recompute_object_metrics.py` now loads `verb_groups.json`
  from each report's data dir (as `har.evaluate` does) and gained a
  no-write `--check` mode. Provenance verified: recomputing over
  `outputs/phase3` and `outputs/phase4` reproduces every published
  `object_identity` block exactly — the bug never contaminated a number.
- **A3.** `har.aggregate` tolerates reports missing the optional pooled keys
  (`cross_verb_rate`, `takeput_supergroup_confusion_rate`); primary metrics
  stay strict. All 13 existing summaries re-aggregate cleanly.
- **A4.** `scripts/run_phase4.sh` reproduces every Phase 4 number from one
  command (supports `--local-zip` / `PHASE4_LOCAL_ZIP` for the Drive-quota
  workaround); the doc's reproduction section points at it. Verified by
  `bash -n` + flag audit against each CLI, not by retraining.

## B1 — shuffled-RGB control: GATE PASSED

Same fusion architecture, parameter count, and feature statistics; the
segment→embedding pairing permuted within each split independently
(per-seed, seeded — `scripts/shuffle_rgb_features.py`). 3 seeds on IKEA.

| metric (test, 3 seeds) | baseline | shuffled fusion | real fusion |
|---|---|---|---|
| top-1 | 51.0 ± 2.4 | 52.4 ± 1.9 | **63.0 ± 2.0** |
| macro-F1 | 0.225 ± 0.038 | 0.245 ± 0.004 | **0.373 ± 0.007** |
| pooled same-verb object confusion | 19.0 ± 1.9 | 21.1 ± 3.0 | **7.2 ± 0.6** |
| pooled cross-verb rate | 16.0 ± 1.2 | 13.7 ± 1.8 | 19.5 ± 2.2 |

- **Primary metric collapses to baseline.** Confusion-event McNemar
  shuffled-vs-baseline: 87 vs 82 discordant, **p = 0.76** (no effect).
  Real-fusion-vs-shuffled: 161 vs 47, **p = 8.4e-16**. The confusion
  reduction requires the *correct* crop for the *correct* segment — the
  "extra 768-dim input as regularization/capacity" explanation is closed.
- **Honest footnote 1 — align family.** Shuffled RGB reproduces the align
  exact-label gain (0.52 → 0.70, p = 5e-11 vs baseline; real fusion no
  better than shuffled, p = 0.71), while pick-up's gain does need real
  crops (shuffled 0.43 vs real 0.61, p = 6e-11). So the per-family
  exact-label improvement on *align* is a regularization effect, not the
  object cue; attach degrades under shuffled (0.56 → 0.43). The pooled
  exact-label row moves slightly (0.489 → 0.526, p = 0.007) for the same
  reason. C4 must attribute per-family gains accordingly.
- **Honest footnote 2 — seed stability.** Shuffled fusion is as seed-stable
  as real fusion (macro-F1 std 0.004 vs 0.007; baseline 0.038): the
  stability benefit comes from *any* frozen high-dim input anchoring
  training, not from object information. Keep the claim, attribute it
  correctly.

Artifacts: `outputs/phase5/shuffled_dinov2_s{0,1,2}`,
`shuffled_dinov2_summary.json`, `mcnemar_shuffled_vs_baseline.json`,
`mcnemar_fusion_vs_shuffled.json`.

## B2 — occlusion QC panel (done)

`outputs/phase5/occlusion_qc_panel.png` (tile provenance in the adjacent
`.json`; seed-0 predictions). Top row: six pick-up clips where the baseline
made a same-verb object confusion and fusion is correct — in every crop the
part (back/side/bottom panel, leg, shelf) is plainly visible at the hands.
Bottom row: six attach clips fusion still gets wrong — in every crop the
worker is bent over the part with hands covering it, and fusion's error is
another hands-on-fastener action (align leg screw, align holes, spin leg,
insert pin). Figure-ready caption: *"The object cue works exactly when the
part is visible: fusion fixes pick-up confusions where the part is exposed
at the hands (top), but the attach family stays flat because the part being
fastened is occluded by the hands themselves (bottom) — fusion's residual
errors are other fastening actions."* Candidate pools were seed-0 clips
with saved crops: 93 pick-up fixes, 65 attach errors; sampling seeded
(rng 0), curation manual. One sampled attach candidate was a
wrist-localization failure (crop caught bystanders) — excluded here,
consistent with the 99.8% localization rate.

## Workstream C — paper assets (done)

All in `docs/paper/`: `draft.md` (complete method-paper draft),
`tables.md` (generated by `scripts/make_paper_tables.py` — never
hand-edited), `fig_metric.svg` (pooled-metric definition),
`fig_method.svg` (architecture; frozen/trainable/absent-by-design),
`fig_occlusion_panel.jpg` (B2 panel). Phase 3 McNemar files were
regenerated to carry the new `pooled_confusion_event` row (pre-existing
rows unchanged) so the InHARD event-level p is file-backed.

Review gate: independent gpt-5.5 codex review (read-only) returned
"needs changes" on claim discipline only — arithmetic, tables script, and
the attach interpretation were confirmed correct. All findings applied:
title "Resolve"→"Reduce"; abstract/contributions/figure no longer imply
the InHARD event-level result is established (it is directionally
consistent, p=0.099, n=527); the small-n "Take subsystem→Take component"
example replaced with a pooled statement; Aganian backbone disclaimer
moved before the numbers; RGB-probe claim softened to "a check, not a
proof of absence"; occlusion-panel conclusion marked qualitative; the
seed-0 (Table 3) vs 3-seed (Table 1) rate difference called out
explicitly; shuffled-control scope stated (it does move pooled
exact-label +3.7 pts, p=0.0068 — regularization — while leaving the
confusion metric untouched).

## Reproduction

```bash
scripts/run_phase5_b1.sh   # B1: shuffle features, 3 seeds, aggregate, McNemar
PYTHONPATH=src .venv/bin/python scripts/make_paper_tables.py   # C1 tables
```
