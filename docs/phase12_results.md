# Phase 12 results — IKEA pose quality (ViTPose re-extraction)

*2026-07-05. Plan: docs/post_phase8_execution_plan.md Step E (E1–E4 +
pre-registered E3b/E3c follow-ups). Runs: `outputs/phase12/`. Comparison
model: phase9 r5 on the old Keypoint-RCNN poses (seed-0 72.87, 3-seed
71.1 ± 1.3). All Phase 12 runs use the promoted r5 recipe and the OLD RGB
features (pose-only isolation).*

## Verdict

**No promotion. Better per-frame keypoints did not improve the model; the
IKEA bottleneck is not 2019-era pose spatial accuracy under the current
skeleton consumption.** Per the plan's decision gate, the IKEA effort passes
to Phases 10/11/13 (Phase 11.6 runs next). E4 (crop regeneration from new
wrists) is gated on E3 paying and is therefore skipped.

| run | poses | top-1 s0 | verb recall | same-verb | cross-verb |
|---|---|---:|---:|---:|---:|
| r5 (comparison) | Keypoint-RCNN | **72.87** | 0.802 | 0.084 | 0.116 |
| E3 | ViTPose raw | 70.52 | 0.804 | 0.105 | 0.139 |
| E3b | + conf rescaled to old dist. | 70.91 | 0.801 | 0.074 | 0.129 |
| E3c | + 5-frame xy smoothing | 72.38 | **0.834** | 0.096 | 0.123 |

## What was built (assets, all kept)

- `data/ikea_asm/pose_dev3_vitpose/` — ViTPose-base COCO-17 poses for all
  371 scans, 865k labeled-segment frames, identical cache contract to the
  old pipeline (person box inherited from the old cache per frame; empty
  frames inherited; scores stored ×20). Extraction ran from the
  user-downloaded RGB zip; ~21–35 ms/frame incl. decode on M3 Max.
- `data/ikea_asm/processed_vitpose{,_confadj,_smooth}/` — drop-in processed
  tensors, meta byte-identical to the old split (RGB features align).
- `scripts/phase12_fetch_scans.py`, `scripts/phase12_extract_poses.py`
  (`--local-zip` supported), `scripts/phase12_pose_spike.py`.

## Diagnostics (a consistent hypothesis, not proven causation)

E1's overlays show ViTPose is clearly more accurate per frame, especially on
bent/leaning assembly poses where Keypoint-RCNN drifts (outputs/phase12/
overlay_*.jpg; confidence mean 0.87 vs RCNN's visibly misplaced joints).
But as *sequences*, the new poses are noisier: train-tensor frame-to-frame
displacement 0.0082 vs 0.0057 (normalized units), acc/vel ratio 1.50 vs
1.37. ViTPose here is strictly per-frame — no temporal model — and its
person box wobbles per frame (inherited old-pose bbox). These are measured
diagnostics consistent with a temporal-noise explanation — the ST-GCN
appearing to reward temporal stability over spatial accuracy — not a proven
mechanism; other differences between the estimators could contribute.

The two pre-registered follow-ups isolate the pieces:

- **E3b (confidence rescale):** recovers a little top-1 (+0.4 over raw) and
  the best same-verb confusion of the table (0.074) but no verb-recall
  change — the saturated confidence channel was a minor, not primary, issue.
- **E3c (temporal smoothing):** recovers most of the loss (72.38) and beats
  the old poses on pooled verb recall (0.802 → 0.834 — the direction the
  Phase 12 hypothesis predicted, though the registered criteria also require
  top-1 up and object-acc-given-verb not down, and E3c fails both: 72.38 vs
  72.87 and 0.884 vs 0.895). The recall gain is returned as same-verb
  confusion (0.084 → 0.096). Supports, does not prove, the temporal-noise
  reading.

## Consequences

- The old Keypoint-RCNN poses stay in the final model. The Phase 8 claim
  "IKEA verb-side errors dominate" survives, but "pose quality" as the
  cheap fix for them is now tested and rejected in three controlled
  variants.
- **Phase 13 note (recorded):** E3c's verb-recall gain says temporal
  handling of the skeleton stream has headroom that per-frame pose accuracy
  does not. Phase 13.1's plan to confidence-gate a velocity stream gets
  direct evidence: velocity computed on the *old* poses is less noisy
  (acc/vel 1.37) than on new ones. A registered future candidate could be
  the smoothed-ViTPose skeletons + velocity stream jointly.
- Phase 12 candidate 4 (NTU-60 2D pretraining, 705 MB, feasible) was **not
  in this execution pass's scope** (Step E scoped E1–E4) and remains an
  open registered candidate.
- The E1/E2 machinery and caches are permanent assets: any future pose
  candidate (RTMPose, a temporally-smoothed detector, per-hand crops from
  better wrists) starts from a solved extraction problem.

## Candidate 5 — smoothing the old Keypoint-RCNN poses (registered rev 3)

*2026-07-05 addendum. Plan: plan rev 3 Phase 12 cand. 5 +
docs/post_phase9_execution_plan.md Step 1b. Run:
`outputs/phase12/rcnn_smooth_c7_s0`. Comparison: the newly promoted
Phase 11 cand. 7 (s0 = 75.66) on the same recipe; data =
`data/ikea_asm/processed_rcnn_smooth` built by the verified
`scripts/smooth_processed_xy.py` (E3c's transform, reproduced to 1 float32
ulp on the ViTPose reference pair).*

**Screen fails — no seeds 1–2, no promotion.** Seed-0: top-1 75.22 (−0.44),
pooled verb recall 0.8415 (flat vs 0.8431), object-acc-given-verb 0.8961
(+0.002), same-verb 0.0874, cross-verb 0.1250 (worse, 0.1144). The
registered criterion (top-1 up AND verb recall up AND object-acc-given-verb
not down) fails on both accuracy legs.

Reading: E3c's smoothing gain was specific to ViTPose's high-frequency
noise (jitter 0.0082); the old poses are already temporally smoother
(0.0057), and smoothing them further costs signal. Together with E3/E3b/E3c
this closes the "cheap input-side temporal fix" family: the remaining
temporal-headroom evidence points at the *model* side (Phase 13 velocity
streams), not the input side.

Consequence for Phase 13 S4 (cand. 5): between the two legal smoothed
substrates, `processed_rcnn_smooth` is the one measured under the current
recipe (75.22 vs an unmeasured vitpose-smooth under c7, whose r5-recipe
showing was worse); S4 therefore uses `processed_rcnn_smooth`, and its
motivation narrows to "does velocity benefit from a smoothed substrate even
though the substrate alone loses half a point".
