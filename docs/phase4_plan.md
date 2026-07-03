# Phase 4 plan — validate the object-fusion method on IKEA ASM

*2026-07-02. Pre-registered before any IKEA ASM model was trained. Follows
`docs/next_steps_research_plan.html` Phase 4 and the corrected metric of
`docs/phase3_metric_fix_proposal.md`.*

## Goal

The Phase 3 result — frozen DINOv2 hand-crop embeddings late-fused into
ST-GCN reduce same-verb object confusion — was demonstrated on InHARD, where
per-class n is too small for instance-level claims. Phase 4 re-tests the
*method* on IKEA ASM, which has statistical power (8,413 annotated segments,
371 scans) and object annotations, then frames InHARD as the HRC-domain
transfer. This is the flagship, citable claim.

## Dataset facts (verified 2026-07-02)

- Public Google Drive, no registration; CC BY-NC 4.0. Fetched via `gdown`.
- Annotations (333 KB), camera params (1 MB), utility/indexing (676 MB),
  pose (6.6 GB) — all kept on disk under `data/ikea_asm/`.
- RGB top view (camera `dev3`) is a single 63 GB zip of 1920×1080 ~24 fps
  AVIs — does NOT fit on disk. Plan: HTTP range-read individual per-scan
  AVIs out of the zip central directory (zip is random-access, simpler than
  the Phase 2 7z trick), crop → embed → delete, never holding more than a
  few GB. Fallback if Drive rejects range requests: stream-download the zip
  once and process per scan during the stream.
- Pose: 2D COCO-17 keypoints (Keypoint R-CNN pseudo-GT, all frames,
  best-detected-person convention). 3D pose exists but is low quality
  (VIBE PA-mPJPE 153 mm) — NOT used.
- Actions: 33 labels = 31 real classes + `NA` + `other`. Official
  cross-environment split: 254 train / 117 test scans (subset field in
  `gt_segments.json`). Median segment 54 frames (~2.3 s).

## Task definition

Trimmed-clip action classification on the official cross-environment split,
matching the protocol of the object-cue precedent (Aganian et al. 2023,
arXiv 2306.05844): each annotated segment → one label. `NA` and `other`
segments are excluded from training and evaluation (33 → 31 classes).
Primary metric **mAcc (macro-recall)** + top-1, matching that paper.

## Pooled same-verb object-identity metric (pre-registered)

Corrected Phase 3 definition (same-verb aggregation, cross-verb tracked
separately) over the verb families with ≥2 objects:

| verb family | classes | test n |
|---|---|---|
| pick up | back/bottom/front panel, leg, pin, shelf, side panel, table top | ~590 |
| align | leg, side panel | ~325 |
| attach | back panel, side panel, shelf | ~145 |
| flip | shelf, table, table top | ~127 |
| lay down | 7 objects | ~32 (report, don't claim) |
| push | table, table top | ~5 (report, don't claim) |

Pooled test n ≈ 1,220 — roughly 2.3× the InHARD pooled n, with the pick-up
family alone bigger than all of InHARD's pooled val set.

## Models (all MPS, ≥3 seeds each)

1. **Skeleton baseline**: our ST-GCN on 2D COCO-17 pose, channels
   (x, y, confidence), fixed-length window resampled from each segment.
   New COCO-17 graph; everything else identical to the InHARD pipeline.
2. **Fusion**: + frozen DINOv2-B embedding of hand-region crops from the
   top view, K frames per segment, late-fused exactly as Phase 3
   (BN→Linear→256, concat with pooled skeleton 256, Linear→classes).
   Hand localization: wrist keypoints from the released pose (replaces
   InHARD's dark-glove hack; same crop size ~176 px scaled).
3. **Controls/diagnostics**: RGB-only linear probe (leakage/shortcut check);
   optionally GT-part-box crops later as an upper bound (segmentation zip,
   size unverified — deferred, not needed for the primary claim).

## Pre-registered hypotheses

- **H1 (primary)**: fusion improves pooled same-verb object-identity
  accuracy and reduces the corrected same-verb object-confusion rate vs the
  skeleton baseline, McNemar p < 0.05 on the pooled clips (seed-0 pair,
  Phase 0 rule).
- **H2**: fusion improves 31-class mAcc by ≥ +5 points. Context: the
  early-fusion object-center precedent gains ~+10 mAcc with a *detector*
  and +17–19 with GT masks (PoseConv3D backbone). Our cue is
  detector-free (wrist crops + frozen embeddings), so +5 is the
  pre-registered success bar; anything near +10 matches the precedent
  without box supervision.
- **H3 (honest-reporting)**: cross-verb rate is reported alongside; if
  fusion shifts errors into verb swaps (as CLIP did on InHARD), say so.

## Decision rules

- Success = H1 significant on the pick-up family and pooled overall.
- If fusion gains evaporate here (unlike InHARD), investigate hand-crop
  quality (wrist keypoint noise, table occlusion) before touching the
  architecture; the precedent's detector-gap (56.5→44.4 mAcc GT→predicted)
  says localization quality is the likely failure mode.
- Comparisons vs Aganian et al. are contextual only (different backbone,
  we exclude NA/other) — the within-pipeline baseline-vs-fusion delta with
  McNemar is the claim.

## Steps

1. ~~Fetch annotations/pose/calibration~~ (done 2026-07-02).
2. `har.ikea` data prep: trimmed clips → tensors + meta (scan, segment,
   frame range) for train/test; COCO-17 graph in `graph.py`.
3. Skeleton baseline, 3 seeds, evaluate with pooled metric (verb families
   from IKEA class names).
4. RGB pipeline: range-fetch top-view AVIs per scan → wrist crops (K=8,
   QC contact sheets) → DINOv2 embeddings aligned by segment key → delete
   video. ~134k crops ≈ 20 min embedding on MPS.
5. Fusion runs, 3 seeds; McNemar; RGB-only probe.
6. `docs/phase4_results.md` + InHARD transfer framing.

Est. compute: ~8,400 clips ≈ 1.75× InHARD → ~40 s/epoch, ~40 min/run,
6 primary runs ≈ 4-5 h on MPS (overnight-safe with `caffeinate`).
