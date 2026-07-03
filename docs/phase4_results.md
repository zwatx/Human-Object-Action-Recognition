# Phase 4 — IKEA ASM validation of the DINOv2 object-fusion method

*2026-07-03. Executed exactly as pre-registered in `docs/phase4_plan.md`
(hypotheses H1-H3 written before any IKEA model was trained). Corrected
pooled metric per `docs/phase3_metric_fix_proposal.md` throughout.*

## Verdict

**The Phase 3 method transfers.** Frozen DINOv2 wrist-crop embeddings
late-fused into ST-GCN, with zero object annotation, zero detector, and
zero camera calibration, reproduce on IKEA ASM — with n=1,224 pooled test
clips and p≈1e-17 — the same effect measured on InHARD: the skeleton
carries the verb, the RGB cue supplies the noun. All three pre-registered
hypotheses resolved as predicted (H1 pass, H2 pass, H3 confirmed caveat).

## Setup (see plan doc for details)

Trimmed-clip classification, 31 classes (NA/"other" excluded), official
cross-environment split (254 train / 117 test scans → 3,903 / 1,832 clips).
Skeleton = 2D COCO-17 Keypoint R-CNN pose, 64 frames, (x, y, conf)
channels. Fusion identical to Phase 3 (BN→Linear→256 concat pooled skeleton
256 → Linear→31). Crops: K=8 frames/segment, square around pose wrists
(99.8% of segments wrist-localized; QC sheets spot-checked in three
environments/furniture types). 3 seeds, mean ± population std.

## Results

| metric (test, 3 seeds) | skeleton baseline | + DINOv2 fusion |
|---|---|---|
| top-1 | 51.0 ± 2.4 | **63.0 ± 2.0** |
| mAcc (macro-recall) | 23.2 ± 4.2 | **35.6 ± 0.7** |
| macro-F1 | 0.225 ± 0.038 | 0.373 ± 0.007 |
| pooled verb recall (same-verb) | 67.6 ± 1.7 | 69.9 ± 2.1 |
| pooled object acc given verb | 71.9 ± 2.1 | **89.7 ± 0.5** |
| **pooled same-verb object confusion** | **19.0 ± 1.9** | **7.2 ± 0.6** |
| pooled cross-verb rate | 16.0 ± 1.2 | 19.5 ± 2.2 |

**H1 (primary) — PASS.** Same-verb object confusion drops 19.0 → 7.2%
(−62% relative). McNemar (seed-0 pair): pooled take/put-style clips
0.489 → 0.631, 307 flipped right vs 133 wrong, **p = 6.4e-17**; overall
0.530 → 0.640, p = 7.0e-16. Per family: pick up 0.427 → 0.605 (n=590,
p = 8.0e-12), align 0.517 → 0.717 (n=325, p = 2.5e-8).

**H2 — PASS.** mAcc +12.4 points (bar was +5). Context: the object-cue
precedent on this dataset (Aganian et al. 2023, PoseConv3D early fusion of
object centers) gains ~+10 mAcc with a trained Mask R-CNN detector and
+17-19 with ground-truth masks. Our +12.4 needs **no detector and no box
supervision** — wrist keypoints and a frozen encoder only. (Backbones
differ — their skeleton baseline is stronger — so the deltas, not the
absolute numbers, are the comparison.)

**H3 (honest caveat) — confirmed.** Cross-verb errors rise 16.0 → 19.5%.
The RGB cue tells the model *which part* is near the hands but not *which
direction* the interaction goes (pick up vs lay down look identical in a
single wrist crop). Same pattern CLIP showed on InHARD. Fusion buys object
identity; verb disambiguation stays the skeleton's job and is the natural
next lever (temporal attention over the K crop frames, or verb-conditioned
gating).

**Where it lands (seed 0):** pick up shelf 0.32→0.79, pick up back panel
0.10→0.55, pick up side panel 0.06→0.40, align side-panel holes 0.24→0.48.
Where it doesn't: the **attach** family is flat (0.559→0.552, p=1.0 — the
part is being fastened, hands occlude it); rotate table dips 0.46→0.31;
tiny lay-down classes (n≤8) stay at zero — consistent with Phase 0's rule
to never claim per-class wins at small n.

**RGB-only probe (leakage/shortcut check):** a linear probe on the
embeddings alone reaches 55.5% top-1 / 87.7% obj-acc-given-verb — on
*unseen environments*, so the object signal is not a scene/background
shortcut. Fusion (89.7%) still beats it, and the probe's verb structure is
weak, confirming the division of labor.

Also notable: fusion is dramatically more seed-stable (mAcc std 4.2 → 0.7;
same pattern as InHARD xsubject 1.5 → 0.1) — the frozen embedding anchors
training against the noisy-pose lottery.

## The two-dataset claim (paper framing)

- **IKEA ASM (statistical proof):** same-verb object confusion
  19.0 → 7.2% (n=1,224, p=6e-17), mAcc +12.4, detector-free.
- **InHARD (HRC-domain demonstration):** corrected same-verb confusion
  6.7 → 4.4% cross-subject, accuracy 76.6 → 83.3%.
- Method identical in both: frozen DINOv2 hand-region crop, late concat
  fusion. Hand localization is the only dataset-specific piece (mocap-glove
  blobs on InHARD, pose wrists on IKEA ASM).

## Reproduction

```bash
# data prep (annotations+pose fetched via gdown; pose read from zip)
PYTHONPATH=src .venv/bin/python -m har.ikea_prepare

# crops: ranged HTTP from the Drive zip, or --local-zip if downloaded
PYTHONPATH=src:scripts caffeinate -i .venv/bin/python scripts/run_phase4_rgb.py

# embeddings, fusion sweep, McNemar, probe
PYTHONPATH=src .venv/bin/python -m har.embed extract --model dinov2 \
    --crops data/ikea_asm/rgb_crops --out data/ikea_asm/rgb_features
PYTHONPATH=src .venv/bin/python -m har.embed align --model dinov2 \
    --features data/ikea_asm/rgb_features --data data/ikea_asm/processed
# train/evaluate/aggregate/compare/probe: see outputs/phase4/ run configs
```

Ops notes: the 63 GB RGB zip enforces a Drive daily download quota
(~45 GB/day anonymous; tripped mid-run — `fetch_ikea_rgb.py` now fails fast
on the quota page). An authenticated browser download bypassed it;
`run_phase4_rgb.py --local-zip` consumes the local file. All video deleted
after cropping; durable artifacts: crops 1.1 GB, features 51 MB.
