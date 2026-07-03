# Phase 3 — RGB object cue: frozen hand-crop embedding fused into ST-GCN

*2026-07-02. Follows the GO verdict of `docs/phase2_legibility.md` and the
pre-registered evaluation rules of Phase 0: pooled take/put-X object-identity
metric, both splits, ≥3 seeds, McNemar vs the Phase 1 balanced control.*

## Question

Gap 1 (Phase 0/1): the skeleton cannot see *which object* is being taken or
put down — pooled take/put object confusion is ~13-14% on both splits and is
NOT an imbalance artifact (Phase 1 control). Does a calibration-free,
annotation-free RGB object cue reduce it?

## Method

**Hand crops** (`har.rgb hand-crops`): for every annotated segment, K=8
frames of the overhead mosaic view (the only unoccluded view, Phase 2), each
cropped to 176×176 around the detected gloves. Glove localization is
calibration-free: dark blobs (the black mocap gloves) gated by inter-frame
motion (static dark clutter — parts bins, rail clamps, tablet bezel — does
not move), weighted by distance from the worker's body at bottom-center
(suppresses head/torso), top-2 blobs merged when within 130 px. Detection
rate is 98-100% on every recording; per-recording `qc_sheet.jpg` files were
spot-checked, including long-sleeved subjects (P04) where no skin is visible.
Segment-level fallback: median detected center, else fixed work-zone center.

**Embeddings** (`har.embed extract`): frozen CLIP ViT-B/16
(`openai/clip-vit-base-patch16`, 512-d image embedding) and DINOv2-B
(`facebook/dinov2-base`, 768-d CLS token), L2-normalized per crop,
mean-pooled over the K frames, re-normalized. No fine-tuning, no boxes, no
camera calibration. Sanity probe: leave-one-out 1-NN on P06_R01's take/put
segments recovers the object noun at 0.816 (DINOv2) / 0.736 (CLIP) vs a 0.57
majority baseline.

**Alignment** (`har.embed align`): features are keyed by InHARD.csv data-row
index; `prepare_data.py` now writes that key into `*_meta.json` (regenerated
tensors are byte-identical to Phase 0-2, so all earlier runs remain
comparable). Segments without decodable RGB get a zero vector (counted,
<2% enforced).

**Fusion** (`STGCN(rgb_dim>0)`): the frozen embedding is projected
(BatchNorm → Linear → ReLU → Dropout) to 256-d and concatenated with the
pooled 256-d skeleton feature; a Linear(512 → 13) classifier replaces the
skeleton-only head. Everything else (optimizer, schedule, 60 epochs, MPS)
identical to the Phase 0 baseline.

**Data logistics** (`scripts/run_phase3_rgb.py`): all 38 recordings' RGB
fetched via the Phase 2 partial-7z method, grouped by solid block — the RGB
mp4s turned out to be consecutive in the archive, so 11-13 recordings share
one ~3.6-3.9 GB block and the whole dataset cost **11.2 GB download instead
of 50 GB**, never holding more than ~5 GB of transient disk. The 352 MB of
crop JPEGs (4,803 segments, 99.3% hand-detection) are the durable artifact;
mp4s were deleted after cropping. Alignment produced **0 missing samples**
on either split.

## Results (3 seeds, mean ± population std)

**Overall validation accuracy** — fusion helps on both splits, DINOv2 > CLIP:

| run | official | xsubject |
|---|---|---|
| baseline (Phase 0) | 83.3 ± 0.8 | 76.6 ± 1.5 |
| balanced control (Phase 1) | 79.8 ± 0.5 | 68.6 ± 3.1 |
| fusion CLIP | 85.7 ± 0.9 | 80.9 ± 0.6 |
| **fusion DINOv2** | **87.3 ± 0.6** | **83.3 ± 0.1** |

**Gap 1 — pooled take/put-X object identity** *(corrected metric, see
`docs/phase3_metric_fix_proposal.md`: the original pooled implementation
merged Take and Put-down into one super-group, so a Take↔Put-down verb swap
counted as "object confusion". The corrected pooled metric aggregates the
per-verb groups, matching the registered definition
P(correct verb, wrong object); verb swaps are reported separately as
`cross_verb_rate`. All reports/summaries were recomputed from the saved
`val_preds.npz` — model outputs unchanged.)*

| metric (xsubject) | baseline | CLIP | DINOv2 |
|---|---|---|---|
| pooled accuracy (verb ∧ object correct) | 72.9 ± 5.2 | 74.6 ± 2.2 | **79.9 ± 2.1** |
| verb recall (same-verb) | 79.6 ± 4.8 | 78.9 ± 2.2 | **84.3 ± 2.2** |
| object acc given verb | 91.5 ± 1.3 | 94.6 ± 0.4 | **94.8 ± 0.8** |
| **object confusion rate (same-verb, corrected)** | 6.7 ± 0.7 | 4.2 ± 0.3 | **4.4 ± 0.7** |
| cross-verb take↔put rate | 6.6 ± 1.5 | 9.3 ± 1.1 | 7.7 ± 0.9 |
| super-group confusion (old buggy "pooled") | 13.3 ± 1.3 | 13.5 ± 0.9 | 12.1 ± 1.4 |

Official split: DINOv2 same-verb confusion **5.4 ± 0.3 vs baseline
9.0 ± 0.3**; object acc given verb 93.9 ± 0.3 vs 89.7 ± 0.3. The Phase 1
balanced control does not touch the corrected metric either (7.4 ± 0.9
xsubject, 9.7 ± 0.6 official) — Gap 1 remains a genuine
object-ambiguity problem that only the RGB cue fixes.

The correction separates three effects the old number conflated:
(1) *overall recognition* — DINOv2 fusion is the clear winner, especially
cross-subject; (2) *same-verb object identity* — the intended Gap 1 failure
mode drops 6.7 → 4.4 % (xsubject) and 9.0 → 5.4 % (official), a real
reduction the old metric partly masked; (3) *cross-verb take↔put swaps* —
tracked separately because fusion shifts some errors into verb swaps
(6.6 → 7.7 % DINOv2; 9.3 % CLIP). CLIP matches DINOv2 on same-verb
confusion but pays for it with the worst cross-verb rate and no verb-recall
gain — consistent with its non-significant pooled McNemar below.

**McNemar (seed-0 pairs, Phase 0 rule).** DINOv2 fusion vs baseline,
xsubject: overall p = 1.9e-10; **pooled take/put-X p = 5.1e-10** (114 clips
flipped right vs 38 wrong). Vs the Phase 1 balanced control: overall
p = 1.0e-17, pooled p = 6.8e-4. Official split: overall p = 2.5e-3, pooled
p = 0.09 (direction right, not individually significant). CLIP is
significant overall but NOT on the pooled metric vs the balanced control
(p = 0.51) — DINOv2 is the object cue that works, consistent with its
stronger 1-NN noun probe.

**Where the gain lands** (xsubject, DINOv2 vs baseline, per-class mean acc):
Take subsystem 0.19 → 0.78 (the original 67%-confusion class), Put down
component 0.76 → 0.89, Put down subsystem 0.93 → 0.98, both measuring-rod
classes 0.56 → 0.63. Put-down actions improve most (0.64 → 0.89 verb-group
accuracy, p = 7.4e-13) — plausibly because the object is visible on the
table in the overhead crop. Take component dipped 0.75 → 0.68; small parts
are near-invisible pre-grasp, and the crop's scene context may pull
predictions toward the richer classes. Worth watching in Phase 4.

**RGB-only linear probe** (leakage diagnostic): DINOv2 alone reaches 64.4%
(official) / 60.8% (xsubject) overall with object-acc-given-verb ~0.90-0.91
on BOTH splits (corrected metric) — the object signal itself is
split-stable, not a worker appearance shortcut. The modest official-vs-xsubject gap (3.6 pts overall)
plus the fusion gains *holding on the cross-subject split* (83.3 ± 0.1, the
most seed-stable run in the project) address the Phase 2-flagged leakage
concern. Official-split absolute numbers remain inflated as established in
Phase 0.

## Decision

**Gap 1 is confirmed addressable with a calibration-free, annotation-free
RGB object cue, and DINOv2 is the encoder to carry forward.** The fusion
model is the new reference point on both splits (xsubject 83.3 ± 0.1 vs
76.6 ± 1.5), and under the corrected pooled metric it reduces the intended
same-verb object-confusion failure mode from 6.7 % to 4.4 % (xsubject) —
not merely the top-line accuracy. Honest caveats: (1) the *originally
reported* pre-registered number (13.3 → 12.1, ~1σ) was computed with the
super-group bug that counted verb swaps as object confusion; the corrected
implementation matches the registered definition, and cross-verb swaps
(which tick up 6.6 → 7.7 %) are now tracked separately. Per-class n on
InHARD stays too small for instance-level claims, exactly as Phase 0
predicted; (2) embedding latency was not integrated into the streaming
harness (batch throughput during extraction was ~9 ms/crop on MPS, so a
K=8 clip adds well under 100 ms per 4 s window — not a blocker, but
unmeasured end-to-end). Phase 4 (IKEA ASM: boxes, per-part instance IDs,
statistical power) remains the right home for the fine-grained
object-fusion claim, with InHARD transfer as the HRC-domain result.

## Reproduction

```bash
# one-time: fetch RGB for all 38 recordings and extract hand crops (~hours)
PYTHONPATH=src caffeinate -i .venv/bin/python scripts/run_phase3_rgb.py

# embeddings, alignment, fusion sweep, probes, McNemar
scripts/run_phase3.sh
```

New dependencies: `transformers`, `torchvision` (frozen encoders only).
