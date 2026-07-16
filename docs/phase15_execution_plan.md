# Phase 15 execution plan — continuous-stream accuracy

Registered 2026-07-06, before any Phase 15 run. Concretizes Phase 15 + Branch S
of docs/post_phase7_model_improvement_plan.md (plan rev 3). Continuous-stream
results are a **separate operating mode**: nothing here touches the headline
trimmed-clip numbers or the promoted trimmed models.

> **Status pointer (2026-07-10):** this file remains the preregistration record.
> The pre-v3 live Stage B result was withdrawn after a clock/sampling audit.
> Corrected contract-v3 S1 passed seed 0 but failed final three-seed promotion
> on the registered F1@50 threshold. Current decisions and exact results are
> tracked in `docs/phase15_results.md` and
> `docs/finish_line_experiment_ledger.md`.

## Question

The trimmed models are now IKEA 80.8 / InHARD 83.1, but the only continuous
measurement (Phase 1, skeleton-only InHARD) collapsed to ~28-35% frame
accuracy with 16-32% detection. How much of that gap survives the current
models, what error type dominates it, and which cheap levers close it?

## Protocol (fixed before running)

- **InHARD**: xsubject val recordings, 30 Hz world positions from BVH,
  window 120 frames (4 s) default, stride 15 (0.5 s). Same contract as the
  Phase 1 harness.
- **IKEA**: `testing` subset of gt_segments.json (117 dev3 scans), pose from
  the per-scan Keypoint-RCNN cache (`data/ikea_asm/pose_dev3/`), 24 fps.
  Window = trailing W raw frames resampled to 64 samples and normalized
  exactly as `har.ikea_prepare` does for trimmed clips (window-then-resample,
  matching the training contract). Default **W = 72 (3 s)** — the median test
  action is 69.5 frames — stride 12 (0.5 s).
- **Background ground truth**: IKEA `NA`/`other` segments plus unlabeled
  gaps; InHARD unlabeled gaps. Background is an explicit extra class in all
  frame metrics.
- **Streams**: runs trained with `--skeleton-streams` rebuild streams per
  window (window-then-derive), as already implemented.
- **Thresholding**: max-softmax below tau -> background. Full tau curve is
  always reported; any single-number comparison uses the tau selected on a
  16-scan/4-recording *training-split* streaming subset (never selected on
  val).

## Metrics (all per tau)

1. Frame accuracy and frame macro-F1, background included as a class.
2. Segmental edit score and segmental F1@{10,25,50} (IoU matching,
   background excluded), the standard continuous-segmentation metrics —
   IKEA ASM has published frame-wise segmentation baselines for external
   context.
3. Background false-positive rate (GT-background frames predicted as action).
4. Detection rate + onset latency (existing definitions, sustain=2).
5. **Error decomposition** of wrong frames: (a) background false positive,
   (b) missed action (GT action -> background), (c) boundary smear (wrong
   within 0.5 s of a GT boundary), (d) interior error, split same-verb-family
   vs cross-family via verb_groups.json. This decomposition — not taste —
   orders the Step-3 levers.

## Stage A baselines (this pass; no new downloads)

- **A1 InHARD skeleton-only**: outputs/phase0/xsubject_s0 (existing run) —
  continuity check against the Phase 1 numbers under the new metrics.
- **A2 IKEA skeleton-only S3**: no such trimmed run exists (all promoted IKEA
  runs are fusion), so train one diagnostic seed-0 model: cand.7 recipe
  (lr 0.1, wd 5e-4, 90 ep, warmup 5) + `joint,bone,vel`/2dconf, **no** RGB,
  **no** factorized head (it requires fusion). Diagnostic only, never promoted.
- **A3 oracle-RGB fusion**: run the promoted models
  (outputs/phase9/ikea_dinov3_s3_s0, outputs/phase7/factorized_dinov2_s0)
  with per-window RGB = cached feature of the max-overlap GT segment, else
  the most recent past segment's feature, else zeros. This is an **upper
  bound with oracle crop timing** and is always labeled as such.
- **Sanity gate G1**: segment-aligned mode (one window per GT segment, exact
  boundaries, oracle RGB) must recover approximately the trimmed val accuracy
  on both datasets. If it does not, the harness is wrong — fix before
  interpreting anything else.

## Stage B (separate decision): live-RGB streaming

Honest fusion streaming needs per-window crops+embeddings. InHARD:
fetch->crop->embed->delete per xsubject-val recording (~12 x 1.8 GB
transient, known-good path). IKEA: dev3 frames are no longer local (63 GB
zip deleted); cost out ranged-HTTP fetch of the 117 test scans before
committing. Until Stage B runs, fusion streaming numbers are reported as the
oracle bracket [A2 skeleton-only, A3 oracle-RGB].

## Step 3 — inference-side candidates (closed list, no retraining)

Swept on the seed-0 models, decomposition-ordered; a candidate is adopted
into the streaming mode if it improves BOTH frame macro-F1 and F1@50 at the
train-selected tau, with the full tau curve shown.

- C1 window sweep: IKEA W in {48, 72, 96, 128}; InHARD in {60, 90, 120, 180}.
- C2 two-scale voting: mean probs of the two best C1 windows.
- C3 probability smoothing: EMA (alpha in {0.5, 0.7}) or median over 3
  updates.
- C4 hysteresis background gate: enter class at tau_hi, exit at tau_lo.
- C5 **Branch S transition prior**: bigram prior over train-split label
  sequences (background included) + online Viterbi over window probs.
  Reported as sequence-aware operating mode per plan rev 3.

## Step 4 — training-side candidates (gated on Step-2 decomposition)

Open only if background FP + boundary smear dominate the decomposition
(Phase 1 suggests they will). Streaming-variant training, trimmed models
untouched:

- T1 background class trained from NA/other/gap windows.
- T2 window-jitter: train on windows sampled off GT boundaries with
  IoU-based soft labels.

## Non-goals

- No trimmed-clip promotions from this pass; the three gate-4 trimmed
  candidates (per-crop aggregation, NTU-60, standalone Branch S on trimmed
  clips) stay queued.
- No new architectures, no detectors, no video encoders.
- No tau cherry-picking: single-number claims use the train-selected tau only.
