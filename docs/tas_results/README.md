# Frame-level causal TAS rebuild — results (2026-12-04)

Follow-up to `docs/first_principles_rethink.md` (Steps 0–2). Code: `scripts/tas_causal.py`
(prepare / verify / audit / cv), `scripts/tas_decode.py` (post-hoc causal decoders),
`scripts/tas_summary.py`. Trained on the Mac (Apple M5 Max, PyTorch MPS), ~2.5 min per fold.
Raw per-run metrics are the `*.results.json` files in this directory.

## Model

Per-frame pose encoder (1x1 convs over body-relative joints, bones, velocities) -> 3-stage causal
MS-TCN (left-padded dilated convs, dilations 1..1024 at 15 Hz, ~4.5 min receptive field) -> 14 logits
(13 actions + background) every 67 ms. Loss: weighted CE + truncated-MSE smoothing. No sustain rule;
30 Hz labels take the latest 15 Hz prediction (causal hold). Fixed 40 epochs, no checkpoint selection
on any evaluation subject.

## Protocol

- P02/P05/P06/P07 (final) and P15/P16 (selection) are never read (`prepare` refuses them).
- 5 folds over the 10 dev subjects: f1 P01/P03, f2 P04/P08, f3 P09/P10, f4 P11/P12, calib P13/P14.
- Settings are chosen on pooled f1–f4 only; calib (P13/P14) is the like-for-like comparison with the
  true-S3 calibration reference (`docs/model_recovery/true_s3/reference/seed{0,1,2}.json`).
- Metrics: frame accuracy and 14-class macro-F1, F1@50 and edit (background excluded, MS-TCN
  convention, pooled counts), frame-level target macro-F1 over classes 2/3/8/9, background FP rate.

## Data note

Zenodo record 4003541 (InHARD) is now login-restricted and the Mac's sparse archive lacks 10 dev BVHs.
All 25 dev recordings were rebuilt from `data/processed_xsubject_t1/train.npz` (60-frame windows,
stride 30, first-frame-root-centred) by chaining window offsets. Check against the 15 BVHs that do
exist: max abs error 3e-5, labels identical (`window_reconstruction_check.json`). Each recording loses
its last <1 s.

## Step 0 findings (`step0_audit.json`)

- Mocap world frame is not anchored to the workstation: mean hip position differs by up to ~2 m across
  recordings, P04_R02 has frozen root translation, P08 drifts ~70 cm. Absolute position is excluded.
- Body heading varies -50..-88 deg across recordings -> +/-25 deg yaw augmentation.
- Finger joints move 3–11 cm around the hand (likely mostly wrist rotation); not used (absent from
  the 10 reconstructed recordings).

## Step 1: P13/P14, mean ± std over 3 seeds

| Run | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| true-S3 reference | 0.617 ± 0.006 | 0.390 ± 0.012 | 0.451 ± 0.021 | **64.1** ± 0.6 | 0.412 ± 0.023 | 0.441 |
| causal TAS, same 14 training recordings | 0.685 ± 0.005 | 0.507 ± 0.011 | 0.513 ± 0.009 | 55.1 ± 1.0 | 0.573 ± 0.009 | 0.453 |
| causal TAS, all 22 fit recordings | **0.711** ± 0.005 | **0.554** ± 0.007 | **0.539** ± 0.023 | 57.3 ± 1.8 | **0.582** ± 0.024 | 0.424 |

Per-subject target macro-F1 (same 14 recordings): P13 0.51–0.52 vs reference 0.28–0.36; P14
0.58–0.61 vs 0.41–0.47 — higher in every seed. Pooled 5-fold (3 seeds): acc 0.624 ± 0.001,
F1@50 0.449, edit 52.3, target 0.523. P13/P14 is the easiest fold; P01/P03 the hardest.

Edit is the one regression. Under the old campaign gate (edit within -2) this candidate would fail.

## Step 2: what did not move it

- Post-hoc causal decoders (EMA, hysteresis; `step2_decoders_s0.json`): edit rises to ~61 on f1–f4
  only by giving up frame accuracy, target F1 and short-action recall. The reference's edit comes from
  its 1 s sustain lag, not from better recognition.
- Seed-0 ablations (no class weights, smoothing 0.3, bigger model, 80 epochs, 30 Hz input): all within
  seed noise. Smoothing 0.3 gives ~+1 edit at no cost. 15 Hz is sufficient.
- InHARD-DT co-training (16 `gradient` recordings; checkpoint/held untouched; gaps > 3 s ignored),
  3 seeds vs matched control on f1–f4: F1@50, edit, target unchanged; frame macro-F1 -2.5 pts and
  background FP +9 pts. Naive co-training does not help.

## Open directions

1. Edit gap: a model-level onset/boundary component instead of a sustain lag.
2. InHARD-DT as pretraining (then InHARD fine-tune) rather than co-training.
3. One-shot confirmation on P15/P16 of a frozen recipe (protocol decision).
4. Step 3 multi-view object state — needs InHARD video access (Zenodo now restricted).
