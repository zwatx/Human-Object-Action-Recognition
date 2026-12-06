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

- P02/P05/P06/P07 (final) are never used for training, selection or evaluation: no final recording is
  reconstructed or scored (the shared annotation CSV and window archive are loaded whole and filtered).
- P15/P16 (selection) were unused through Steps 0–2d and were then opened exactly once, for the frozen
  recipe below (Step 2e). Nothing was trained, tuned or selected on them.
- 5 folds over the 10 dev subjects: f1 P01/P03, f2 P04/P08, f3 P09/P10, f4 P11/P12, calib P13/P14.
- Settings are chosen on pooled f1–f4 only; calib (P13/P14) is the like-for-like comparison with the
  true-S3 calibration reference (`docs/model_recovery/true_s3/reference/seed{0,1,2}.json`).
- Caveat (independent review, GPT-6.2 Astra): in these runs the f1–f4 models were trained with
  P13/P14 in their training set, so settings selected on f1–f4 (decoders, ablation choices) are not
  fully independent of calib. The fixed-recipe Step 1 rows are unaffected. `cv --holdout-calib` now
  removes P13/P14 from f1–f4 training for clean selection.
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

- Post-hoc causal decoders (EMA, hysteresis; `step2_decoders_s0.json`): the selected EMA raises f1–f4
  edit from 51.9 to 57.7; pushing edit to ~61 costs frame accuracy, target F1 and short-action recall.
  This suggests, but does not prove, that much of the reference's edit advantage comes from its 1 s
  sustain lag rather than better recognition.
- Seed-0 ablations (no class weights, smoothing 0.3, bigger model, 80 epochs, 30 Hz input): all within
  seed noise. Smoothing 0.3 gives ~+1 edit at no cost. 15 Hz is sufficient.
- InHARD-DT co-training (16 `gradient` recordings; checkpoint/held untouched; gaps > 3 s ignored),
  3 seeds vs matched control on f1–f4: F1@50, edit, target unchanged; frame macro-F1 -2.5 pts and
  background FP +9 pts. Naive co-training does not help. (These runs predate a labelling fix: DT
  frames covered by overlapping annotations with different labels are now ignored, and frame
  intervals are half-open; leading/trailing DT gaps were and remain ignored.)

## Step 2c/2d: action-start head and clean decoder selection

- Action-start head (`--boundary-weight 1.0`): a causal BCE head predicting "a label change happened in
  the last `--boundary-radius` 15 Hz frames", trained jointly; its score feeds the boundary bonus of the
  repository's `margin_or_persistence` decoder (`src/har/online_decoding.py`).
- Clean selection: f1–f4 models retrained with `--holdout-calib` (P13/P14 excluded from training);
  decoder grid (argmax, EMA, margin_or_persistence over sustain/log-margin/boundary-bonus) selected on
  those, then applied unchanged to the calib-fold models (`step2d_decoders_clean.json`; the full grid is
  kept on the training machine, these copies omit it).
- Selected decoder for the control model in all 3 seeds: margin_or_persistence, sustain 4 (0.27 s),
  log-margin 1.0, no boundary bonus.

P13/P14, mean over 3 seeds (all 22 fit recordings, smoothing 0.3):

| Run | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP | Onset latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| true-S3 reference | 0.617 | 0.390 | 0.451 | 64.1 | 0.412 | 0.441 | — |
| causal TAS + selected decoder | **0.698** | **0.547** | **0.565** | 62.3 ± 1.0 | **0.574** | **0.416** | 0.17–0.20 s |
| + action-start head + selected decoder | 0.694 | 0.529 | 0.565 | 62.3 | 0.560 | 0.429 | 0.17–0.20 s |

Per-class target F1 (decoded control vs reference): class 2 0.696 vs 0.597, class 3 0.713 vs 0.500,
class 8 0.444 vs 0.354, class 9 0.440 vs 0.195. Per subject: P13 0.531 vs 0.324, P14 0.589 vs 0.438.

- The action-start head does not help once a decoder is applied (raw onsets are faster, 0.13 vs 0.17 s,
  but decoded metrics are equal or slightly lower). Variants (head weight 0.3, radius 4) were no better.
- The short confirmation decoder closes most of the edit gap without the 1 s sustain lag.
- Against `scripts/hpc_campaign.py`: the calibration `eligibility` gate passes every row except
  `edit_within_minus_1` (-1.8). The `promotion` thresholds (macro-F1 +0.05, F1@50 +0.04, accuracy
  +0.03, edit within -2, target +0.03, per-class and per-subject non-negative) are all met on P13/P14
  means, but that gate is registered for P15/P16 (see Step 2e).

## Step 2e: one-shot confirmation on P15/P16 (`selection/`)

The decoded control recipe (all 22 fit recordings, smoothing 0.3, margin_or_persistence sustain 4 /
log-margin 1.0) was frozen in `selection_freeze.json` (commit 8f64f67, pushed before opening) and run once
per seed on P15/P16 (`scripts/tas_causal.py cv --folds selection`, `scripts/tas_selection.py`). The freeze
pins the training args, code, training-cache and window-archive hashes, the decoder, and the baseline.
Each seed has a write-once claim and receipt. Two independent reviews (GPT-6.2 Astra) preceded the run.

- Baseline: the B40 reference's own P15/P16 reports (`baseline_b40/`), i.e. the same model as the
  "true-S3 reference" above. Both sides are scored on B40's full-length ground truth; TAS streams rebuilt
  from windows end 8–28 frames early and hold their last causal prediction there (on P13/P14 this policy
  changes metrics by at most 0.002, against TAS).
- Reproduction: each selection model re-scored P13/P14 and matched the earlier control runs exactly.

P15/P16, mean over 3 seeds:

| Run | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| B40 reference | 0.615 | 0.426 | 0.504 | **66.1** | 0.479 | **0.457** |
| causal TAS + frozen decoder | **0.657** | **0.528** | **0.553** | 61.9 | **0.583** | 0.532 |

Per-class target F1: class 2 0.703 vs 0.668, class 3 0.682 vs 0.701, class 8 0.568 vs 0.391,
class 9 0.380 vs 0.155. Per subject: P15 0.678 vs 0.500, P16 0.475 vs 0.397. Onset latency 0.20 s.

**Promotion gate: not passed** (9 of 11 checks pass). Failing checks:

- `edit_within_minus_2`: -4.25.
- `target_class_3_f1_nonnegative_delta`: -0.019 (seeds 0.660 / 0.722 / 0.666 vs 0.701).

Background false positives are also 7.5 points higher. This is not in the promotion gate, but it is the
same failure mode as the edit gap: the model fires actions in background more often and fragments more.
Recognition improves clearly (macro-F1 and target F1 +0.10, class 9 more than doubles), but the recipe
does not meet the registered bar. P15/P16 are now spent for this recipe and must not be used to tune a
successor.

## Round 4: fragmentation after the P15/P16 result (development folds only)

All selection on pooled f1-f4 of the `--holdout-calib` runs; P13/P14 (calib) reported once per setting.
P15/P16 are spent and were not used.

**Where the edit is lost.** Calib, single model + frozen decoder: 457 predicted vs 356 GT segments; 274
correct, 82 GT missed, 183 spurious (74 inside background, 90 wrong label, 19 split duplicates). Spurious
segments are short (median 0.4 s, 70-77% under 1 s); correct ones have median 1.8 s. On f1-f4 (3-seed
ensemble), "Assemble system" vs background accounts for 34% of all error frames and 197 spurious
"Assemble system" segments sit in background; the next errors are background vs short manipulations and
Turn sheets <-> Picking in front. Likely an information limit: body joints alone cannot tell assembling
from idling at the workpiece.

**What did not help** (seed 0, f1-f4 and calib, within seed noise of the control): smoothing weight 1.0,
class-weight power 0.25, whole-recording training crops (fixes a real train/stream mismatch: the
dilation-1024 conv's oldest tap, t-2048, never sees data inside 1800-frame crops), 8 layers (receptive
field inside a crop), and a causal GRU refiner stacked on out-of-fold probabilities (calib macro-F1 0.521
vs 0.552).

**What helped: seed ensemble + constrained decoder** (`scripts/tas_decode.py --grid v2 --rule
constrained`, runs joined with `+`). The rule keeps settings within 0.005 target macro-F1 and 0.01 frame
macro-F1 of the previous decoder on f1-f4, then maximises edit. Selected for the 3-seed ensemble: CUSUM
switching (threshold 0.5, drift 0.5, no background offset).

P13/P14, 3-seed ensemble (models trained on the 22 fit recordings):

| Run | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| B40 / true-S3 reference (3-seed mean) | 0.617 | 0.390 | 0.451 | 64.1 | 0.412 | 0.441 |
| ensemble, raw argmax | **0.723** | **0.573** | 0.556 | 58.8 | **0.595** | 0.390 |
| ensemble + previous decoder mop(4, 1.0) | 0.705 | 0.552 | 0.587 | 62.8 | 0.568 | 0.402 |
| ensemble + CUSUM (selected) | 0.698 | 0.545 | **0.594** | **65.3** | 0.558 | 0.400 |

Calib was optimistic for edit last time (-1.8 on calib became -4.3 on P15/P16), so +1.2 here is not a
safe margin by itself.

**Learning curve** (calib fold, raw, mean of 3 seeds with different dropped subjects): 4 fit subjects
acc 0.637 / macro-F1 0.475 / F1@50 0.463 / edit 55.2 / target 0.514; 6 subjects 0.681 / 0.521 / 0.495 /
55.6 / 0.536; 8 subjects (control) 0.707 / 0.556 / 0.524 / 56.8 / 0.586. Not saturated: more subjects still
help recognition (edit barely moves).

**InHARD-DT pretraining does not help** (`--extra-cache data/tas_cache_dt2 --pretrain-epochs 20`: 20 epochs
on the 16 DT `gradient` recordings, rebuilt with the labelling fix, then the usual 40 InHARD-only epochs;
3 seeds vs the matched controls). Raw means, f1-f4: frame macro-F1 0.466 vs 0.452, target 0.501 vs 0.489,
BG FP 0.402 vs 0.376; calib: macro-F1 0.539 vs 0.556, target 0.573 vs 0.586, BG FP 0.433 vs 0.407. With the
3-seed ensemble and the constrained decoder (selected: CUSUM with a 0.25 background offset), calib edit is
63.1 vs 65.3 and target 0.560 vs 0.558. Like co-training, DT raises background false positives.

**Finger joints help.** Paired test on the 15 dev recordings that have raw BVH locally (P03-P14; f1-f4 +
calib, same folds and seeds, `--cache data/tas_cache_bvh`): body only (21 joints) vs `--fingers` (plus 38 hand
joints). Pooled over all 5 folds:

| Run | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| body, seeds 0 / 1 / 2, raw | .640 / .652 / .641 | .479 / .489 / .502 | .445 / .454 / .456 | 53.6 / 54.0 / 53.5 | .536 / .549 / .552 | .429 / .407 / .408 |
| +fingers, seeds 0 / 1 / 2, raw | .673 / .668 / .673 | .526 / .526 / .528 | .500 / .490 / .503 | 55.2 / 56.6 / 56.4 | .592 / .579 / .590 | .393 / .352 / .392 |
| body, 3-seed ensemble + CUSUM(0.5, 0.5) | 0.650 | 0.489 | 0.536 | 63.6 | 0.549 | 0.397 |
| +fingers, 3-seed ensemble + CUSUM(0.5, 0.5) | **0.680** | **0.529** | **0.589** | **66.3** | **0.592** | **0.355** |

Per recording (3-seed ensemble + CUSUM), fingers raise target macro-F1 by 0.047 on average (14 of 15
recordings), edit by 2.7 (12 of 15) and frame macro-F1 by 0.045 (14 of 15), and lower background false
positives, the error the body-only model cannot fix. These are 15 recordings with some folds small, so the
absolute numbers are not comparable to the 25-recording tables above; the paired gain is the result.
Extending this to every recording needs the rest of the raw BVH, which is in the access-restricted InHARD
Zenodo record (not available to this project), so fingers are not part of the recipe.

## Post-hoc: the final recipe on the spent P15/P16 split

The P15/P16 runs (Step 2e) are exactly the fit8 recipe, so their saved probabilities can be re-decoded with the
Round 4 decoder (3-seed ensemble + CUSUM, chosen on f1-f4) and compared with B40 on the same subjects. This is
a second look at a spent split, not a held-out test: the decoder was not tuned on P15/P16, but the Round 4
work was motivated by the P15/P16 failure. Re-decoding the single models with the frozen mop decoder
reproduces the Step 2e numbers exactly.

| P15/P16, full-length frames | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| B40 / true-S3 reference (3-seed mean) | 0.615 | 0.426 | 0.504 | 66.1 | 0.479 | **0.457** |
| TAS single models + mop (Step 2e, 3-seed mean) | 0.657 | 0.528 | 0.553 | 61.9 | 0.583 | 0.532 |
| TAS 3-seed ensemble + CUSUM (final recipe) | **0.676** | **0.545** | **0.623** | **68.1** | **0.604** | 0.517 |

With the registered `hpc_campaign.promotion` gate the final recipe passes all 11 checks (edit +2.0; target
classes 2/3/8/9: 0.74/0.71/0.59/0.37 vs 0.67/0.70/0.39/0.16; P15 0.67 vs 0.50, P16 0.50 vs 0.40). The gate
does not include background false positives, which remain worse than B40 here (+0.06).

## Final evaluation: one shot on P02/P05/P06/P07

Approved by the project owner on 2026-12-05. Recipe, seeds, training sets, decoder, scoring and every code and
data digest were frozen in `final_freeze.json` (sha256 `2b892392...cb9`, pushed before any final-subject file
was decoded). The final cache was built once; each (variant, seed) was claimed and trained once
(`final/claims/`); training saved predictions only, and `scripts/tas_final.py` scored all six runs once
(`final/final_report.json`). Two independent reviews of the protocol were resolved before the freeze.
B40 / true-S3 could not be scored here: its checkpoints are not available, so there is no head-to-head
comparison on these subjects and no promotion gate.

- **fit8**: the recipe compared with B40 on P13/P14 and P15/P16 (22 fit recordings).
- **all12**: the deliverable, adding P13/P14 and the spent P15/P16 (29 recordings).

9 recordings, full-length ground truth (0-28 frames held at the tail), 3-seed probability ensemble:

| Model | Decoder | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---|---:|---:|---:|---:|---:|---:|
| fit8 | raw argmax | 0.611 | 0.466 | 0.431 | 52.7 | 0.495 | 0.420 |
| fit8 | CUSUM (frozen) | 0.607 | 0.453 | 0.480 | 59.1 | 0.484 | 0.410 |
| all12 | raw argmax | **0.614** | **0.511** | 0.436 | 54.4 | **0.513** | 0.386 |
| **all12** | **CUSUM (frozen, primary)** | 0.611 | 0.505 | **0.486** | 58.9 | 0.498 | **0.376** |
| all12 | mop(4, 1.0) (P15/P16 decoder) | 0.609 | 0.503 | 0.464 | 58.6 | 0.498 | 0.389 |

all12 vs fit8 (CUSUM, paired by recording): frame macro-F1 +0.052 (8 of 9 recordings better), target
macro-F1 +0.019 (6 of 9), F1@50 +0.009, edit -0.1, background false positives -0.035. Per class, the extra
subjects mainly help rare actions (class 6 0.37 -> 0.56, class 11 0.22 -> 0.49, class 7 0.14 -> 0.28).
Per subject (all12, CUSUM; macro-F1 / target / edit): P02 0.42 / 0.39 / 52.5, P05 0.56 / 0.53 / 58.5,
P06 0.30 / 0.32 / 52.1, P07 0.59 / 0.66 / 69.7.

Reproduction check: all three fit8 seeds reproduce the calib-fold controls on P13/P14 exactly.

Reading: the final subjects are harder than P13/P14 for this recipe (all12 frame accuracy 0.61 vs 0.70 on
calib, edit 59 vs 65), P06 and P02 most of all. For context only (different subjects, not a comparison):
B40 scored frame accuracy 0.617 / macro-F1 0.390 / F1@50 0.451 / edit 64.1 / target 0.412 on P13/P14 and
0.615 / 0.426 / 0.504 / 66.1 / 0.479 on P15/P16. As on P15/P16, recognition (macro-F1, target F1, background
false positives) is this recipe's strength and edit its weakness; CUSUM lifts edit by ~5 over raw argmax but
does not close it. No unopened split remains, so any further change to the recipe has no held-out test.

## Round 5: method ideas tested against kill criteria (`round5/`)

Five model reviews proposed method-level changes; each was given a kill criterion and a cheap test first.
Evidence: development subjects only (12 non-final subjects for the decoder test, 10 dev subjects for
retraining, paired against the control runs `s2d_ctrl_hold_s*` (f1-f4) + `s2_smooth03*` (calib), 3-seed
ensemble + frozen CUSUM).

**Killed: causal semi-Markov decoder** (`hsmm_loso.*`). An exact online filter over (class, elapsed duration)
with per-class log-normal durations, a bigram over actions and a class prior, tuned by the same inner loop as
CUSUM under nested leave-one-subject-out on the 12 non-final subjects. Against nested CUSUM: target macro-F1
-0.024 (better on 2 of 12 subjects), F1@50 -0.027 (0 of 12), background false positives +0.028, edit +0.04.
No setting kept target macro-F1 within 0.005 of the reference; its fragmentation gains come from suppressing
real short actions.

**Killed: distilling hand information into a body-only model** (`hand_probe.*`). InHARD's finger joints do
not articulate: in the recording checked (P09_R01) every finger joint keeps a fixed distance to the hand and
moves < 0.001 cm in the palm frame, and across the 15 recordings in-palm finger positions are near-constant
(predictable at R² 0.98 from body proportions alone).
The "finger" channels are the palm (wrist) rotation, so the Round 4 finger gain is a hand-rotation gain.
Body joint positions do not predict it: leave-one-subject-out R² of palm orientation from the model's body
features is 0.00 (MLP) / -0.07 (ridge); forearm direction alone reaches ~0.24, and the model already has it.
Forearm roll and wrist bend are invisible to joint positions.

**Diagnostics** (`diag.*`): accuracy is flat within a recording (second half minus first half +0.004, 14 of
29 recordings), so the model does not adapt to a worker in context. 57% of background false-positive frames
fall in background gaps longer than 3 s; gaps flanked by the same action (annotation convention) hold ~16%.

**Screens with whole-recording (non-causal) upper bounds** (`screen_cmp.json`): a workstation frame inferred
from standing position and heading gives frame macro-F1 +0.010 (6 of 10 subjects) with background FP +0.029,
and was dropped. Per-recording feature standardisation gives +0.038 (8 of 10), so its causal form was built.

**Kept: causal running normalisation** (`--rec-norm causal`). Each feature is standardised with running
statistics that start from the training mean/variance (worth 30 s) and settle into a ~3 min window; past frames
only (checked: changing future frames leaves earlier outputs unchanged).

| 10 dev subjects, 3-seed ensemble | Decoder | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---|---:|---:|---:|---:|---:|---:|
| control | CUSUM | 0.610 | 0.465 | 0.499 | 59.2 | 0.496 | **0.350** |
| running normalisation | CUSUM | **0.645** | **0.507** | **0.532** | **62.6** | **0.531** | 0.381 |

Paired by subject: frame macro-F1 +0.050 (8 of 10 better), target +0.059 (9 of 10), edit +3.2 (9 of 10),
F1@50 +0.034 (7 of 10); background false positives +0.022 (better on 5 of 10). This is the largest gain of
any change since Round 4, but it is development-fold evidence only and is not in the final model.

**Hand rotation with partial availability** (`--hand-orient data/tas_cache_bvh`): one model trained on all 25
dev recordings, with the 18 palm-axis values + an availability flag where a raw BVH exists (15 recordings) and
masked elsewhere; hand input hidden on 25% of training crops. On the 15 recordings with hand rotation: target
macro-F1 +0.022 (7 of 8 subjects), F1@50 +0.020, edit +1.9, frame macro-F1 +0.015, background FP +0.031. On
the 10 without it: no change (target +0.006, edit -0.4). The suit streams this rotation live, so a deployed
model needs no new sensor; the limit is that only 15 training recordings carry it.

**Combined: running normalisation + hand rotation** (`--rec-norm causal --hand-orient data/tas_cache_bvh`;
the running statistics cover the body features, the hand values are appended unnormalised). Same folds and
seeds; 3-seed ensemble + CUSUM(0.5, 0.5, 0):

| 10 dev subjects (25 recordings) | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.610 | 0.465 | 0.499 | 59.2 | 0.496 | **0.350** |
| running normalisation | 0.645 | 0.507 | 0.532 | **62.6** | 0.531 | 0.381 |
| hand rotation | 0.616 | 0.475 | 0.501 | 59.8 | 0.512 | 0.375 |
| **combined** | **0.648** | **0.514** | **0.545** | **62.6** | **0.541** | 0.396 |

Combined vs control, paired by subject: frame macro-F1 +0.054 (10 of 10 better), target +0.065 (9 of 10),
F1@50 +0.046 (9 of 10), edit +3.3 (7 of 10); background false positives +0.036. On the 15 recordings with
hand rotation the two parts add up (target +0.074 vs +0.062 for normalisation alone, F1@50 +0.067 vs +0.047,
edit +5.9 vs +5.3); on the 10 without, the combined model is slightly below normalisation alone (target
0.471 vs 0.486).

The extra background false positives are an operating point, not a loss (`bias_sweep.*`): raising the
decoder's background offset moves each model along its own curve, and the combined model stays ahead of the
control at every matched rate. At the control's rate (0.350; combined interpolated between offsets 0.25 and
0.5): target macro-F1 ~0.538 vs 0.496, frame macro-F1 ~0.506 vs 0.465, edit ~62.9 vs 59.2, F1@50 ~0.539 vs
0.499. At 0.285: target 0.538 vs ~0.490, edit 63.0 vs ~59.2. Onset latency is unchanged at the default offset
(median 0.20 s) and rises by ~0.03 s at offset >= 0.75 for every model. This sweep is descriptive; the offset
was not selected on held-out data.

## Second look: hand rotation on four final recordings (`hand_check/`)

Approved by the project owner on 2026-12-05, after the final evaluation: the four final recordings with a
local raw BVH (P02_R02, P05_R03, P07_R01, P07_R02; 3 subjects). This is a second look at subjects already
opened once, not a held-out test. `hand_check_freeze.json` (sha256 `6a5902ac...0617`, pushed in b48684f before
any final array was read) pins the three trained models, their training arguments and input files, the
already-scored all12 body runs (validated against the first look's claims and receipts), the BVH, cache and
ground-truth files, the code and the decoder. `scripts/tas_hand_check.py` probed every model on a dev
recording, claimed, and scored once (`hand_check_report.json`). Three protocol reviews were resolved first;
a rehearsal on development recordings reproduced the training pipeline's probabilities (max difference 6e-5).
BVH and final cache agree to < 0.0001 cm after one translation.

- **hand12**: all12 training set (29 recordings) with hand rotation where available, 3 seeds.
- **masked**: the same hand12 models without the hand input.
- **body**: the all12 models from the final evaluation.

| 4 final recordings, 3-seed ensemble + CUSUM | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| body (all12) | 0.628 | 0.534 | 0.551 | 61.9 | 0.587 | **0.364** |
| hand12, hand masked | 0.626 | **0.558** | 0.560 | 64.0 | 0.589 | 0.409 |
| **hand12** | **0.653** | 0.548 | **0.586** | **67.2** | **0.611** | 0.383 |

Per recording, hand12 vs body: edit better on 4 of 4 (+1.2 to +8.8), target macro-F1 on 3 of 4 (+0.026,
-0.011, +0.042, +0.028), F1@50 on 3 of 4; background false positives worse on 3 of 4 (pooled +0.019).
hand12 vs masked (the hand input alone): target macro-F1 better on 4 of 4 (+0.013 to +0.034), F1@50 on 4 of 4,
edit on 3 of 4; background false positives pooled -0.026; frame macro-F1 -0.010 (P05_R03 -0.10).

Reading: consistent in direction with the development result. Hand rotation improves the target actions and
segment quality (edit +5.3, F1@50 +0.035 over the deliverable) and lowers background false positives within
the same model, but the retrained hand12 model still has more background false positives than the body model
(+0.019; masked +0.045), as on dev. Four recordings from three subjects are too few for a firm claim.

## Open directions

1. Edit gap and background false positives: -1.8 edit on P13/P14 but -4.3 on P15/P16, with +7.5 pts
   background FP. Round 4: a 3-seed ensemble + CUSUM decoder reaches +1.2 edit and -0.04 BG FP on P13/P14;
   the dominant remaining error is "Assemble system" vs background. Round 5: the missing information is hand
   (wrist) rotation, which joint positions cannot recover; the suit records it, and it helped on dev and on
   the second look at four final recordings. Training on it for every recording, and adding video, both
   need the access-restricted InHARD release (or new recordings that keep the suit's rotations).
6. Round 5's combined model (causal running normalisation + hand rotation) is the strongest unshipped
   recipe: +0.054 frame macro-F1 (10 of 10 dev subjects) and +0.065 target macro-F1, and ahead of the control
   at every matched background false-positive rate. With every split spent, confirming it needs new
   recordings that keep the suit's joint rotations.
5. Done (final evaluation): the all12 model is the deliverable; 4 more subjects gave +0.05 frame macro-F1 on
   the final subjects. All splits are now spent; new recordings are the only route to a fresh test.
2. Done (Round 4): InHARD-DT pretraining then InHARD fine-tune does not help (raises background FP).
3. Done (Step 2e): promotion not passed (edit, class 3). A successor recipe has no unopened selection split
   left; any future claim needs a new protocol decision (e.g. new data, or the final subjects).
4. Step 3 multi-view object state — needs InHARD video access (Zenodo now restricted).
