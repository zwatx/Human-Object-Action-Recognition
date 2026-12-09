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

## Round 6: where the error is, and worker enrolment (`round6/`)

Development subjects only (f1-f4 + calib, same folds and seeds as Round 5); no selection or final recording
was read. Scripts are in `round6/`, their printed output in `round6/logs/`. Enrolment runs use the causal
running-normalisation recipe (`r5_rncausal`) as the paired baseline.

**Diagnostics on the combined model** (3-seed ensemble + CUSUM, 25 recordings, frame error rate 0.352):

- Background is the problem, not object identity. 73% of error frames involve background (35% "Assemble
  system" <-> background, 38% background <-> another action). Take X <-> take Y, put X <-> put Y and take <->
  put together are under 5% (`logs/poss_diag.txt`). A tool-possession state read from the true labels
  predicts assemble-vs-background at 0.62 (prior 0.51), below what the model already does, so it was not built.
- Per-worker class priors do not explain it. Background share ranges 0.20-0.39 across subjects, but reweighting
  with each recording's true class prior gives +0.005 frame macro-F1, the best per-recording background
  offset +0.000, and causal online estimates of the prior do not help (`logs/prior_diag.txt`).
- Causal lag costs about 2 points. Advancing the decoded labels by 0.13-0.2 s (not causal) gives +0.017 to
  +0.020 frame macro-F1 and +0.02 target macro-F1.
- Segments are short: 65% of frames lie within 1 s of a ground-truth boundary (background median 0.67 s);
  the error rate is 0.52 within 0.25 s of a boundary and 0.31 elsewhere. "Consult sheets" is never detected
  (0 of 68 segments) and half of the "Put down component" segments are missed (`logs/err_diag.txt`).
- The action order is not the limit either. Forcing the out-of-fold posteriors onto each recording's true
  action order (order only, background optional, `transcript_align`) raises frame accuracy from 0.666 to
  0.698 (`logs/align_diag.txt`): with every action identified and ordered correctly, about 30% of frames are
  still wrong because of where boundaries and background gaps fall.
- The model memorises its training recordings. The hand12 models trained on every development recording
  score frame accuracy 0.886 / macro-F1 0.867 / F1@50 0.849 on them; the same recipe out of fold scores
  0.628 / 0.489 / 0.468 (`logs/gap_diag.txt`).

**Seen worker vs unseen worker.** Fold `within` holds out the first recording of each of the 9 subjects that
have several, while their other recordings stay in training (16 training recordings, fewer than the usual
folds). Same 9 recordings, 3-seed ensemble + CUSUM, per-recording paired difference seen - unseen
(`logs/within_cmp.txt`):

| Recipe | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| control | +0.054 (8/9) | +0.107 (9/9) | +0.088 (9/9) | +5.0 (8/9) | +0.072 (9/9) | +0.062 |
| causal running normalisation | +0.053 (9/9) | +0.099 (9/9) | +0.087 (9/9) | +5.4 (9/9) | +0.049 (8/9) | +0.029 |

A seen worker's new recording still reaches only 0.69 frame accuracy, so most of the 0.89 in-sample figure is
memorisation; the part that belongs to the worker is about +0.10 frame macro-F1, on every class and largest
on the rare ones (`logs/within_cls.txt`). Running normalisation does not remove it.

**Adapting to a new worker without labels does not capture it** (seed 0, single model vs `r5_rncausal`
seed 0, CUSUM, per-subject paired; `logs/cmp_unsupervised_seed0.txt`):

| Unlabelled adaptation | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|
| self-training on the test recordings' own pseudo-labels (`--pseudo`, transductive) | +0.018 | +0.057 | +3.8 | +0.016 | +0.034 |
| pseudo-labelled enrolment session (`--enrol pl:all`) | -0.010 | +0.014 | +0.6 | +0.010 | +0.027 |
| enrolment session aligned to its action order (`--enrol tr:all`) | -0.003 | +0.016 | +2.5 | +0.011 | -0.004 |

The transductive student is taught by the 3-seed ensemble and ends about level with that ensemble, so its
gain is mostly ensemble distillation. Alignment cannot place a class the base model cannot localise.

**Labelled enrolment works.** `--enrol`: the last recording of each test subject with several recordings is an
enrolment session (4.1-7.6 min, median 6.2) that joins training; the subject is scored on their other
recordings (16 scored recordings; P13 has one recording and is never enrolled). 3-seed ensemble + CUSUM,
per-subject paired difference from the unseen-worker baseline (frame acc 0.656, frame macro-F1 0.520, F1@50
0.537, edit 63.7, target 0.543, BG FP 0.376; `logs/cmp_enrolment.txt`). "Per-class" is the mean change in
per-class frame F1 over the enrolled subjects' recordings (`logs/enrol_cls.txt`):

| Enrolment labels | Labelled time | Frame macro-F1 | Per-class | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---|---:|---:|---:|---:|---:|---:|
| first minute (`gt:1`) | 60 s | +0.040 (10/10) | +0.053 | +0.037 (10/10) | +2.5 | +0.008 | -0.007 |
| one segment per action (`shot:1`) | 35-56 s | +0.038 (10/10) | +0.040 | +0.024 | +0.6 | +0.007 | +0.020 |
| `shot:1` + rest aligned to the action order (`trshot:1`) | 35-56 s + order | +0.046 (9/10) | +0.059 | +0.043 (10/10) | +2.6 | +0.016 | +0.007 |
| first 3 minutes (`gt:3`) | 180 s | +0.057 (10/10) | +0.071 | +0.047 | +3.0 | +0.027 | +0.016 |
| three segments per action (`shot:3`) | 78-125 s | +0.065 (9/10) | +0.077 | +0.037 (10/10) | +0.9 | +0.017 | +0.016 |
| whole session (`gt:all`) | 4-8 min | +0.074 (10/10) | +0.092 | +0.064 | +3.7 | +0.039 | +0.021 |

The gain follows the labelled time: about +0.04 frame macro-F1 from the first minute and +0.07 from a session.
Choosing segments per action instead of the first minutes does not clearly help at one segment and helps a
little at three. The two-stage `trshot:1` (the `shot:1` models label the rest of the session by alignment)
is ahead of `shot:1` by +0.008 frame macro-F1 (7/10), +0.019 F1@50 (9/10), +2.0 edit (7/10) and -0.013 BG FP
(8/10) (`logs/cmp_trshot1_vs_shot1.txt`), but not ahead of simply labelling the first minute, so it is not
a method result. "Consult sheets" needs minutes of labels (0.00 -> +0.14 with 3 min, +0.19 with a session).

**The gain is the worker's own session, not extra data.** Runs that enrol only one subject of each fold
(`--enrol-subjects`) score the same recordings with the other subject's session, the own session, or nobody
enrolled (8 subjects of f1-f4, 14 recordings, 3-seed ensemble + CUSUM, per-subject paired;
`logs/cross_cmp.txt`):

| Comparison | Frame acc | Frame macro-F1 | F1@50 | Edit | Target macro-F1 | BG FP |
|---|---:|---:|---:|---:|---:|---:|
| other worker's session - nobody | -0.002 | +0.009 (6/8) | -0.003 | -0.7 | +0.005 | +0.014 |
| own session - other worker's session | +0.048 (8/8) | +0.073 (8/8) | +0.085 (8/8) | +4.9 (6/8) | +0.043 (7/8) | +0.013 |

Limits. All of this is development data: every held-out subject is spent, so nothing here is confirmed on
fresh subjects. InHARD cannot separate the worker from the worker's recording session and annotator, so
"worker-specific" may partly be session- or annotator-specific. The enrolment session is a different
recording of the same task, not a scripted onboarding.

**Three small screens, all dropped** (seed 0 vs `r5_rncausal` seed 0, CUSUM, per-subject paired;
`logs/cmp_leftover_seed0.txt`). Anticipatory targets (`--label-lead 2`, train on the label 0.13 s ahead) do
not recover the causal lag: frame macro-F1 -0.016, edit -2.4, target -0.026 (better on at most 2 of 10
subjects). Bone-length augmentation (`--bone-aug 0.08`) is neutral (frame macro-F1 -0.002, edit +0.8).
Shorter training (15 epochs instead of 40) is worse (frame macro-F1 -0.030, BG FP +0.068), so the
memorisation of training recordings does not come at the cost of out-of-fold accuracy.

## Round 7: object-level action segmentation (`round7/`, paper in `docs/paper_fine/`)

A different task on the same data. InHARD's second annotation column (`Action_label`) names the part and the
operation of every segment ("[OP040] Screw FIXA2 with B820"). Round 7 segments these object-level classes
online from the skeleton alone, which no earlier round and, as far as we found, no published work does.
Everything was developed on the development subjects only (f1-f4 + calib, 10 workers, 25 recordings, 2.81 h):
the numbers below are cross-validated on these workers, and the configuration was chosen with knowledge of
all five folds. Afterwards the fixed system was tested once on the four final workers (P02, P05, P06, P07);
see "One-shot test on the final workers" below. The selection workers P15 and P16 are still unopened.

Code: `scripts/tas_fine.py` (`cv` trains, `decode` scores saved probabilities, `describe` prints the event
log). Scripts for the tables and figures are in `round7/`, their printed output in `round7/logs/`
(`tables.txt` holds the paper's table rows and the paired per-worker differences, `readme_tables.txt` the
tables below, `label_stats.txt` the dataset facts, `event_log_P10_R01.txt` and `timeline_P10_R01.txt` the event log and
the percentages quoted for the paper's timeline figure), the decoded metrics of every row, trimmed to the summary
and per-recording scores, in `round7/eval/`. `round7/run_matrix.sh` lists the training runs. The paper
builds with `tectonic main.tex` in `docs/paper_fine/` once IEEE's `ieeeconf.cls` is placed next to it.

**Labels.** Three label sets per frame: the 13 meta-actions ("primitive"), 46 object-level classes (the
action string without its operation tag, with "(x2)" removed and "Profile P360-1" merged into "P360-1"),
and the operation OP010-OP070. 3091 object-level segments (124 per recording, median 1.9 s); 30% of frames
are background. Counting each class under its most frequent primitive, "Picking in front" covers 8
object-level classes, "Picking left" 7 and "Assemble system" 20. The normalised edit distance between the step
sequences of two recordings is 0.51 for different workers and 0.34 for the same worker
(`logs/label_stats.txt`).

**Model.** Causal MS-TCN (3 stages, 11 layers, hidden 96) with running normalisation, as in Round 5. One
stage has a receptive field of 4095 frames (273 s at 15 Hz); the three chained stages together see 12283
frames (819 s), more than the longest development recording (627 s). Names used below:

- `Flat`: one softmax over 46 classes + background, trained on 2-minute crops (the recipe of the earlier rounds).
- `Multi`: three heads side by side (primitive, object-level, operation); each stage passes on all three.
- `-W`: trained on whole recordings from their first frame (`--crop 0 --batch 4`) instead of 8 two-minute
  crops per step. Same number of steps, about 1.7 times as many frames per step; `mhb13` is the control with
  13 crops per step.
- `-D`: targets delayed by 8 model frames (`--delay 8`, 0.53 s, called 0.5 s below); decisions are moved
  back before scoring, so the system is 0.53 s late and uses nothing later. With an 8-frame decoder lag the
  final system is 16 frames (1.07 s) late.
- step-graph filter (`decode --decoder graph`): online forward filter over (operation, class) steps with
  transition counts and mean durations from the training recordings; `--lag N` adds fixed-lag smoothing over
  N model frames. `--no-order` makes the transitions between steps uniform (the filter keeps the list of
  steps and their durations); `--pows fine=1` drops the operation stream.
- change detector: the causal CUSUM decoder of Round 4 (`--decoder cusum`).

**Main table** (object-level classes + background, 10 unseen workers, mean of 3 seeds; values x100 except edit):

| Model | delay (s) | frame acc | macro-F1 | F1@10 | F1@50 | edit | verb acc | object acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flat, crops (baseline) | 0 | 55.4 ± 0.3 | 50.5 ± 0.3 | 54.4 ± 0.7 | 38.9 ± 0.7 | 47.4 ± 0.7 | 61.5 ± 0.3 | 54.1 ± 0.5 |
| Multi, crops | 0 | 55.2 ± 0.1 | 50.5 ± 0.3 | 52.9 ± 0.4 | 38.5 ± 0.2 | 46.6 ± 0.3 | 64.2 ± 0.4 | 55.2 ± 0.5 |
| Multi, 13 crops per step (same frames per step as -W) | 0 | 55.5 ± 0.4 | 50.4 ± 0.4 | 52.9 ± 0.2 | 38.1 ± 0.2 | 46.2 ± 0.2 | 63.2 ± 0.7 | 54.8 ± 0.2 |
| Flat-W | 0 | 57.9 ± 0.0 | 52.5 ± 0.2 | 57.7 ± 0.3 | 42.3 ± 0.4 | 50.3 ± 0.2 | 59.9 ± 0.4 | 54.5 ± 0.3 |
| Multi-W | 0 | 58.0 ± 0.5 | 52.5 ± 0.7 | 55.9 ± 0.2 | 41.6 ± 0.5 | 49.2 ± 0.2 | 63.5 ± 0.3 | 56.4 ± 0.3 |
| Multi-W + change detector | 0 | 57.7 ± 0.5 | 52.0 ± 0.6 | 59.9 ± 0.5 | 44.4 ± 0.4 | 52.8 ± 0.3 | 63.0 ± 0.3 | 55.9 ± 0.3 |
| Multi-W + step-graph filter | 0 | 54.5 ± 0.5 | 47.8 ± 0.6 | 61.3 ± 0.5 | 39.4 ± 0.6 | 55.7 ± 0.6 | 57.9 ± 0.2 | 50.7 ± 0.3 |
| Multi-W + step-graph filter, 8-frame lag | 0.53 | 58.4 ± 0.5 | 52.4 ± 0.6 | 63.9 ± 0.4 | 50.1 ± 0.7 | 56.2 ± 0.5 | 62.5 ± 0.2 | 55.8 ± 0.3 |
| Flat-W + step-graph filter, 8-frame lag | 0.53 | 58.3 ± 0.1 | 52.5 ± 0.3 | 64.8 ± 0.2 | 50.2 ± 0.3 | 56.7 ± 0.3 | 58.9 ± 0.5 | 53.9 ± 0.4 |
| Flat-WD | 0.53 | 60.3 ± 0.4 | 55.4 ± 0.5 | 63.6 ± 0.7 | 49.2 ± 0.6 | 54.9 ± 0.7 | 62.1 ± 0.4 | 56.8 ± 0.3 |
| Multi-WD | 0.53 | 61.0 ± 0.3 | 56.4 ± 0.6 | 62.2 ± 0.7 | 48.1 ± 0.8 | 54.5 ± 0.7 | 66.6 ± 0.2 | 59.4 ± 0.5 |
| Multi-WD + change detector | 0.53 | 60.7 ± 0.3 | 56.1 ± 0.5 | 65.1 ± 1.0 | 50.3 ± 1.0 | 56.6 ± 0.7 | 66.2 ± 0.2 | 59.1 ± 0.4 |
| **Multi-WD + step-graph filter, 8-frame lag (final system)** | 1.07 | 61.1 ± 0.3 | 56.3 ± 0.4 | 67.3 ± 0.9 | 54.4 ± 1.0 | 59.3 ± 0.9 | 65.8 ± 0.2 | 58.8 ± 0.4 |
| same, filter without the operation stream | 1.07 | 61.1 ± 0.3 | 56.4 ± 0.4 | 67.4 ± 0.9 | 54.6 ± 0.9 | 59.4 ± 0.8 | 65.7 ± 0.2 | 58.9 ± 0.4 |
| same, filter without the step order | 1.07 | 60.9 ± 0.3 | 56.0 ± 0.4 | 67.5 ± 0.9 | 54.7 ± 0.9 | 59.1 ± 1.2 | 65.1 ± 0.3 | 58.2 ± 0.4 |
| same, filter without either | 1.07 | 61.0 ± 0.3 | 56.2 ± 0.5 | 67.7 ± 1.0 | 54.9 ± 1.0 | 59.4 ± 1.0 | 65.4 ± 0.2 | 58.5 ± 0.5 |
| Flat-WD + step-graph filter, 8-frame lag | 1.07 | 60.4 ± 0.3 | 55.2 ± 0.5 | 67.7 ± 0.5 | 54.6 ± 0.3 | 58.5 ± 0.5 | 61.1 ± 0.4 | 56.1 ± 0.3 |
| ensemble of the three final networks (one decode) | 1.07 | 62.4 | 57.4 | 69.3 | 57.3 | 60.7 | 65.0 | 58.9 |
| Multi-W, targets delayed 15 frames + filter, 15-frame lag | 2 | 61.2 ± 0.4 | 56.4 ± 0.4 | 68.3 ± 0.5 | 56.1 ± 0.5 | 60.0 ± 0.5 | 66.5 ± 0.1 | 59.2 ± 0.5 |

Paired per-worker differences (3 seeds): whole recordings vs crops +2.4 frame accuracy for Flat (10 of 10
workers) and +2.8 for Multi (9 of 10); whole recordings vs 13 crops per step, which has the same number of
frames per step, +2.6 (9 of 10), so the gain is not a matter of frames per step; delayed targets +2.9 (10 of
10); step-graph filter at 8 frames of lag +8.2 F1@50 and +7.6 edit over frame-wise decisions (10 of 10) and
-0.6 macro-F1 (better on 0 of 10); final system vs the Flat crop baseline +5.6 frame accuracy (9 of 10),
+15.0 F1@50 and +12.5 edit (10 of 10), with the baseline deciding at once and the final system 1.07 s late;
final system vs the change detector on the same network +3.8 F1@50 and +2.8 edit (10 of 10).

What the gain does **not** come from:

- The three heads. Multi and Flat have the same frame accuracy with crops (55.2 vs 55.4) and with whole
  recordings (58.0 vs 57.9). Multi has higher verb accuracy (+2.7 / +3.6) and object accuracy (+1.1 / +1.9)
  and reports the primitive and the operation (operation accuracy 0.884 for Multi-W).
- The operation stream in the filter. Dropping it (`--pows fine=1`) gives 61.1 / 54.6 / 59.4 (accuracy /
  F1@50 / edit) against 61.1 / 54.4 / 59.3 with it.
- The order of the steps. With uniform transitions (`--no-order`) the filter scores 60.9 / 54.7 / 59.1, and
  without order and operation stream 61.0 / 54.9 / 59.4. The order is worth 0.5 to 0.6 macro-F1 (10 of 10
  workers) and nothing on F1@50 or edit. The filter is a duration-aware fixed-lag smoother; its advantage
  over the change detector comes from the lag and the durations, not from the procedure.
- The same holds with delayed targets and with the filter. Multi-WD is 0.7 ahead of Flat-WD in frame accuracy
  (61.0 vs 60.3; 7 of 10 workers), and with the filter the two score 61.1 / 54.4 / 59.3 and 60.4 / 54.6 /
  58.5. Multi-W has a lower edit score than Flat-W on 8 of 10 workers.

**Motion or object** (`logs/oracle_diag_mhfull_s*.txt`, Multi-W, mean of 3 seeds). Frame accuracy 0.580;
with the true operation of every frame 0.586; with the true step order forced by an offline alignment 0.622;
with the true primitive of every frame (which also gives the action/background split) 0.859; with both
0.875. The primitive implied by the predicted object-level class is right on 0.641 of frames. The task is limited mainly by
recognising the primitive of an unseen worker (which primitive, and where the background lies), less by the
missing objects. With the primitive given, the exact class is right on 0.803 of action
frames (most frequent class of the primitive: 0.422, `logs/prior_diag.txt`). Where that comes from (all rows
at frame level, `decode --oracle coarse`; "procedure only" gives the tracker the true primitive stream and no
pose):

| Source of the object-level class (primitive given) | action-frame accuracy |
| --- | --- |
| most frequent class of the primitive | 0.422 |
| procedure only, step graph | 0.662 |
| procedure only, execution memory | 0.704 |
| pose, 2.9 s of history (Multi-W, 3 layers) | 0.645 |
| pose, 12.5 s of history (Multi-W, 5 layers) | 0.678 |
| pose, whole history (Multi-W) | 0.803 |
| pose, whole history + step graph | 0.795 |
| pose, whole history + execution memory | 0.777 |

The network with long history already contains what the explicit procedure trackers know; adding them
lowers the accuracy slightly. A tally of executed steps as an extra input (`--tally`) gave 58.9 against 58.4
frame accuracy with whole-recording training (`mhtally`, seed 0 against seed 0; not repeated).

**History and delay** (Multi-W, mean of 3 seeds):

| history (s) | frame acc | verb acc | object acc | object acc, primitive given |
| --- | --- | --- | --- | --- |
| 2.9 (3 layers) | 42.8 | 64.5 | 45.2 | 66.1 |
| 12.5 (5) | 47.6 | 63.3 | 47.2 | 69.7 |
| 51 (7) | 53.3 | 60.5 | 50.7 | 76.9 |
| 204 (9) | 57.4 | 63.0 | 55.8 | 82.2 |
| 819 (11) | 58.0 | 63.5 | 56.4 | 82.6 |

| targets delayed by (s) | frame acc | macro-F1 | F1@50 | edit |
| --- | --- | --- | --- | --- |
| 0 | 58.0 | 52.5 | 41.6 | 49.2 |
| 0.27 | 59.9 | 54.7 | 45.5 | 52.5 |
| 0.53 | 61.0 | 56.4 | 48.1 | 54.5 |
| 1 | 61.1 | 56.5 | 49.8 | 55.3 |
| 2 | 60.8 | 55.4 | 50.0 | 55.3 |
| 4 | 60.8 | 54.8 | 49.6 | 55.7 |

Verb accuracy does not improve with the length of history; object accuracy does. The shorter networks also
have fewer layers, so history and capacity vary together. Half a second of delay gives the whole
frame-accuracy gain.

**Worker enrolment** (the last recording of each of the 9 workers with several is the enrolment session; the
same 16 recordings are scored in every row; 3 seeds). "Step order" means the list of the session's steps in
order, each with its class, primitive and operation, and no timestamp; the teacher that is aligned to it is
the crop-trained network with targets delayed by 1 s (`r7_mhdelay15_s0`), trained without the worker:

| What is used of the worker's session | delay (s) | frame acc | macro-F1 | F1@50 | edit | object acc |
| --- | --- | --- | --- | --- | --- | --- |
| nothing (Multi-W) | 0 | 58.9 ± 0.5 | 53.2 ± 0.7 | 41.6 ± 0.3 | 48.9 ± 0.6 | 57.7 ± 0.2 |
| motion + step order | 0 | 60.4 ± 0.3 | 55.3 ± 0.2 | 45.0 ± 0.5 | 52.6 ± 0.3 | 58.6 ± 0.6 |
| motion + full annotation | 0 | 63.6 ± 0.2 | 60.5 ± 0.2 | 48.7 ± 0.3 | 54.4 ± 0.2 | 66.2 ± 0.1 |
| nothing (final system) | 1.07 | 62.5 ± 0.2 | 57.9 ± 0.4 | 55.3 ± 1.0 | 59.8 ± 0.7 | 61.0 ± 0.3 |
| motion + full annotation (final system) | 1.07 | 66.9 ± 0.2 | 64.3 ± 0.2 | 61.9 ± 0.3 | 66.7 ± 0.4 | 69.6 ± 0.2 |
| nothing (ensemble, one decode) | 1.07 | 64.0 | 59.0 | 58.1 | 61.6 | 61.1 |
| motion + full annotation (ensemble, one decode) | 1.07 | 68.4 | 66.0 | 63.9 | 67.7 | 70.6 |

Counted over the nine enrolled workers (`logs/tables.txt`): full annotation +5.3 frame accuracy (9 of 9;
the worker without a session, whose model only has more training data, +0.3); step order +1.2 frame accuracy
(7 of 9) and +3.9 edit (9 of 9), while the worker without a session gains +1.5 and +1.8 from the added data
alone, so at most the edit gain of the step order is specific to the worker; full annotation with the final system
+5.1 (9 of 9). The enrolment session is each worker's last recording; the scored recordings precede it.

With the crop-trained network the same comparison gave 56.3 (none), 56.8 (motion only, pseudo-labels from
the model's own predictions, 1 seed, 5 of 9 enrolled workers better), 58.8 (step order) and 62.0 (full
annotation). Pseudo-labelling without any annotation gave no clear gain, as in Round 6, and was not repeated
with whole-recording training.

**One-shot test on the final workers** (`round7/heldout_protocol.md`, written and pushed before the run;
`round7/run_heldout.sh`; `logs/heldout_tables.txt`; decoded metrics in `round7/eval_heldout/`). Four workers,
9 recordings, never read by an object-level model; networks trained on all 25 development recordings, 3 seeds,
no choice made after the run. Each row is shown next to its cross-validated value:

| Model | delay (s) | workers | frame acc | macro-F1 | F1@10 | F1@50 | edit | verb acc | object acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flat, crops (baseline) | 0 | final (4) | 57.0 ± 0.4 | 52.9 ± 0.6 | 54.3 ± 0.3 | 39.5 ± 0.6 | 47.6 ± 1.1 | 61.7 ± 0.4 | 56.2 ± 0.5 |
| Flat, crops (baseline) | 0 | development, cross-validated (10) | 55.4 ± 0.3 | 50.5 ± 0.3 | 54.4 ± 0.7 | 38.9 ± 0.7 | 47.4 ± 0.7 | 61.5 ± 0.3 | 54.1 ± 0.5 |
| Multi-W | 0 | final (4) | 60.1 ± 0.8 | 55.8 ± 0.1 | 57.3 ± 0.2 | 41.9 ± 0.3 | 49.9 ± 0.5 | 64.5 ± 0.5 | 60.0 ± 0.2 |
| Multi-W | 0 | development, cross-validated (10) | 58.0 ± 0.5 | 52.5 ± 0.7 | 55.9 ± 0.2 | 41.6 ± 0.5 | 49.2 ± 0.2 | 63.5 ± 0.3 | 56.4 ± 0.3 |
| Multi-WD | 0.53 | final (4) | 62.7 ± 0.9 | 58.7 ± 1.1 | 61.6 ± 1.1 | 47.9 ± 1.6 | 55.3 ± 0.3 | 67.1 ± 0.9 | 61.8 ± 1.3 |
| Multi-WD | 0.53 | development, cross-validated (10) | 61.0 ± 0.3 | 56.4 ± 0.6 | 62.2 ± 0.7 | 48.1 ± 0.8 | 54.5 ± 0.7 | 66.6 ± 0.2 | 59.4 ± 0.5 |
| Multi-WD + step-graph filter, 8-frame lag (final system) | 1.07 | final (4) | 62.9 ± 0.9 | 58.7 ± 1.1 | 67.0 ± 1.1 | 54.3 ± 1.8 | 58.5 ± 1.1 | 66.3 ± 0.9 | 61.4 ± 1.3 |
| Multi-WD + step-graph filter, 8-frame lag (final system) | 1.07 | development, cross-validated (10) | 61.1 ± 0.3 | 56.3 ± 0.4 | 67.3 ± 0.9 | 54.4 ± 1.0 | 59.3 ± 0.9 | 65.8 ± 0.2 | 58.8 ± 0.4 |
| same, filter without step order or operation input | 1.07 | final (4) | 63.0 ± 0.9 | 58.6 ± 1.1 | 67.4 ± 1.2 | 54.6 ± 1.5 | 58.9 ± 1.1 | 66.1 ± 1.0 | 61.2 ± 1.4 |
| same, filter without step order or operation input | 1.07 | development, cross-validated (10) | 61.0 ± 0.3 | 56.2 ± 0.5 | 67.7 ± 1.0 | 54.9 ± 1.0 | 59.4 ± 1.0 | 65.4 ± 0.2 | 58.5 ± 0.5 |
| ensemble of the three final networks (one decode) | 1.07 | final (4) | 64.5 | 60.0 | 68.8 | 57.1 | 61.7 | 65.8 | 62.0 |
| ensemble of the three final networks (one decode) | 1.07 | development, cross-validated (10) | 62.4 | 57.4 | 69.3 | 57.3 | 60.7 | 65.0 | 58.9 |

Paired per worker (mean over seeds, then over the four workers): final system against the flat baseline +5.6
frame accuracy, +5.7 macro-F1, +13.5 F1@50, +9.3 edit, ahead on 4 of 4 in each. Multi-W against the baseline
+3.0 frame accuracy (4 of 4), +2.5 F1@50 and +1.9 edit (3 of 4). Delayed targets +2.5 frame accuracy (3 of 4;
P02 unchanged), +5.3 F1@50 and +5.1 edit (4 of 4). The filter on top +5.7 F1@50 (4 of 4), +2.4 edit (3 of 4),
+0.0 frame accuracy, -0.7 macro-F1 (lower on 4 of 4). With step order and operation input the filter is no
better than without them: -0.1 frame accuracy, +0.1 macro-F1, -0.3 F1@50, -0.7 edit (ahead on 1 of 4 in the
last two). With the true primitive given, Multi-W names the exact class on 83.3% of action frames (frame
accuracy 88.7; development: 80.3 and 85.9).

Enrolment on the final workers (final system; last recording of P02, P05, P07 joins training; the six other
recordings are scored in both rows; P06 has one recording and no session):

| What is used of the worker's session | frame acc | macro-F1 | F1@50 | edit | object acc |
| --- | --- | --- | --- | --- | --- |
| nothing | 61.6 ± 1.0 | 56.7 ± 1.4 | 50.8 ± 2.2 | 55.4 ± 1.3 | 58.4 ± 1.5 |
| motion + full annotation | 64.5 ± 0.5 | 62.2 ± 0.8 | 55.8 ± 0.3 | 60.7 ± 0.3 | 65.4 ± 0.4 |

The three enrolled workers gain +5.1 frame accuracy (3 of 3), +8.9 macro-F1, +6.6 F1@50 and +6.2 edit; P06
gains +0.7, +2.9, +1.0 and +2.3 from the added data alone.

Reading: every finding of the cross-validated study repeats. Frame accuracy is 1.6 to 2.1 points higher than
in cross-validation in every row (10 training workers instead of 6 or 8 may explain it; this was not tested),
and F1@50 and edit differ by at most 1.0. The first launch of this test was stopped for a memory fault before
any held-out number existed and restarted with a padding change that leaves the loss unchanged; the protocol
file records it.

**Crop-trained reference** (the configuration before whole-recording training; 3 seeds): Flat 55.4 / 38.9 /
47.4 (accuracy / F1@50 / edit), Multi 55.2 / 38.5 / 46.6, Multi-D 57.7 / 44.3 / 50.8, Multi-D + step graph
0.5 s lag 57.9 / 51.3 / 56.2, targets delayed 1 s + step graph 1 s lag 58.0 / 53.5 / 57.7. Hip position as
an extra input (`--abs-root`): +1.2 frame accuracy, no macro-F1 gain (seed 0 only).

**Compute.** The crop-trained matrix and the one-shot test ran on the Mac (the final workers' data never
left it). The whole-recording matrix ran on two rented RTX 5090
instances (Vast.ai); only the code and the development cache were uploaded.

**Caveats.** The one-shot test is a single run on four workers of the same workstation; their meta-action
labels had been scored once before (Round 5), and P15/P16 are unopened. Classes are tied to one workstation. InHARD cannot separate a
worker from that worker's session and annotator, so part of the enrolment gain may belong to those. "Consult
sheets" is almost never detected (0.05 of its frames). The "±" values are standard deviations over three
seeds, not over workers. The baseline decides without delay and the final system 1.07 s late; the rows in
between show what each step and each half second accounts for.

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
7. Round 6: a worker the model has seen scores about +0.10 frame macro-F1 over an unseen one, unlabelled
   adaptation does not capture this, and labelled enrolment does (+0.04 from one labelled minute, +0.07 from a
   session, 10 of 10 subjects; another worker's session gives nothing). No label-cheap method beat labelling
   the first minute. Confirming enrolment needs fresh subjects with at least two recordings each.
8. Round 7: object-level classes (which part, which operation) can be segmented online from the skeleton alone;
   whole-recording training, targets delayed by half a second and a step-graph filter take the flat baseline
   from 55.4 / 38.9 / 47.4 (frame accuracy / F1@50 / edit) to 61.1 / 54.4 / 59.3 on unseen development
   workers. The limit is the timing of the primitives, not the object. The one-shot run on the final
   subjects (P02/P05/P06/P07) repeats it: 57.0 / 39.5 / 47.6 to 62.9 / 54.3 / 58.5, ahead on 4 of 4 workers.
   P15/P16 are the only unopened recordings left for this task.
5. Done (final evaluation): the all12 model is the deliverable; 4 more subjects gave +0.05 frame macro-F1 on
   the final subjects. All splits are now spent; new recordings are the only route to a fresh test.
2. Done (Round 4): InHARD-DT pretraining then InHARD fine-tune does not help (raises background FP).
3. Done (Step 2e): promotion not passed (edit, class 3). A successor recipe has no unopened selection split
   left; any future claim needs a new protocol decision (e.g. new data, or the final subjects).
4. Step 3 multi-view object state — needs InHARD video access (Zenodo now restricted).
