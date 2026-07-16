# Phase 15 results — continuous-stream baseline (Stage A + C1)

Executed 2026-07-06 per docs/phase15_execution_plan.md. Continuous-stream
numbers are a separate operating mode; no trimmed-clip promotion happens
here. Unless noted, runs are seed 0 with outputs under outputs/phase15/.

> **Withdrawal notice (2026-07-09):** every result below that consumes
> "LIVE Stage B RGB" is non-citable pending regeneration. A pre-training
> audit found BVH/RGB clock drift and a future-frame edge in the 6 Hz decode
> path. Skeleton-only and oracle-RGB results are unaffected. Artifact contract
> v3 rejects all affected files and enforces exact clocks plus prior-slot
> causal sampling.

## G1 sanity gate — PASSED

Segment-aligned mode (one window per GT segment, exact boundaries, oracle
RGB where the run is a fusion run) recovers trimmed accuracy on every model:

| model | segment-aligned | trimmed reference |
|---|---|---|
| IKEA dinov3_s3_s0 (oracle RGB) | 81.2 | 80.4 (s0) / 80.79 ± 0.51 mean |
| InHARD factorized_dinov2_s0 (oracle RGB) | 83.9 | 83.1 ± 1.0 mean |
| IKEA skel-S3 diagnostic (A2, no RGB) | 69.65 | 69.65 (its own trimmed best) |

The harness reproduces the trimmed contract; streaming gaps below are real.

## Stage A baselines (default windows: IKEA W=72/stride 12, InHARD W=120/stride 15)

Single numbers at the train-subset-selected tau (IKEA tau=0.5, InHARD
tau=0.7, selected on macro-F1 per the registered rule); full tau curves in
each stream_report.json.

| run | frame acc | macro-F1 | F1@50 | edit | bg FP | detect | onset med |
|---|---|---|---|---|---|---|---|
| A3 IKEA dinov3_s3 oracle-RGB | 26.5 | 0.176 | 0.041 | 31.2 | 0.84 | 0.46 | 2.3 s |
| A2 IKEA skel-S3 (honest lower) | 21.9 | 0.094 | 0.022 | 21.1 | 0.82 | 0.36 | 3.0 s |
| A3 InHARD factorized oracle-RGB | 34.4 | 0.197 | 0.064 | 55.8 | 0.71 | 0.35 | 1.8 s |
| A1 InHARD skel (phase0 run) | 32.2 | 0.133 | 0.053 | 48.0 | 0.59 | 0.24 | 1.8 s |

Headline: **trimmed 80.8/83.1 collapses to 26/34 frame accuracy online** —
the gap Phase 1 found survives the current models essentially intact. The
honest IKEA fusion number lies in the bracket [A2 21.9, A3 26.5] until
Stage B (live per-window crops) runs. Oracle RGB adds only ~2-5 pts over
skeleton-only: the streaming failure is not the RGB pathway.

## Error decomposition (share of wrong frames at the selected tau)

| | bg FP | missed | boundary | interior same-fam | interior cross-fam | interior ungrouped |
|---|---|---|---|---|---|---|
| IKEA A3 (tau .5) | 17% | 10% | 12% | 1% | 11% | 49% |
| InHARD A3 (tau .7) | 37% | 21% | 19% | 0% | 2% | 22% |

Two distinct failure modes:

1. **No background concept** (dominant on InHARD, large on IKEA): at tau=0
   the models label 97-100% of background frames as actions; raising tau
   only converts bg FPs into missed actions one-for-one (frame accuracy is
   nearly flat in tau). Confidence thresholding cannot fix this →
   **Step 4 gate is open: T1 background-class training is justified on both
   datasets.**
2. **Interior misclassification at the wrong time scale** (dominant on
   IKEA): 60% of IKEA wrong frames are interior errors, mostly involving
   ungrouped (non-verb-family) classes whose segments are long; the fixed
   3 s window cannot represent them. Same-family object confusion is
   irrelevant online (≤1.4%) — the trimmed-clip strength carries over.

## C1 window sweep (at selected tau)

| dataset | W (frames) | frame acc | macro-F1 | F1@50 | onset med |
|---|---|---|---|---|---|
| IKEA | 48 | 21.8 | 0.175 | 0.047 | 1.7 s |
| IKEA | 72 (reg. default) | 26.5 | 0.176 | 0.041 | 2.3 s |
| IKEA | 96 | 31.8 | 0.171 | 0.061 | 2.9 s |
| IKEA | **128** | **41.5** | 0.168 | **0.101** | 3.4 s |
| InHARD | **60** | **43.9** | **0.263** | **0.153** | 1.5 s |
| InHARD | 90 | 39.1 | 0.232 | 0.104 | 1.8 s |
| InHARD | 120 (reg. default) | 34.4 | 0.197 | 0.064 | 1.8 s |
| InHARD | 180 | 29.9 | 0.156 | 0.030 | 1.7 s |

The datasets want opposite windows, both consistent with their median
action durations (IKEA 2.9 s with a long tail to 8.8 s at p75; InHARD
1.9 s): InHARD 2 s window = +9.5 frame-acc pts AND better latency; IKEA
still rising at W=128 (frame acc +15 pts over default, macro-F1 slightly
down — long segments dominate frame mass). Caveat: tau was selected on the
default-window tuning subset, not re-selected per window. → C2 two-scale
voting (72+128 on IKEA) is the registered next inference-side candidate.

## Multi-seed confirmation (seeds 0-2, scripts/phase15_seeds.sh)

All four adopted T1 variants retrained on seeds 1-2 and stream-evaluated at
the registered configs (tau 0). Mean ± population std:

| config | frame acc | macro-F1 | F1@50 | bg FP |
|---|---|---|---|---|
| IKEA T1 skeleton | 55.8 ± 0.5 | 0.159 ± 0.001 | 0.188 ± 0.005 | 0.59 ± 0.02 |
| IKEA T1-fusion (oracle) | 61.4 ± 0.2 | 0.228 ± 0.005 | 0.262 ± 0.003 | 0.55 ± 0.01 |
| InHARD T1 skeleton | 45.7 ± 0.4 | 0.227 ± 0.008 | 0.136 ± 0.006 | 0.54 ± 0.01 |
| InHARD T1-fusion (oracle) | 54.2 ± 0.6 | 0.330 ± 0.006 | 0.181 ± 0.003 | 0.37 ± 0.01 |

Every adoption survives with seed noise an order of magnitude smaller than
the effects claimed (T1 vs trimmed-trained deltas are +34/+13 pts). These
means replace the seed-0 numbers below as the citable streaming results.

## Final adopted streaming configs (seed-0, end of pass)

Honest track (skeleton-only, deployable as-is, no oracle):

- **IKEA: T1 W=72 tau=0 — frame acc 56.4, macro-F1 0.160, F1@50 0.189**
  (was 21.9 with the trimmed-trained model; median onset 2.1 s).
- **InHARD: T1 W=60 tau=0 — frame acc 45.4, macro-F1 0.216, F1@50 0.141**
  (was 32.2; median onset 1.5 s).

Oracle-RGB track (upper bound; reported separately from completed live S1):

- **IKEA: T1-fusion W=72 tau=0 — frame acc 61.2, macro-F1 0.221,
  F1@50 0.265.**
- **InHARD: T1-fusion W=60 tau=0 — frame acc 54.9, macro-F1 0.338,
  F1@50 0.185.** The prior live-feature evaluation is withdrawn. Corrected
  contract-v3 S1 completed and was not promoted; exact results are in the
  finish-line confirmation section below.

## Decisions

- G1 passed → harness trusted and retained as the Phase 15 measurement tool.
- Step-4 gate OPEN (background-related errors — bg FP + missed + boundary —
  are 76% of InHARD wrong frames and 38% of IKEA's, and thresholding
  provably can't trade out of them): T1 background
  class is the highest-priority training-side candidate.
- C1 adopted directionally (InHARD W=60 improves both gate metrics at the
  selected tau; IKEA needs C2 before adopting a single window).
- Remaining Step-3 candidates to run: C2 two-scale voting, C3 smoothing,
  C4 hysteresis, C5 Branch-S Viterbi (largest expected gain: assembly
  grammar + explicit background state directly attacks both failure modes).
- Corrected Stage B (live-RGB streaming) is complete for InHARD and supports
  only the bounded non-promotion result below. IKEA fusion remains
  oracle-only.

## Step 3 — inference-side candidates (run 2026-07-06, seed-0, oracle-RGB)

All candidates implemented in the harness as strictly causal post-processing
(--window2 / --smooth / --tau-lo / --transitions + causal forward decoding;
C5's background emission is the declared heuristic 1 - max p, since the
model has no background output). Bigram transition matrices fit on
train-split annotations only (outputs/phase15/trans_{ikea,inhard}.json).
Adoption rule: improve BOTH frame macro-F1 and F1@50 at the tau re-selected
per candidate on the train subset (by macro-F1).

Val metrics at each candidate's train-selected tau:

| config | frame acc | macro-F1 | F1@50 | edit | bg FP |
|---|---|---|---|---|---|
| IKEA base (W=72, tau .5) | 26.5 | 0.176 | 0.041 | 31.2 | 0.84 |
| IKEA C2 = W 72+128 voting (tau .5) — REVOKED, see review #2 | 37.8 | 0.174 | 0.089 | 39.6 | 0.78 |
| IKEA C2+C5 (tau 0) — rejected | 39.1 | 0.149 | 0.135 | 55.4 | 0.72 |
| IKEA C5 alone (tau .5) | 28.8 | 0.158 | 0.072 | 51.5 | 0.73 |
| IKEA C3 ema/median, C4 | — worse or flat on both gate metrics — | | | | |
| InHARD base (W=120, tau .7) | 34.4 | 0.197 | 0.064 | 55.8 | 0.71 |
| **InHARD C1 = W 60 (tau .7) — ADOPTED** | **43.9** | **0.263** | **0.153** | 52.1 | 0.66 |
| InHARD C3/C4/C5 on W=60 | — none beat W=60 alone on both — | | | | |

Findings:
- **InHARD W=60 at tau 0.7 adopted (34.4 → 43.9).** IKEA C2's original
  adoption (38.5/.184) was an artifact of a harness bug (W2 windows scored
  with W1 oracle features — review #2 finding 1); corrected, C2 fails the
  macro-F1 gate (.174 vs .176) and the adoption is revoked. Frame acc +11
  and F1@50 x2 still make two-scale voting worth revisiting in a
  T1-fusion context. No downstream impact: T1/T1-fusion superseded C2 as
  the IKEA configs before any conclusion depended on it.
- C5's grammar prior consistently fixes *structure* (edit +20, best bg FP,
  F1@50 up to 0.136 in C2+C5) but suppresses rare classes (macro-F1 down)
  — its background-emission heuristic floods low-confidence rare-class
  windows. Revisit C5 after T1: with a trained background output the
  decoder no longer needs that heuristic, and Step 4 measures that variant
  directly.
- C3 smoothing and C4 hysteresis are dead on both datasets — errors are
  not update-level jitter, consistent with the decomposition.

## Step 4 — T1 background-class training: ADOPTED (largest single lever)

scripts/phase15_t1_prepare.py builds window-sampled streaming training data
(IKEA: W=72, stride 24, >=50% overlap labeling, background = last class;
28,807 train / 13,287 val windows, bg fraction 0.19/0.17,
data/ikea_asm/processed_t1). Skeleton-only S3, cand.7 recipe, seed 0,
window-level val 65.1% → outputs/phase15/ikea_t1_skel_s3_s0. The harness
maps the trained "background" class to background and excludes it from
action metrics. T2 (window jitter) is subsumed: T1's training windows are
already sampled off-boundary by construction.

Val at each config's train-selected tau (IKEA, skeleton-only unless noted):

| config | frame acc | macro-F1 | F1@50 | edit | bg FP |
|---|---|---|---|---|---|
| A2 trimmed-trained (tau .5) | 21.9 | 0.094 | 0.022 | 21.1 | 0.82 |
| oracle-RGB C2 fusion (tau .5), for scale — corrected | 37.8 | 0.174 | 0.089 | 39.6 | 0.78 |
| **T1 (tau 0) — ADOPTED** | **56.4** | **0.160** | **0.189** | 40.7 | **0.56** |
| T1 + C2 window2=128 | 55.2 | 0.145 | 0.209 | 38.9 | 0.54 |
| T1 + C5 trained-bg decode (tau .5) | 54.8 | 0.136 | 0.242 | 42.0 | 0.53 |

- **T1 = +34.5 frame-acc pts over the same architecture trained on trimmed
  clips (21.9 → 56.4), with bg FP 0.82 → 0.56 and F1@50 x8.6** — and it is
  an HONEST number: skeleton-only, no oracle RGB, no future frames. It also
  beats the oracle-RGB fusion config on frame acc and F1@50. The Step-2
  decomposition called this: background handling was the dominant error,
  and no inference-side patch matched training it in.
- C5 rejected again even with the trained background emission (F1@50 .242
  but macro-F1 .160 → .136; the bigram prior itself favors frequent
  classes, not just the old heuristic). Consistent verdict: grammar priors
  trade rare-class coverage for structure — usable only if a use case
  values F1@50 over class coverage.
- T1's macro-F1 (.160) still trails oracle fusion (.184): rare classes are
  where RGB helps → T1-fusion, below.

### T1-fusion (IKEA) — ADOPTED as the oracle-RGB config

Same T1 windows + oracle per-window DINOv3 features at TRAINING time too
(scripts/phase15_t1_prepare.py --rgb-source; assignment mirrors the eval
oracle: max-overlap GT segment, else most recent past, else zeros), cand.7
recipe + S3, window-val 71.8% → outputs/phase15/ikea_t1_fusion_s0. Val at
train-selected tau=0:

| config | frame acc | macro-F1 | F1@50 | edit | bg FP |
|---|---|---|---|---|---|
| T1 skeleton-only (tau 0) | 56.4 | 0.160 | 0.189 | 40.7 | 0.56 |
| **T1-fusion oracle-RGB (tau 0) — ADOPTED** | **61.2** | **0.221** | **0.265** | **56.3** | 0.54 |

Improves every metric simultaneously — the only candidate this pass to do
so. Carries the oracle-crop-timing asterisk (features cached from GT
segments); T1 skeleton-only remains the honest headline until Stage B.
### InHARD T1 — ADOPTED as the honest config

Twin prep (data/processed_xsubject_t1: 11,793 train / 4,599 val windows,
bg 0.30/0.35, W=60, first-frame-root translation, no derived streams —
InHARD rejects them), phase-0 recipe (lr 0.05, 60 ep), window-val 58.0% →
outputs/phase15/inhard_t1_skel_s0. Val at train-selected tau=0:

| config | frame acc | macro-F1 | F1@50 | edit | bg FP |
|---|---|---|---|---|---|
| A1 trimmed-trained skeleton (W=120, tau .7) | 32.2 | 0.133 | 0.053 | 48.0 | 0.59 |
| A3 oracle-RGB fusion (W=60, tau .7) | 43.9 | 0.263 | 0.153 | 52.1 | 0.66 |
| **InHARD T1 skeleton-only (tau 0) — ADOPTED (honest)** | **45.4** | 0.216 | 0.141 | 47.4 | **0.55** |

T1 beats the honest baseline on every metric (+13.2 frame-acc pts) and
even passes the oracle fusion config on frame accuracy while being
deployable as-is.

### InHARD T1-fusion — ADOPTED for the oracle track; honest track unchanged

Same InHARD T1 windows + oracle per-window DINOv2 features at training
time (window-val 73.2%, outputs/phase15/inhard_t1_fusion_s0). Val at
train-selected tau=0:

| config | frame acc | macro-F1 | F1@50 | edit | bg FP |
|---|---|---|---|---|---|
| T1 skeleton-only (honest) | 45.4 | 0.216 | 0.141 | 47.4 | 0.55 |
| **T1-fusion, oracle RGB — ADOPTED (oracle track)** | **54.9** | **0.338** | **0.185** | **58.7** | **0.36** |
| T1-fusion, LIVE Stage B RGB — **WITHDRAWN** | 46.6 | 0.206 | 0.097 | 41.5 | 0.32 |

Under oracle features T1-fusion improves everything (macro-F1 +0.12 —
the rare-class story repeats). No conclusion may be drawn from the withdrawn
LIVE row. The registered follow-up was live-trained T1-fusion after a
corrected Stage B extraction over all 29 train recordings plus the nine
validation recordings. That follow-up completed and failed the registered
three-seed F1@50 promotion gate, as recorded below.

## Stage B — prior live-RGB streaming result **WITHDRAWN**

The v1 artifacts in data/rgb_stream_features/inhard/ used a nominal 120 Hz
clock plus a constant offset even though the recordings are ~119 Hz. They
also lacked a conservative guard around FFmpeg's 6 Hz frame selection. The
resulting values are retained below only as an audit trail and are not
citable. Contract v3 uses each BVH's exact frame period, a prior-slot causal
safety lag, explicit decode-unavailable sentinels, and strict loader checks.

Trimmed-trained promoted fusion model, W=60, tau .7:

| RGB source | frame acc | macro-F1 | F1@50 | bg FP |
|---|---|---|---|---|
| oracle (GT-segment cached) | 43.9 | 0.263 | 0.153 | 0.66 |
| LIVE Stage B — **WITHDRAWN** | 33.4 | 0.182 | 0.083 | 0.76 |
| honest T1 skeleton-only, for scale | 45.4 | 0.216 | 0.141 | 0.55 |

The prior comparison and its causal diagnosis are withdrawn with the live
row. Corrected contract-v3 evaluation is reported below; it does not revive
the withdrawn values or their causal interpretation.

## Review (gpt-5.5 codex, read-only)

Four findings, all addressed and all runs regenerated:
1. InHARD segment-aligned mode originally used globally decimated positions
   (phase-shifted ≤3 raw frames vs training's per-segment `s:e:step`);
   fixed to the exact training sampling — G1 went 83.7 → 83.9. The sliding-
   window path deliberately keeps global decimation (a deployed system has
   no access to segment phase); the ≤25 ms jitter is part of the honest
   streaming condition.
2. Onset latency was timestamped at the first agreeing window instead of
   the sustain-confirming one (optimistic by one stride); fixed — all onset
   medians in this doc include the correction (+~0.5 s).
3. Unmapped InHARD annotation classes now abort instead of silently
   dropping.
4. Empty recordings/pose caches are skipped explicitly.
All accuracy/F1/edit/bgFP/detection numbers were unchanged by the fixes.

## Review #2 (gpt-5.5 codex, read-only — Stage B + Step 3/4 harness additions)

Six findings were fixed at the time; the later clock/sampling audit below
supersedes the Stage B validation and withdraws its affected runs:
1. BLOCKER: --window2 scored W2 windows with W1 oracle features → fixed
   (per-window-span reassignment); **C2's IKEA adoption revoked** on the
   corrected numbers (above).
2. T1-fusion + --rgb-oracle without --oracle-data would silently use
   window-level meta and all-zero RGB → now hard-fails (no completed run
   was affected; all T1-fusion evals passed the overrides).
3. C5 decode branch could never emit background at tau=0 → fixed (argmax
   over all states incl. the decoder background); all C5 rejections stand
   on re-run.
4. --smooth median inherited the EMA default param (k=0, silent NaNs) →
   validated; the reported median runs had passed k=3 explicitly.
5. Stage B windows with unavailable RGB recycled the last frame → a first
   zero-feature sentinel was added. The later audit found partial decoded
   chunks also needed explicit handling, so the associated live result is
   withdrawn.
6. Stage B fetch driver regained Phase 3's free-space guard and volume
   cleanup.
The oracle span and non-Stage-B findings remain clean. The prior causality
and clock-alignment conclusions are explicitly superseded.

## Review #3 (independent pre-training audit, 2026-07-09)

The audit stopped S1 before training and withdrew all prior live artifacts:

1. The nominal 120 Hz BVH conversion drifted from the recordings' actual
   ~119 Hz clock by up to ~3.4 s. Early windows could sample future RGB.
2. FFmpeg's 6 Hz filter may source a native frame just after its nominal
   slot. Contract v3 therefore selects the prior slot unconditionally and
   records the nominal 1/6 s causal safety lag.
3. A truncated decoded chunk could clamp later updates to its final frame.
   Those updates now receive a zero feature and an explicit
   `decode_unavailable` classification instead.
4. Version/source/alignment/sampling/model/recording, exact grids, frame
   periods, decimation steps, RGB timestamps, dimensions, and finiteness are
   all hard-validated. Legacy artifacts cannot enter preparation or eval.

S0 and every skeleton-only/oracle-RGB result are unaffected. Corrected Stage
B contract-v3 extraction passes for all 38 recordings: 32,805 windows,
32,367 true detections, 438 reused centers, zero fallback/decode/zero/EOF
windows, and maximum clock residual 4.205 ms. Fifteen focused Stage
B/streaming regression tests pass.

## Finish-line S0/S1 confirmation (contract v3)

S1 seed 0 passed the registered gate against matched S0 at tau 0, which
authorized seeds 1–2 for S0 and S1. All six runs used the frozen 60-epoch
recipe and the same nine xsubject validation recordings.

| variant | seed | frame accuracy | macro-F1 | F1@50 |
|---|---:|---:|---:|---:|
| S0 stride-15 skeleton | 0 | 0.4480 | 0.2538 | 0.1333 |
| S0 stride-15 skeleton | 1 | 0.4538 | 0.2383 | 0.1331 |
| S0 stride-15 skeleton | 2 | 0.4549 | 0.2514 | 0.1313 |
| **S0 mean** | — | **0.4522** | **0.2478** | **0.1325** |
| S1 live-trained fusion | 0 | 0.4828 | 0.2843 | 0.1517 |
| S1 live-trained fusion | 1 | 0.4741 | 0.2719 | 0.1321 |
| S1 live-trained fusion | 2 | 0.4677 | 0.2798 | 0.1326 |
| **S1 mean** | — | **0.4749** | **0.2787** | **0.1388** |

S1 improved the three-seed mean over S0 by 0.0227 frame accuracy and 0.0308
macro-F1, but only 0.00625 F1@50. Against the existing T1 three-seed mean
(0.4570 / 0.2266 / 0.1358), S1 improved by 0.0178 / 0.0521 / 0.00298.
Both F1@50 deltas miss the registered 0.01 minimum. **Decision: do not
promote S1; keep the existing T1 as the citable streaming model.** Per the
no-replacement rule, no repair run or substitute experiment was opened.

## Artifacts

- Harness: src/har/stream_eval.py (IKEA + oracle-RGB + segment-aligned +
  segmentation metrics). A2 diagnostic model:
  outputs/phase15/ikea_skel_s3_s0 (never promoted).
- Reports: outputs/phase15/{g1_*,a1_*,a2_*,a3_*,c1_*,tau_*}/
