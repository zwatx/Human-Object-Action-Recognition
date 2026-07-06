# Post-Phase 8 execution plan — Phases 9, 12, 11.6

*STATUS (2026-07-05): executed end-to-end. A: done (docs/phase9_audit.md).
B: done (levers in har.train/evaluate, gate B via CPU-bitwise check).
C: done — **promoted IKEA r5 (warmup 5 + lr 0.1): 66.9 → 71.1 ± 1.3, two-eval
average 75.0 → 77.1** (docs/phase9_results.md; two review rejections fixed
before approval). D: blocked (gated DINOv3, unblock steps recorded).
E: done, **no promotion** — ViTPose poses lose to Keypoint-RCNN under the
ST-GCN despite better per-frame accuracy; diagnostics + E3b/E3c in
docs/phase12_results.md; E4 skipped per gate. F: done, **no promotion** —
imbalance re-test fails its criterion on IKEA too (docs/phase11_results.md).
G: done — outputs/scoreboard_current/ holds the final-model scoreboard
(final_stage per dataset; IKEA=recipe_r5). Open registered items: DINOv3
(user unblock), NTU-60 pretraining (Phase 12 cand. 4, unscoped here).*

*2026-07-04. Executes the Phase 8 recommendation
(docs/phase8_results.md) under plan rev 2
(docs/post_phase7_model_improvement_plan.md). Every step ends with a review
gate: the step's diff/results are reviewed (gpt-5.5 via codex review for code,
fable-5 analysis for results) before the next step starts; adverse findings
adjust course before proceeding.*

*All promotion decisions follow plan rev 2's sweep discipline and promotion
rules verbatim: closed candidate lists, seed-0 selection, seeds 1–2
confirmation, 3-seed-mean promotion, paired McNemar gates, macro-F1 floor,
shuffled-RGB re-run on any RGB-pathway change. Freeze check: WACV R2 target is
2026-08-28; no freeze is in effect today, so promotions update the final model
directly.*

## Ground truth used by this plan

- Training cost (M3 Max, MPS, 60 epochs, factorized): IKEA ≈ 9.5 min,
  InHARD ≈ 35 min per run. Sweeps are wall-clock-feasible; runs execute
  serially in the background.
- Current recipe (both datasets): SGD nesterov, lr 0.05, momentum 0.9,
  wd 1e-4, cosine (no warmup), 60 epochs, batch 32 — inherited untouched from
  the concat model.
- DINOv3 on HF is license-gated and no HF token is configured locally —
  Step D attempts access and records "blocked" rather than substituting an
  unofficial mirror.
- Only 4 IKEA scans are on local disk; `scripts/fetch_ikea_rgb.py` range-fetches
  single scans (~40–510 MB) from the 63 GB Drive zip and hits daily quotas
  (`QuotaExceeded`). Phase 12 therefore needs a checkpointed, quota-aware,
  fetch→pose→delete background pipeline — that pipeline does not exist yet
  and is Step E implementation work (`run_phase4_rgb.py` is the model). Old Keypoint-RCNN poses for all
  scans are cached in `data/ikea_asm/pose_dev3` (371 scans).
- `har.train` currently blocks `--logit-adjust` with `--factorized-head`;
  Step F lifts that restriction after checking why it exists.

## Step A — IKEA tiny-class label/data audit

Cheap de-risking before any training effort targets the tiny classes
(plan rev 2, Phase 9 candidate 0).

1. Metadata stats for the 13 tiny classes (<50 train segments): train/val
   counts, durations, per-video concentration; annotator spread only if the
   raw annotation files (`data/ikea_asm/action_annotations`) expose it —
   processed metadata does not.
2. Visual inspection of existing hand crops (`data/ikea_asm/rgb_crops`) for a
   sample of segments from the 8 zero-accuracy classes.
3. Fetch 1–2 videos containing zero-accuracy segments; extract full frames at
   segment boundaries; verify the label matches what is visible.
4. Output `docs/phase9_audit.md`: each tiny class marked
   `clean / noisy / degenerate`, with evidence.

**Review gate A:** if a class is `degenerate` (unlearnable label noise or
broken segments), it is excluded as a *target* for augmentation/rebalancing
claims (never excluded from eval), and Step C/F expectations are adjusted.

## Step B — implement Phase 9 recipe levers

Surgical additions to `har.train` (+ `har.evaluate` for TTA), each
individually flag-gated, default-off, so existing runs reproduce exactly:

- `--warmup-epochs N`: linear warmup then cosine.
- `--ema DECAY`: weight EMA; EMA weights are evaluated per epoch and saved as
  `best.pt` when they win (checkpoint format unchanged).
- `--augment light|medium`: on-the-fly skeleton augmentation, format-aware:
  - InHARD (3D BVH): rotation about the vertical axis, uniform scale,
    (medium) joint jitter + temporal random crop-resize.
  - IKEA (2D + confidence): small in-plane rotation, scale, translation
    (masked to present joints), (medium) coordinate dropout that zeroes the
    confidence channel too + temporal crop with **nearest-neighbor**
    resampling, so output frames are real input frames and absent-joint
    zeros are preserved exactly. Confidence channel is never jittered.
    Exact ranges fixed in code (src/har/augment.py LEVELS); recorded in the
    run config.
- `--duration-feature`: segment-duration scalar (z-scored on train) appended
  at the fusion layer. Scope note: duration lives only in `*_meta.json`, not
  in the split npz — this lever needs meta→tensor plumbing in train *and*
  evaluate (z-score stats recorded in `config.json` so checkpoints stay
  loadable), a fusion-input dim change in the model, and is the largest item
  in this step.
- TTA in `har.evaluate`: logit averaging over temporal crops of the processed
  skeleton tensor (3 windows at 90% + full). **Skeleton-stream-only by
  design** — the pre-pooled per-segment RGB embedding is held fixed across
  windows, so TTA's deploy cost is extra classifier forwards only (trivial per
  Phase 8: 3.8 ms each), not extra crop/embed work. No mirroring (IKEA classes
  are not left/right symmetric; InHARD picking left/right is explicitly
  asymmetric).
- Class-balanced CE loss (effective-number, for Step F's CB1): implemented
  here with the other levers, flag-gated, since only plain CE / logit-adjusted
  CE / balanced sampling exist today.

Verification: smoke run (3 epochs) per flag on IKEA; and a no-flag
reproduction gate. *Amended at execution:* the MPS ±0.5-pt band proved too
tight (a no-flag 60-epoch MPS rerun landed +0.64 pts — MPS training is
nondeterministic run-to-run), so the gate was replaced by the stronger
CPU-deterministic check: old-code vs new-code 2-epoch CPU histories must be
bitwise identical with flags off. Result: identical (max field diff 0.0).

**Review gate B:** codex review of the diff. No sweep starts until the review
is clean (bugs fixed; taste findings judged).

## Step C — Phase 9 group A seed-0 sweep

Closed grid, per dataset (baseline = existing phase6/7 factorized s0):

| id | change (relative to current recipe) |
|---|---|
| R1 | lr 0.025 |
| R2 | lr 0.1 |
| R3 | wd 5e-4 |
| R4 | epochs 90 |
| R5 | warmup 5 (with lr 0.1) |
| E1 | EMA 0.999 |
| A1 | augment light |
| A2 | augment medium |
| D1 | duration feature |
| T1 | TTA (eval-only, on the existing s0 checkpoint; skeleton-stream-only) |
| C1 | deterministic combination, rule pre-registered below |

C1 combination rule (fixed now, no mid-sweep judgment): C1 applies every
lever whose seed-0 val top-1 beats the baseline s0 by ≥ 0.3 points with no
guardrail violation, with these conflict resolutions: (a) lr takes the single
best value among {0.025, 0.05, 0.1} (R1/R2 vs baseline); (b) R5's warmup
combines with whatever lr won; (c) epochs = 90 iff R4 won; (d) A1 vs A2 takes
the better of the two, never both; (e) T1 stacks on top at eval time
regardless (it is eval-only and priced separately). C1 is skipped if fewer
than two levers win (the best single lever is then the candidate).

≈10 training runs/dataset ≈ 1.7 h IKEA + 6 h InHARD, run serially in the
background. Selection per dataset on seed-0 val top-1 with plan guardrails
(confusion metrics not materially worse); winning levers combine into C1; the
selected candidate (C1 or best single) runs seeds 1–2 and the paired McNemar
gates vs the current best promoted model. Recipes may differ per dataset
(training recipe is per-dataset by construction; feature config is not).

If D1 (duration at the fusion layer) is part of the winner, the shuffled-RGB
control is re-run (rule 6: it alters the fusion head's input).

**Review gate C:** results table + promotion decision reviewed before
proceeding; TTA additionally priced in latency terms (Phase 8 harness) if it
wins.

## Step D — Phase 9 DINOv3 sweep-up

1. Attempt `facebook/dinov3-vitb16-pretrain-lvd1689m` download. If gated
   access fails: record **blocked** in the results note with the unblock steps
   (accept license on HF + `hf auth login`), and continue to Step E — do not
   substitute an unofficial mirror.
2. If accessible: add `dinov3` to `har.embed MODELS`, extract embeddings from
   the *existing* crops (both datasets), `align`, train factorized seed-0 on
   both datasets.
3. If seed-0 wins on either dataset: seeds 1–2, McNemar gates, and the
   shuffled-RGB control re-run (rule 6: RGB pathway change). Promotion per
   plan rules; embedding latency re-measured (ViT-B/16 vs ViT-B/14 cost).

**Review gate D:** accuracy/latency/confusion table reviewed.

## Step E — Phase 12 IKEA pose quality

- **E1 feasibility spike (local scan):** run ViTPose
  (`usyd-community/vitpose-base-simple`, ungated, MPS-friendly) on the local
  Lack_TV_Bench scan. Person boxes come from the cached Keypoint-RCNN
  keypoints (joint bbox + margin) — no object detector enters the method.
  Compare old-vs-new keypoints visually and by confidence stats; measure fps
  on MPS and project full-dataset wall clock.
- **E2 full re-extraction:** two **new scripts** (split at execution so the
  network-bound download can overlap GPU-bound training sweeps):
  `scripts/phase12_fetch_scans.py` (quota-aware fetcher; marks downloads with
  `.phase12_fetched` so pre-existing local videos are never deleted) and
  `scripts/phase12_extract_poses.py` (ViTPose worker: whole-video ffmpeg
  decode → estimate only labeled-segment frames (±2 pad) → write
  `data/ikea_asm/pose_dev3_vitpose/<scan>.npy` → delete only marked videos).
  Scope note: only ~865k of ~1.02M frames sit inside labeled segments;
  `har.ikea_prepare` never reads the rest.
  Cache contract (pre-registered so E3 is a clean pose-only isolation):
  identical layout to the old cache — per-frame `(frame, 17, 3)` COCO-17
  with confidence in channel 2 — and **person selection inherited from the
  old cache**: the ViTPose person box per frame is the old pose's joint bbox
  + margin; frames with no detection in the old cache stay empty in the new
  one. Coverage and person identity are held constant; only keypoint quality
  changes. Quota-aware (on `QuotaExceeded`, sleep and resume); resumable at
  scan granularity; disk stays bounded (one scan at a time, 114 GB free).
- **E3 isolation control:** rebuild the processed IKEA skeleton tensors from
  the new poses into a **separate directory** (`data/ikea_asm/processed_vitpose`;
  never overwrite `data/ikea_asm/processed`), retrain factorized with new
  poses + **old** crops/RGB features, seed 0. If verb recall / top-1 improve:
  seeds 1–2 + gates. InHARD untouched.
- **E3 follow-ups (pre-registered 2026-07-05, after E3's seed-0 loss):**
  E3 seed-0 lost 2.35 pts to the same recipe on old poses with verb recall
  flat. Diagnostics: coordinates align, but the new poses carry more
  high-frequency twitch (train jitter 0.0082 vs 0.0057 normalized units per
  frame; acc/vel ratio 1.50 vs 1.37) — ViTPose is per-frame with a per-frame
  box inherited from the old cache, so it is spatially accurate but
  temporally noisier, and the ST-GCN evidently rewards temporal stability.
  Two variants, closed list, seed-0 screen then full gates for any winner:
  - **E3b (plan candidate 3, confidence handling):** affine-rescale the new
    confidence channel to the old distribution (train stats: 0.806/0.197 →
    0.518/0.236, clipped to [0,1], present joints only), tensors otherwise
    identical.
  - **E3c (new candidate — temporal smoothing):** mask-aware 5-frame moving
    average on x/y along T (confidence untouched), motivated by the measured
    high-frequency noise. Registered here before running.
- **E4 (only if E3/E3b/E3c pays):** regenerate crops from new wrists,
  re-embed, retrain — the separately-measured system effect.

**Review gate E:** E1 output reviewed before E2 starts (keypoint quality must
be visibly/statistically better, else RTMPose fallback or stop); E3 reviewed
before E4.

## Step F — Phase 11 candidate 6: IKEA imbalance re-test

IKEA-only, on the then-current best promoted IKEA config. Closed candidates:

| id | change |
|---|---|
| L1 | logit-adjusted loss τ=0.5 (restriction lifted in `har.train`) |
| L2 | logit-adjusted loss τ=1.0 |
| B1 | balanced sampler |
| CB1 | class-balanced CE (effective-number, β=0.9999; implemented in Step B) |

Success is Phase 11.6's: tiny-class recall and macro-F1 up without top-1 or
confusion damage (macro-F1 floor from the plan applies). Seed-0 select,
seeds 1–2 confirm, gates as usual. Step A's audit verdicts scope the claims:
gains on `degenerate` classes are not claimed as fixes.

**Review gate F:** results reviewed; promotion decision recorded.

## Step G — wrap-up

- Rerun `scripts/phase8_scoreboard.py` pointed at the final promoted stages
  (extend its `DATASETS` config if runs moved).
- Results notes per step under `docs/`; update
  `docs/post_phase7_model_improvement_plan.md` status and memory.
- Honest accounting: every claim vs the frozen Phase 7 reference and vs the
  current best promoted model, per plan rules.

## Execution order and idle-time rule

A → B → C → D → E → F → G. Strictly serialized *decisions*; long waits
(Drive quota sleeps in E2) may overlap with *implementation* work of the next
step, but no training result is compared against a baseline that a pending
promotion decision could invalidate.

## Blockers policy

A blocked substep (DINOv3 gating, Drive quota exhaustion) is recorded with
unblock instructions and skipped past; it never silently substitutes a
different method.
