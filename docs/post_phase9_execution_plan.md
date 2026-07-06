# Post-Phase 9 execution plan — quick candidates, Phase 13, efficiency, Phase 10

*STATUS (2026-07-06): executed end-to-end. Step 1a: **PROMOTED** Phase 11
cand. 7 (IKEA 71.1 → 74.6, rule-8 waiver disclosed). Step 1b: screen failed,
negative result recorded (docs/phase12_results.md cand. 5). Step 2:
**PROMOTED** Phase 13 S3 bone+velocity streams (IKEA 74.6 → 78.95; InHARD
negative control; G1/adaptive lost, CTR-GCN gate stays closed). Step D
resumed on user unblock: **PROMOTED** DINOv3 under the S3 config (IKEA
78.95 → 80.79, shuffled-RGB control collapsed to 67.7; InHARD negative).
Step 3: fp16 features pass (+0.33, efficiency default); all PCA dims fail;
ViT-S skipped per precondition. **Final: IKEA 80.79 ± 0.51, InHARD
83.1 ± 1.0 (unchanged), two-eval average 81.9** (Phase 7 reference: 75.0).
Scoreboard stage `dinov3_s3`. Step 4 decision below. Every promotion and
negative result passed adversarial codex review (4 first-round rejections,
all resolved). NTU-60 pretraining remains registered-unscoped.*

*Step 4 decision (gate 4, recorded 2026-07-06): **no Phase 10 training in
this pass.** The error budget Phase 10 was premised on has been eaten from
both sides: same-family-wrong-object fell 2.9 → 2.1 avg-pts ceiling
(DINOv3), cross-family 4.0 → 3.3 (S3), and realistic capture of the
aggregation candidates is well under 1 avg pt. Geometry/timing (cands 6–7)
is **deferred indefinitely** — its raw-RGB data cost is far above its
ceiling; consequence: the 63 GB Drive zip is no longer required by any
scoped work (the quota-aware fetch pipeline remains the documented
fallback if a future pass re-opens it). The three candidate next cycles,
left to an explicit user decision: (a) Phase 10 aggregation from cached
crops via a one-time per-crop extract (object-side, ≤~1 pt expected),
(b) NTU-60 ST-GCN pretraining under S3 (verb-side, registered Phase 12
cand. 4), (c) Branch S sequence-context prior (largest ceiling, separate
operating mode, pairs with Phase 15).*

*2026-07-05. Executes the next accuracy/efficiency pass under plan rev 3
(docs/post_phase7_model_improvement_plan.md). Baselines: current best promoted
model (InHARD = phase7 factorized 83.1 ± 1.0; IKEA = phase9 r5 71.1 ± 1.3;
two-eval average 77.1). Every step ends with a review gate before the next
step's decisions; an on-track check at each gate re-evaluates the ordering
against results so far.*

*All promotion decisions follow plan rev 3's sweep discipline verbatim:
closed candidate lists, seed-0 selection, seeds 1–2 confirmation, 3-seed-mean
promotion, paired McNemar gates vs the current best promoted model, macro-F1
floor, the ±1.5-point confusion guardrail (operationalized in
docs/phase9_results.md), shuffled-RGB re-run on any RGB-pathway change.
WACV R2 target 2026-08-28; no freeze in effect.*

## Ground truth used by this plan

- Training cost (M3 Max, MPS, 60 epochs, factorized): IKEA ≈ 9.5 min,
  InHARD ≈ 35 min per run; 90-epoch IKEA ≈ 14 min.
- The Phase 9 off-rule combo already has 3 seeds on disk
  (`outputs/phase9/ikea_c1_s{0,1,2}`); Step 1a needs no training.
- E3c's smoothing transform was applied ad hoc in Phase 12; Step 1b
  reimplements it as a kept script (`scripts/smooth_processed_xy.py`) and
  verifies it against the `processed_vitpose` → `processed_vitpose_smooth`
  pair before touching the old-pose tensors. *Amended at execution:* exact
  bitwise equality proved unrecoverable (the ad-hoc script's op order
  differed; 25% of x/y elements differ by exactly 1 float32 ulp,
  max |diff| = 1.19e-07). The gate used instead: coordinates within 1 ulp
  (atol 2.4e-7), confidence channel bitwise identical, zero/presence
  structure identical, labels identical — passed on both splits.
- Phase 10 candidates 6–7 (crop geometry/timing) require raw RGB frames; the
  63 GB IKEA zip in `~/Downloads` is retained until the Phase 10 decision.
  Candidates 1–5 (aggregation) need per-crop embeddings — cached crops exist
  (`data/ikea_asm/rgb_crops`), so only re-embedding, no video.
- DINOv3 remains blocked on HF license acceptance (user has requested access;
  Step D of the post-Phase 8 plan resumes when it clears).

## Step 1 — quick registered candidates (IKEA-only)

**1a — Phase 11 candidate 7 (off-rule lr-0.1 combo).** No training. Run
`har.compare` seed-0 vs `outputs/phase9/ikea_r5_s0` on all three events;
check the macro-F1 floor and the ±1.5-pt confusion guardrail on the 3-seed
means. Promote only if exact-label improves AND neither confusion event is
significantly worse vs r5. Record the decision either way in
docs/phase11_results.md (appendix) — including a negative result.

**1b — Phase 12 candidate 5 (smoothed old poses).** Reimplement the E3c
transform as `scripts/smooth_processed_xy.py` (mask-aware 5-frame moving
average on x/y along T, confidence untouched, absent frames stay zero).
Gate: applying it to `processed_vitpose` must reproduce
`processed_vitpose_smooth` (equivalence gate as amended above). Then build
`data/ikea_asm/processed_rcnn_smooth` from `processed`, train seed 0 with
the recipe of whichever IKEA model is promoted after Step 1a's decision,
and screen vs that model's s0. Seeds 1–2 + gates only if the screen wins on
top-1 with verb recall up and object-acc-given-verb not down.

**Review gate 1:** both decisions reviewed (codex) before Phase 13 starts;
results recorded in the respective phase notes.

## Step 2 — Phase 13: skeleton-stream upgrades

Closed list per plan rev 3: (1) bone + velocity streams (velocity
confidence-gated on IKEA), (2) lightweight adaptive graph, (3) CTR-GCN-style
refinement only if contained and MPS-friendly, (4) comparison vs current
fusion with identical RGB features, (5) smoothed input + velocity jointly.

Implementation order: input-stream variants (1, 5) first — they reuse the
existing ST-GCN and are pure data/plumbing; graph variants (2, 3) second.
Seed-0 sweep on IKEA first (cheap, larger headroom), InHARD only for
candidates that win on IKEA (the plan's success criteria emphasize IKEA verb
recall). Multi-stream cost is priced (params + per-segment latency) alongside
accuracy. NTU-60 pretraining (Phase 12 candidate 4) is pulled into this step
*only if* an input-stream variant wins and a pretrained init is directly
compatible with the winning stream config; otherwise it stays registered and
unscoped.

Seed-0 grid (closed; IKEA data = `processed` [old poses] on the promoted
cand. 7 recipe, baseline s0 = 75.66, unless a row says otherwise):

| id | change |
|---|---|
| S1 | + bone stream (parent-relative offsets, masked to present joints) |
| S2 | + velocity stream (temporal diff, confidence-gated on 2dconf) |
| S3 | + bone + velocity |
| S4 | cand. 5: velocity on the smoothed input the Step 1b screen favors |
| G1 | adaptive graph (learnable A-offset, joint input only) |
| SC | combination: best stream row + G1, only if each independently wins |

Win threshold and conflict rules (fixed now): a row wins if seed-0 val
top-1 beats the baseline s0 by ≥ 0.3 with no ±1.5-pt confusion-guardrail
violation; S1/S2/S3/S4 conflict — the best single row among them enters SC;
SC is skipped if fewer than two independent winners exist. CTR-GCN
(candidate 3) is opened only by an explicit gate-2 decision if G1 wins and
the review judges the containment bar met. InHARD: the winning IKEA
configuration (streams only; no confidence gate in 3d format) runs seed-0
on InHARD's own recipe before any promotion decision; InHARD promotion is
assessed separately per the per-dataset rules.

Implementation gate (before any sweep run): the flags-off code path must
reproduce the pre-change 2-epoch CPU history bitwise (Step B's gate), and
the diff passes codex review.

**Promotion bar (plan rev 3):** ≥ 1.5-pt average top-1 gain, or an IKEA gain
large enough to justify the complexity; object-acc-given-verb must not
degrade in a way that suggests the RGB cue is drowned out.

**Review gate 2:** results + on-track check. If no skeleton candidate moves
IKEA verb recall, the verb-side effort passes to Phase 10 timing / Branch S
considerations and the plan re-evaluates.

## Step 3 — Phase 9 group B: efficiency sweep (idle-time work)

Runs in idle compute during Step 2 sweeps (it never blocks a decision):

- fp16 cached embeddings (storage + throughput, accuracy delta).
- PCA 768 → 384 / 256 / 128, fit on train split only, per dataset;
  optional L2 re-norm.
- Crop count K = 1, 2, 4, 8 (uses cached crops; re-embedding only).
- DINOv2 ViT-S vs ViT-B if weights are locally available.

Success: a config within 0.5 top-1 points of the current final model on each
dataset at materially lower embed/storage cost → marked efficiency default
(the sweep-discipline "switch only after Phase 11" precondition is now
satisfied). Accuracy candidates found here (unlikely) follow promotion rules.

**Review gate 3:** efficiency table reviewed; default-switch decision
recorded.

## Step 4 — Phase 10 decision

Informed by Step 2's outcome and the remaining error budget:

- If verb-side mass shrank materially in Step 2, object-side buckets
  (Take-component, attach occlusion) rise in relative importance →
  geometry/timing (candidates 6–7) justify the RGB re-crop cost.
- Aggregation candidates (1–5) can run regardless (cached crops); they are
  cheap and attack the same-verb give-back.
- The 63 GB zip is deleted only if the decision here is "no geometry work".

**Review gate 4:** scope decision recorded before any Phase 10 training.

## Step 5 — wrap-up

Scoreboard rerun on promoted stages, results notes, plan STATUS updates,
memory update, honest accounting vs the frozen Phase 7 reference (75.0) and
the current promoted average (77.1).

## Standing items

- **DINOv3:** resumes the moment HF access clears (user action pending);
  slots in without blocking any step.
- **Phase 14 (skeleton-first routing)** is next after this pass if Step 3
  shows a healthy skeleton stream — registered direction, not scoped here.
- **Branch S** stays opt-in and unopened; revisit at wrap-up.

## Execution order and review discipline

Step 1 → gate → Step 2 (with Step 3 in idle time) → gate → Step 4 → gate →
Step 5. At each gate: a brief on-track review (is the next step still the
highest-value one given what just happened?); adverse findings re-order the
plan rather than pushing through it.
