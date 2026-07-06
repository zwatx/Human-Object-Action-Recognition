# Post-Phase 7 model improvement plan

*2026-07-04, revision 3. Scope: improve the model after the Phase 6/7
factorized-fusion milestone. This is intentionally independent of advisor,
venue, or submission planning. It is a research/engineering roadmap for
accuracy, speed, efficiency, and deployability.*

*Revision 2 folds in the self-review (comparison discipline, sweep discipline,
paired-test gates, shuffled-control promotion rule) and new accuracy levers
(pose quality phase, DINOv3, training-recipe sweep, crop geometry/timing,
exploratory branches).*

*Revision 3 (2026-07-05, after the post-Phase 8 execution pass) pre-registers
three candidates that earlier results flagged for registration: Phase 11
candidate 7 (the Phase 9 off-rule lr-0.1 combination), Phase 12 candidate 5
(E3c-style temporal smoothing applied to the old Keypoint-RCNN poses), and
Phase 13 candidate 5 (smoothed skeleton input + velocity stream jointly).
No other candidate list changes.*

## Current baseline

The current final model is the factorized DINOv2 hand-region fusion model:

| evaluation | top-1 | macro-F1 | same-verb conf. | cross-verb |
|---|---:|---:|---:|---:|
| InHARD xsubject | 83.1 ± 1.0 | 0.786 ± 0.025 | 5.1 ± 0.7 | 7.7 ± 1.5 |
| IKEA ASM cross-env | 66.9 ± 1.4 | 0.394 ± 0.014 | 8.3 ± 0.8 | 14.8 ± 0.6 |

Unweighted top-1 average across the two main evaluations:

`(83.1 + 66.9) / 2 = 75.0%`

## North star

Raise the two-evaluation top-1 average while preserving the reason the model is
interesting: cheap skeleton + frozen hand-region appearance, no object detector,
no boxes or masks, no RGB fine-tuning, and honest object-confusion reporting.

### Target bands

| band | requirement |
|---|---|
| Minimum useful improvement | average top-1 ≥ 76.5%, with no major object-confusion regression |
| Strong improvement | average top-1 ≥ 78.0%, with same-verb confusion still below half the IKEA baseline |
| Stretch | average top-1 ≥ 80.0%, or ≥ 78.0% with a large speed/latency win |

Macro-F1 floor for every band: neither dataset's macro-F1 may drop more than
one population std below its Phase 7 value (InHARD 0.786 ± 0.025,
IKEA 0.394 ± 0.014). The top-1 target must not be reached by feeding head
classes at the expense of tiny ones.

The average can improve through InHARD, IKEA, or both, but IKEA is the larger
accuracy headroom: 66.9 vs 83.1.

## Guardrails

- Keep the Phase 6/7 factorized model frozen as the *reference baseline*:
  every headline improvement claim is reported against it.
- Promotion decisions are paired against the *current best promoted model*
  (the model the candidate would replace). Once a candidate promotes, later
  phases compare against it, and headline claims are additionally reported
  against the frozen Phase 7 reference so gains are never double-counted.
- Keep 3-seed reporting for any candidate that might replace the final model.
- Use seed-0 paired McNemar tests for claims against the comparison model:
  exact-label accuracy, `pooled_confusion_event`, and `pooled_cross_verb_event`.
- Report top-1, macro-F1, pooled verb recall, same-verb confusion, cross-verb,
  and object-accuracy-given-verb together; do not optimize top-1 alone.
- Track speed as a first-class metric: crop extraction, embedding time,
  model inference, and end-to-end per-segment latency.
- Do not add object detectors, boxes, masks, or RGB fine-tuning unless a later
  phase explicitly opens a separate "stronger supervision" branch. A 2D pose
  estimator swap is *not* an object detector and stays inside the method's
  constraints.
- Prefer small controlled changes over backbone churn.
- Before starting any phase that could replace the final model, confirm
  whether an external freeze date applies; promotions after a freeze target
  the next milestone, not in-flight documents.

### Sweep discipline

Phases 9–13 contain many candidate configurations evaluated on the same val
sets used for reporting; there is no held-out test set anywhere in this
project. To limit selection overfitting:

- Candidate lists in this plan are *closed* lists. Adding a candidate requires
  editing this plan first, not improvising mid-sweep.
- Sweep and select on seed 0 only; run seeds 1–2 only for the selected
  candidate before it touches a decision gate.
- Promotion requires winning on the 3-seed mean, never on the best seed
  (the mirror image of the "no extra seeds to smooth a result" rule).
- Do not switch the default feature configuration mid-stream: Phase 9's
  efficiency winner, if any, becomes the default only after Phase 11, so the
  accuracy phases never train on a moving substrate.

## Phase 8 — Measurement, bottlenecks, and error budget

### Question

Where is the next percentage point most likely to come from, and what does it
cost in latency?

### Work

1. Build a single scoreboard over the current final model:
   - per-dataset and averaged top-1
   - macro-F1
   - object-confusion metrics
   - per-family exact-label movement
   - confusion transitions
   - per-stage latency
2. Add an error budget for IKEA and InHARD:
   - same-family wrong object
   - wrong verb family
   - ungrouped/remainder errors
   - tiny-class failures
   - occlusion-limited failures
3. Produce a ranked list of fixable error buckets.
4. Feasibility checks that later phases depend on:
   - Does the InHARD crop pipeline preserve left/right hand identity?
     (Phase 10 candidate 1 is InHARD-feasible only if yes; IKEA crops come
     from pose wrists so identity exists there.)
   - Disk and download cost for NTU-60 2D-pose pretraining (Phase 12).
   - Are any InHARD/IKEA videos still on local disk for re-measuring crop
     extraction latency, or must that stage be timed on a fetched sample?

Latency is measured on the M3 Max under MPS in two conditions: batch-1
streaming (deployment-shaped) and batched offline (training/eval-shaped).
Reported numbers name the condition.

### Success criteria

- One generated scoreboard file.
- One short Phase 8 results note.
- Clear recommendation for which branch should run first: crop/object stream,
  factorized head, skeleton/pose stream, or inference policy.

### Why first

The current model may be limited by different things on each dataset. InHARD
has little headroom and a Put-down regression; IKEA has large top-1 headroom
and known cross-verb/object tradeoffs. The next work should attack the largest
fixable bucket, not the most fashionable architecture.

## Phase 9 — Cheap sweeps: training recipe, features, and efficiency

### Question

How much accuracy and speed is available without touching the architecture?

### Candidate 0 — tiny-class label/data audit (pre-sweep, added post-Phase 8)

Before augmentation or rebalancing work targets the IKEA tiny classes, audit
the 13 classes with <50 train segments (metadata stats, crop/frame
inspection). Classes judged `degenerate` (label noise, broken segments) are
excluded as *targets* for tiny-class improvement claims — never excluded from
evaluation. Rationale: 8 of these classes sit at 0.0% accuracy across all
seeds; if their labels are unreliable, "fixable" is mis-stated for ~11% of
IKEA's error mass.

### Candidates — group A: training recipe (near-free accuracy)

1. Hyperparameter retune under the factorized head: LR, weight decay, epochs,
   schedule/warmup. The current hyperparameters were tuned for the concat
   model; the factorized head inherited them untouched.
2. Weight EMA.
3. Skeleton augmentation suite, per dataset: random rotation/scaling, joint
   jitter, temporal random crop, coordinate dropout. (InHARD is 3D BVH;
   IKEA is 2D + confidence — augmentations must respect each format.)
4. Test-time augmentation: logit averaging over multiple temporal windows per
   segment. Mirroring only if class semantics are left/right symmetric on the
   dataset in question. TTA's latency cost is priced by the Phase 8 harness
   and reported alongside any gain.
5. Segment-duration scalar concatenated at the fusion layer (cheap,
   individually ablated — drop it if it does not clearly pay).

### Candidates — group B: features and efficiency

6. DINOv3 swap (sweep *up*): same pipeline, one model-name change. Cheapest
   experiment in the plan; run early.
7. DINOv2 small vs base (sweep *down*), if available locally.
8. Crop count sweep: `K = 1, 2, 4, 8`. Note the coupling with Phase 10:
   the best K under mean pooling may not be the best K under a learned
   aggregator, so Phase 10's winner re-checks K.
9. Embedding compression:
   - float16 cached embeddings
   - PCA 768 → 384 / 256 / 128 / 64, fit on the train split only, per
     dataset (fitting on all embeddings would leak across the
     cross-subject/cross-env boundary)
   - optional L2 re-normalization after compression
10. Segment-level feature caching format:
    - size on disk
    - load time
    - training/evaluation throughput

### Success criteria

- Group A: a retuned recipe that improves the 3-seed average top-1 goes
  through the promotion rules like any other candidate.
- Group B: identify a cheaper configuration within 0.5 top-1 points of the
  current final model on each dataset, or prove the current feature setup is
  worth its cost. If DINOv3 improves accuracy at similar cost, it is an
  accuracy candidate, not an efficiency one, and follows the promotion rules.
- Record end-to-end latency and storage tradeoffs.

### Decision gate

- If a cheaper setup preserves average top-1 within 0.5 points and reduces
  embedding/storage cost materially, mark it as the efficiency default — but
  per the sweep discipline, the switch happens only after Phase 11.
- If accuracy drops more than 1 point, keep the current features and move on.

## Phase 10 — Better crop aggregation and hand representation

### Question

Can the object stream recover the factorized head's same-verb give-back and
lift top-1 without reopening the cross-verb leak?

### Candidates

1. Preserve left and right hand streams separately instead of averaging all
   crops immediately. (Gated on the Phase 8 feasibility check: InHARD's
   blob-detection crops may not carry hand identity; if not, this candidate
   is IKEA-only.)
2. Mean + max pooling over crop embeddings.
3. Tiny learned attention over the K crop embeddings.
4. Visibility/quality-weighted pooling:
   - crop exists / crop confidence
   - crop area or hand-localization quality
   - temporal distance from segment center
5. Multi-crop summary features:
   - first / middle / last crop embeddings
   - delta between early and late hand-region appearance
6. Crop geometry sweep: crop box scale (tight vs added context), input
   resolution (224 vs 448), and a tight + wider-context crop pair. This
   attacks two named error buckets directly: Take component (small parts
   invisible pre-grasp in tight low-res crops) and IKEA attach (hands occlude
   the part at contact).
7. Crop timing selection: bias crop sampling toward the pre-contact approach
   phase using wrist velocity from the pose stream, instead of uniform
   sampling — for occlusion-limited classes the part is only visible before
   the hands close on it.

### Success criteria

- Primary gate (paired): seed-0 McNemar vs the comparison model shows
  exact-label improvement, and `pooled_confusion_event` /
  `pooled_cross_verb_event` are not significantly worse.
- Descriptive bands (secondary, not pass/fail on their own): IKEA same-verb
  confusion stays in the neighborhood of 8.3 ± 0.8; IKEA cross-verb stays at
  or below 14.8 ± 0.6, or any regression is explicitly traded against a
  larger top-1 gain.
- Full promotion as the new final model requires ≥ 1.0 point average top-1
  improvement. A smaller but McNemar-significant gain with no latency cost
  and no confusion regression may still be *adopted* as a free win without
  claiming the promotion band.

### Decision gate

- Promote only if it improves average top-1 and keeps the object-confusion
  story coherent.
- If attention helps only tiny classes with unstable variance, keep it as an
  exploratory result rather than a new final method.

## Phase 11 — Factorized-head refinements

### Question

Can we keep the verb-boundary protection while making object decisions sharper
inside each family?

### Candidates

1. Add explicit auxiliary losses:
   - family classification loss
   - object-within-family loss
   - exact-label loss retained as the main objective
2. Separate object heads per family instead of one global object head.
3. Family-aware label smoothing:
   - smooth within family less than across family
   - or penalize cross-family probability mass more directly
4. Small regularizer on cross-family leakage.
5. Calibration-aware decision rule:
   - family first when family confidence is high
   - fallback to full class distribution when family confidence is low
6. IKEA-only imbalance re-test: logit adjustment / balanced sampling /
   class-balanced loss. Phase 1's "balancing does not help" verdict was
   InHARD-specific (13 classes, mild imbalance); IKEA has 31 classes, severe
   imbalance, and macro-F1 0.394. Success here is tiny-class recall and
   macro-F1 up without top-1 or confusion damage.
7. *(registered 2026-07-05)* IKEA-only: the Phase 9 exploratory combination
   **lr 0.1 + warmup 5 + wd 5e-4 + 90 epochs**. Already trained on 3 seeds
   (`outputs/phase9/ikea_c1_s{0,1,2}`, 74.6 ± 0.8) but excluded from Phase 9
   promotion because it violated the pre-registered C1 combination rule
   (docs/phase9_results.md "Selection correction"). Registering it here makes
   it a legitimate candidate; no retraining needed — evaluation is the
   standard paired gates vs the current best promoted IKEA model (phase9 r5),
   the macro-F1 floor, and the ±1.5-point confusion guardrail
   operationalized in phase9_results. Known risk carried in: its seed-0
   `pooled_confusion_event` was significantly worse than the phase6 baseline
   (p = 0.0076); the decision here is made against r5, not the old baseline,
   and a significant confusion regression vs r5 fails the gate. **Rule 8
   waiver (explicit):** promotion rule 8's sequencing (chosen on seed 0,
   *then* confirmed on seeds 1–2) is not satisfiable for this candidate —
   all three seeds pre-date this registration. The registration waives
   rule 8 for this candidate only, with the mitigations disclosed: no
   additional seeds may be run (the existing three are the evidence, good or
   bad), every other rule applies unweakened, and any resulting promotion
   must carry the waiver in its results note. Rationale: retraining could
   not cure the post-hoc selection either; the alternative — ignoring a
   candidate that dominates the promoted model on every seed — would leave
   later phases comparing against a model known not to be the best.

### Success criteria

- Primary gate (paired): seed-0 McNemar vs the comparison model — exact-label
  improved on IKEA, `pooled_cross_verb_event` not significantly worse, and
  InHARD exact-label not significantly worse.
- Descriptive: improve IKEA top-1 beyond 66.9; recover some of the 7.2 → 8.3
  same-verb give-back from Phase 6; InHARD top-1 staying near 83.1 ± 1.0
  (the old "≥ 82.0" floor is retained as a sanity band, not a pass/fail).

### Decision gate

- If the head refinement improves IKEA but hurts InHARD, treat it as
  dataset-specific and do not replace the shared final model.
- If it improves the two-eval average and preserves the Phase 6/7 object story,
  promote it.

## Phase 12 — Pose quality and skeleton pretraining (IKEA-focused)

### Question

Is the IKEA skeleton stream limited by pose-estimation quality rather than by
model capacity?

### Why this phase exists

IKEA's skeleton-only baseline is 51.0 vs InHARD's 76.6, and IKEA's poses come
from Keypoint-RCNN — a 2019-era estimator with visibly noisy keypoints. The
factorized head routes every decision through family confidence, so
verb-stream gains compound through the whole model. This may be the single
largest IKEA lever in the plan, and it is a data swap, not an architecture
change.

### Candidates

1. Re-extract IKEA poses with a modern 2D estimator: ViTPose (pure-PyTorch
   port in `transformers`, MPS-friendly) or RTMPose (ONNX runtime). Same
   ST-GCN recipe.
2. Isolation control: first retrain with new poses + the *old* crops and
   features, so the pose effect is measured alone. IKEA crops are extracted
   from pose wrists, so new poses move crop centers; regenerating crops is a
   second, separately-measured step (system effect), run only if step 1 pays.
3. Revisit keypoint-confidence handling once the new poses exist (the input
   channel already exists; a better estimator changes its distribution).
4. Skeleton pretraining: initialize the IKEA ST-GCN from NTU-60 2D-pose
   pretraining (COCO-17 layout matches). Gated on the Phase 8 disk/download
   feasibility check.
5. *(registered 2026-07-05)* Mask-aware 5-frame moving-average smoothing of
   x/y (confidence untouched) applied to the **old Keypoint-RCNN** processed
   tensors — E3c's exact transform on the promoted input. Motivation: E3c
   recovered most of ViTPose's loss and beat the old poses on verb recall
   (0.802 → 0.834), and the old poses carry frame-to-frame jitter too
   (0.0057 normalized units). Seed-0 screen with the r5 recipe against r5;
   standard 3-seed + McNemar gates if the screen wins. Success criteria are
   the phase's own: verb recall and top-1 up, object-acc-given-verb not down.

### Success criteria

- IKEA verb recall and family accuracy up; top-1 up.
- Object-accuracy-given-verb not down (the RGB cue must not be drowned out).
- InHARD is untouched by this phase; its numbers must not change.

### Decision gate

- The pose swap is dataset-specific by construction (InHARD's BVH mocap needs
  no replacement); promotion here means the IKEA side of the final model
  updates, under the standard paired tests.
- If new poses do not move verb recall, the IKEA bottleneck is elsewhere —
  record that and let Phases 10/11/13 carry the IKEA effort.

## Phase 13 — Skeleton-stream upgrades

### Question

Can a stronger pose stream improve family/verb recognition while the RGB stream
continues to supply object identity?

### Candidates

1. Add bone and velocity streams to the existing ST-GCN recipe. On IKEA,
   confidence-gate the velocity stream: differentiating noisy keypoints
   amplifies jitter, so expect stream-level results to diverge between the
   clean BVH skeletons and estimated 2D poses.
2. Try a lightweight adaptive graph variant.
3. Try CTR-GCN-style topology refinement only if the implementation stays
   contained and MPS-friendly.
4. Compare against the existing factorized fusion using identical RGB features.
5. *(registered 2026-07-05, from Phase 12's consequences)* Temporally smoothed
   skeleton input + velocity stream **jointly**: velocity computed on
   mask-aware-smoothed x/y (the E3c transform), confidence-gated on IKEA.
   Rationale recorded in docs/phase12_results.md — differentiating raw noisy
   keypoints amplifies jitter; smoothing first attacks that directly. Both
   pose sources (old Keypoint-RCNN, ViTPose-smoothed) are legal inputs here;
   whichever the Phase 12 candidate-5 screen favors is used.

Run this phase after Phase 12 where possible: architecture comparisons should
use the best available pose input, or CTR-GCN-vs-ST-GCN conclusions will be
confounded by keypoint noise.

### Success criteria

- Improve verb recall and top-1, especially on IKEA.
- Do not reduce object-accuracy-given-verb in a way that suggests the RGB cue
  is being drowned out.
- Keep training and inference practical on the current hardware.

### Decision gate

- Promote only if the average top-1 gain is at least 1.5 points or the IKEA
  gain is large enough to justify the added complexity.
- Otherwise keep it as a backbone control.

## Phase 14 — Conditional inference, calibration, and abstention

### Question

Can the system be faster and safer by using RGB only when it matters?

### Candidates

1. Skeleton-first routing:
   - run pose model first
   - invoke RGB/factorized fusion only for low-confidence predictions or
     confusable verb families
2. Confidence calibration:
   - temperature scaling
   - expected calibration error
   - reliability diagrams
3. Abstention/reject policy:
   - reject low-confidence object decisions
   - separate "needs more observation" outcome for HRC use
4. Cost-sensitive metrics:
   - high penalty for wrong object within the same verb
   - high penalty for cross-family action changes

### Success criteria

- Maintain average top-1 within 0.5 points of the full final model.
- Reduce average RGB embedding calls materially on easy segments.
- Improve calibration or selective-risk curves.

### Decision gate

- If conditional inference saves meaningful latency without accuracy loss,
  promote it as the deployment policy.
- If it complicates the system without a real speed win, keep full fusion.

## Phase 15 — Continuous-stream harness

### Question

Does the trimmed-segment model remain useful when actions arrive in continuous
video with background and boundaries?

### Work

1. Build a continuous evaluation harness before changing the model:
   - sliding windows
   - background/no-action class
   - onset latency
   - false-positive rate
   - action-boundary tolerance
2. Evaluate the current final model as-is.
3. Add smoothing or simple temporal post-processing only after baseline
   continuous metrics exist.

### Success criteria

- Honest continuous-video baseline.
- Clear gap between trimmed accuracy and streaming behavior.
- No claims based on prefix-masked trimmed clips alone.

### Decision gate

- This phase is not required to improve the trimmed top-1 average.
- Run it when deployability matters more than another trimmed-clip point.

## Exploratory branches (opt-in, never headline)

These change the task definition or the compute envelope, so they live outside
the phase ladder. Opening one is a deliberate decision recorded in this plan,
and their results are reported as separate operating modes.

### Branch S — Sequence-context inference

Assembly is grammatical: after picking up a leg, "attach leg" is far more
likely than "attach shelf". A transition prior or lightweight HMM over
consecutive segments within a video uses only label order — no new
supervision. IKEA's ordering structure is strong, so the ceiling may be
substantial. But it converts independent trimmed-clip inference into
sequence-aware inference: it is a *separate operating mode*, never mixed into
headline trimmed-clip numbers, and pairs naturally with the Phase 15 harness.

### Branch V — Frozen video-encoder hand clips

A frozen V-JEPA 2 or VideoMAE embedding of a short hand-region *clip* (versus
per-frame DINOv2) captures hand-object interaction dynamics — the thing that
separates align from attach when the part looks identical. Still frozen,
still detector-free, but materially heavier per segment. Open only if the
Phase 8 error budget shows a large interaction-dynamics bucket that crop
geometry/timing (Phase 10) fails to close.

## Promotion rules

A candidate can replace the current final model only if it satisfies all of:

1. Runs on both main evaluations unless explicitly marked dataset-specific
   (a dataset-specific promotion must leave the other dataset's numbers
   unchanged or not significantly worse).
2. Reports 3-seed mean ± population std.
3. Includes paired seed-0 McNemar vs the current best promoted model on all
   three events: exact-label, `pooled_confusion_event`, and
   `pooled_cross_verb_event`.
4. Improves the two-eval top-1 average or gives a clearly valuable
   speed/calibration tradeoff.
5. Does not hide object-confusion regressions.
6. If the candidate changes the RGB pathway (features, crops, pooling, head),
   the shuffled-RGB control is re-run and the gain must still collapse —
   the capacity/regularization explanation must stay dead.
7. Headline improvement claims are additionally reported against the frozen
   Phase 7 reference baseline.
8. Selection followed the sweep discipline: chosen on seed 0, confirmed on
   seeds 1–2, promoted on the 3-seed mean.

## Recommended order

1. Phase 8: measurement, error budget, feasibility checks.
2. Phase 9: cheap sweeps (recipe + features). DINOv3 and the recipe retune are
   cheap enough to run regardless of what Phase 8 finds.
3. Then branch on the Phase 8 error budget:
   - If IKEA errors are dominated by verb-family mistakes → Phase 12 (pose
     quality) before Phases 10/11.
   - If same-family object errors dominate → Phases 10 and 11 first.
4. Phase 13: skeleton-stream upgrades (after Phase 12 where possible).
5. Phase 14: conditional inference/calibration.
6. Phase 15: continuous-stream harness.

The measurement phase plus the cheap sweeps and the first accuracy branch are
the best path to improving the current 75.0% average. The later phases improve
deployability and ceiling, but they should not crowd out the cheaper
object-stream, head-refinement, and pose-quality work.

## Explicit non-goals for this plan

- No advisor or conference planning.
- No paper-framing decisions.
- No object detector route unless a separate strong-supervision branch is
  opened deliberately.
- No sequence-context results in headline trimmed-clip numbers (Branch S is a
  separate operating mode).
- No broad repo refactor.
- No new dataset as a prerequisite for the next model-improvement pass.
- No extra seeds just to smooth an inconvenient result.
