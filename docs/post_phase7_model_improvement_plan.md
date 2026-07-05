# Post-Phase 7 model improvement plan

*2026-07-04, revision 2. Scope: improve the model after the Phase 6/7
factorized-fusion milestone. This is intentionally independent of advisor,
venue, or submission planning. It is a research/engineering roadmap for
accuracy, speed, efficiency, and deployability.*

*Revision 2 folds in the self-review (comparison discipline, sweep discipline,
paired-test gates, shuffled-control promotion rule) and new accuracy levers
(pose quality phase, DINOv3, training-recipe sweep, crop geometry/timing,
exploratory branches).*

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
