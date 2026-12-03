# Object/contact observability pilot

Status: registered before collection  
Scope: six new subjects, development-only  
Target events: 480  
Protected-final data: excluded

## Decision this pilot must make

This pilot tests whether causal object identity and hand-object state are observable
well enough to justify a fused model. It does not select an architecture or tune
the existing P13/P14 recordings.

Collection is staged at an immutable G2-A checkpoint. Record N01 and N02 session
01 first (80 events total), freeze their captures and annotations, and run the
observability, agreement, causal oracle, shortcut, wrong-object, and shuffled-object
checks below in both leave-one-subject-out directions. Only a pass authorizes the
remaining 400 G2-B events. A review result permits one camera or annotation repair
and at most 20 replacement events; it does not authorize merger training.

Proceed to model training only when all of these conditions pass:

- At least 95% of target events have usable causal object-state visibility.
- G2-A contains 32 double-annotated events across its two 40-event subjects; the
  eventual six-subject protocol contains 96 double-annotated events (20% of 480).
- Cohen's kappa is at least 0.85 for object identity and contact state.
- Median annotator disagreement on action boundaries is at most 0.20 seconds.
- A leave-one-subject-out linear oracle improves target macro-F1 by at least 0.10.
- The oracle improves both component classes by at least 0.15.
- Shuffled-object and wrong-object controls remove at least half of the oracle gain.
- Subject, session, scene, and object-location shortcut probes remain at chance.

A failed condition changes the observation or task contract. It does not authorize
more model tuning.

## Participants and repetitions

Recruit six people who do not appear in the current InHARD development protocol.
Assign anonymous identifiers `N01` through `N06`; do not encode identity in file
paths beyond those identifiers.

Each subject completes two separately initialized sessions. Every session contains
10 repetitions of each target action:

| Class | Action | Per session | Per subject | Pilot total |
|---|---|---:|---:|---:|
| 2 | Take screwdriver | 10 | 20 | 120 |
| 3 | Put down screwdriver | 10 | 20 | 120 |
| 8 | Take component | 10 | 20 | 120 |
| 9 | Put down component | 10 | 20 | 120 |
| | Total | 40 | 80 | 480 |

The two sessions must have a physical reset between them: reposition the camera,
move the work surface, re-place both objects, and restart synchronization. This
prevents one static scene from acting as the object label.

## Capture contract

Record synchronized skeleton and RGB at their native rates. Preserve source
timestamps and a monotonic capture clock; do not align streams by file duration
alone.

For G2-A machine replay, each closed session uses exactly one standard BVH file
and one single-camera MP4 file. The completed manifest follows
[g2a_session_manifest_schema.json](g2a_session_manifest_schema.json): it names a
nonempty `recording_id` and `scene_id` and records decoded native frame counts
and dimensions. Every annotation `recording` equals the manifest `recording_id`. The RGB
timestamp array is the exact per-frame MP4 presentation-timestamp sequence
reported by `ffprobe`; the skeleton array advances by the exact BVH
`Frame Time`, with one value per decoded frame. Declared native rates must equal
those decoded timings. Synchronization uses the fixed
`pulse_frame_anchor_v1` mapping: register the RGB and skeleton frames containing
the same pulse, and record their absolute timestamp residual, which must equal
the decoded value and be no greater than 0.020 seconds. Unsupported formats or
layouts fail closed rather than being converted implicitly.

Before each session:

1. Place the screwdriver and component in independently randomized positions from
   four marked regions.
2. Record a visible synchronization pulse or clap that is recoverable in every
   stream.
3. Confirm that both hands, both objects, the pickup surface, and the release
   surface remain visible throughout a practice take/put-down pair.
4. Record the camera transform, skeleton transform, frame rates, dropped-frame
   counters, and synchronization residual in the session manifest.
5. Abort and reset the session if object scale, blur, occlusion, or time alignment
   makes the object state uncertain during the practice pair.

Action order must be randomized in balanced blocks containing all four actions.
The next action must not be inferable from a fixed sequence, object position, or
session number. Keep verbal prompts and operator motion outside the captured
workspace when possible.

## Causal annotation contract

Use [object_contact_annotation_schema.json](object_contact_annotation_schema.json)
for every event. All frame indices refer to the synchronized RGB timeline; the
session manifest carries the mapping into the skeleton timeline.

The completed annotation is an observation-only schema v2 artifact. It contains
no class or verb field, and its independently observed object and state values
must not be copied or checked against the randomized target schedule. The
schedule remains the only evaluation-label authority. Evaluators join it by the
exact receipt-validated `event_id` only after constructing every causal feature
row.

Because the registered capture is balanced by object, each subject's 40 blinded
main annotations must contain 16 through 24 `screwdriver` observations and 16
through 24 `component` observations. This fixed pre-data structural band is
checked only on aggregate observed-object counts; no observation is compared
with its scheduled object or any other hidden schedule label.

Both registered builders use the annotation's generic `frames.decision_frame`.
DINOv2 decodes that entire RGB frame; it never selects a crop, frame, or feature
path from the observed object or the hidden evaluation label. Skeleton inference
maps the same RGB timestamp to the latest nonfuture BVH update.

Annotate only what is independently observed:

- Observed object identity: `screwdriver` or `component`.
- Any observed hand-object state transitions among `no_contact`, `contact`,
  `grasped`, and `released`.
- Generic event onset, causal decision, and event offset frames.
- Per-event visibility for the object, hand-object contact, and release surface.
- Missingness reason when the causal observation is not usable.

The schema does not prescribe a transition count or class-specific state
sequence. Transition frames must be monotonic, lie between event onset and the
causal decision frame, and reflect only states observed by that time. A released
state makes release-surface visibility relevant; otherwise an observation can be
usable with `release_surface: false` when object identity and contact are visible.

An observation at frame `t` may use frames up to and including `t`. It may not use
future frames to choose the decision state or decision frame. Event onset and
offset are generic observed motion bounds used for agreement only and never enter
the oracle feature vector. Annotators may review future frames only in a separate
adjudication artifact that is never exposed to the causal feature or oracle
pipeline.

## Annotation QA

G2-A freezes 32 double annotations across `N01` and `N02`: four events in each
subject/class stratum. Its primary QA file is an exact, assignment-ordered copy
of those 32 complete objects from the receipt-bound main annotation streams;
the agreement runner reconstructs that subset from the freshly validated closed
sessions and rejects any mismatch before computing metrics. The secondary file
is the independent blinded annotation stream for the same 32 events.

The eventual six-subject protocol separately freezes 96 double annotations,
which is 20% of its 480 events, stratified by subject, session, class, and
object-location region. In both stages, annotators receive event-ID-only
assignments, cannot see target class/verb/scheduled-object fields, and cannot see
each other's observations. The two stage counts are distinct and neither may be
substituted for the other.

Compute agreement before adjudication:

- Cohen's kappa for object identity.
- Cohen's kappa for contact state at each registered transition.
- Absolute onset and offset disagreement in seconds.
- Visibility agreement for object, contact, and release surface.

Adjudicate only after the agreement report is frozen. Preserve both original
annotations, the adjudicated label, the adjudicator, and a reason code. Do not
silently replace an annotation.

## Observability report

The pre-model report must include:

- Counts and visibility rates by subject, session, class, object, and location.
- Dropped-frame and synchronization residual distributions.
- Boundary disagreement and kappa values before adjudication.
- Missingness and occlusion reasons.
- Object scale and hand-object visibility within the registered full frame.
- Per-subject event support and duration distributions.
- Subject, session, background, and object-location shortcut probes.

The 95% visibility gate is computed from the canonical `visibility.usable` field.
Object identity and hand-object contact must be visible. Release-surface
visibility is additionally required when a release is causally observed; it is
not required for a take observation with no observed release.

## Oracle and controls

Freeze the annotations and six subject identifiers before running the oracle.
Evaluate six leave-one-subject-out folds with one fixed linear recipe. No
hyperparameter may be selected using the held-out subject.

Run exactly four conditions:

1. Skeleton endpoint labels only.
2. Object/contact oracle labels only.
3. Skeleton plus correctly aligned object/contact oracle labels.
4. Negative controls: a seeded within-subject/session/causal-state permutation of
   observed object identity whose changed fraction must be within the
   pre-registered inclusive `[0.25, 0.75]` band, and an always-opposite matched
   wrong-object intervention whose changed fraction is exactly `1.0`.

Both mappings are regenerated from the immutable oracle rows. They change only
the observed object one-hot, record the shuffled changed fraction, keep all
state/visibility/skeleton values bit-identical, and must produce distinct feature
matrices and predictions. Mapping strength and aggregate observed-object support
are structural prerequisites and fail closed before any control metric is
evaluated; neither band may be tuned from the captured results.

Report target macro-F1, every target-class F1, every held-out subject delta,
wrong-object confusion, and subject-clustered confidence intervals. The pilot passes
only when the registered absolute and relative gates pass without averaging away a
negative subject.

## Data layout and immutable receipts

Use this layout:

```text
pilot_root/
  protocol.json
  subjects/N01/session_01/
    session_manifest.json
    skeleton/
    rgb/
    annotations/
  ...
  qa/
    double_annotation_assignments.json
    agreement_report.json
    adjudication_log.json
  oracle/
    split_manifest.json
    report.json
    negative_controls.json
  receipts/
```

Every manifest and report records its schema version, source hashes, command,
subject roles, and protected-final exclusion. Raw captures are immutable after
session close. Corrections create versioned annotations and an adjudication record;
they do not overwrite raw media or prior labels.

Before G2 data exists, validate merger plumbing against the diagnostic-only legacy
cache replay:

```bash
/home/zwatx/code/har-true-s3-cpu-2026-07-27/package/har_hpc/.venv/bin/python \
  scripts/m0_replay_learned_merger.py \
  --cache data/phase16_fusion_s0 \
  --phase38-predictions outputs/phase38/target_fusion_smoke_s0/calibration_predictions.npz \
  --out outputs/m0_learned_merger_replay
```

This replay must report the Phase16/Phase38 provenance gaps and exit successfully.
It is not out-of-fold evidence and cannot train or promote the learned stacker.
G2 must emit the strict `har_expert_prediction_cache` contract with row-level fold
and expert-training-subject provenance before merger training becomes eligible.

## Stop rules

- Stop collection immediately if synchronization or visibility fails during the
  practice pair; repair the setup before recording target events.
- Stop after the six-subject observability report if any quality gate fails.
- Stop after the oracle if its target gain is below 0.10, either component-class
  gain is below 0.15, any held-out subject regresses, or controls retain more than
  half of the claimed gain.
- If causal object state cannot meet these gates, reduce the deployable task to
  verb-level recognition or redesign the camera setup. Do not start a fused-model
  sweep.
