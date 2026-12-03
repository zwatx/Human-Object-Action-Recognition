# G2-A capture and evaluation runbook

Use the registered Python environment throughout:

```bash
PY=/home/zwatx/code/har-true-s3-cpu-2026-07-27/package/har_hpc/.venv/bin/python
ROOT=data/g2a_object_contact_pilot
export PYTHONPATH="$PWD/src"
```

No evaluator can replace missing physical capture. Preparation is safe to run
alone, but recording requires each participant, an operator, the synchronized
camera, and the skeleton system. Independent annotation requires two people who
cannot see each other's labels.

## Prepare

The target must be absent or empty. This writes frozen schedules, blinded
assignments, and visibly draft templates; it writes no media, events, metrics, or
receipts.

```bash
$PY scripts/g2a_prepare_capture.py --pilot-root "$ROOT"
```

## Record and annotate

Record `N01/session_01` and `N02/session_01` in their frozen schedule order. For
every session preserve exactly one continuous native MP4 RGB file and one
standard BVH skeleton file, native source
timestamps, a monotonic capture clock, transforms, native rates, dropped-frame
counters, a visible synchronization pulse and residual, causal visibility, and
five RGB frames of post-release stability. Independently randomize the two object
regions exactly as scheduled.

Replace each draft with a separately created `session_manifest.json` and
`annotations/events.json`; never rename a draft and treat its placeholders as
evidence. Put them at `rgb/capture.mp4` and `skeleton/capture.bvh`, and list both
with SHA-256 in `raw_capture_hashes`. Follow
`docs/model_recovery/g2a_session_manifest_schema.json`: set nonempty
`recording_id` and `scene_id`; use schema version 2, `mp4_video_v1` /
`single_camera_rgb_v1`, and `bvh_v1`; record exact decoded frame counts, width,
and height. Set the
RGB timestamp array to the exact per-frame MP4 presentation timestamps from
`ffprobe -show_entries frame=best_effort_timestamp_time`; set skeleton timestamp
steps and its declared rate from the BVH `Frame Time`. The close command decodes
both files and compares every timestamp and both rates. In `synchronization`, set
`recipe` to `pulse_frame_anchor_v1`, identify the zero-based RGB and skeleton
frames containing the same pulse, and record the absolute timestamp residual;
the decoded residual must match and be no greater than 0.020 seconds. The
manifest must say `status: "complete"` and bind `schedule_sha256`; every event's
`recording` must equal `recording_id`.

The main annotator completes all 40 `annotations/events.json` rows per subject.
Annotator B independently uses `qa/secondary_assignments.json` for the 32 QA
events. Assignment files contain event IDs and media lookup only: target class,
verb, and scheduled object are hidden. Completed schema-v2 observations contain
no class or verb field and use `observed_object` only for the identity visible in
the media. Each subject's blinded main stream must contain 16 through 24
observations of each object across its 40 events; this band is fixed before data
collection and is never checked against individual schedule labels.

G2-A uses exactly 32 double annotations across `N01` and `N02`, with four events
in every hidden subject/class stratum. The eventual six-subject protocol uses
96 double annotations across 480 events. Do not substitute either stage's count
for the other.

## Close both sessions

Closing is write-once. If validation fails, repair the incomplete manifest or
annotation; if a valid receipt already exists, do not overwrite it.

```bash
$PY scripts/g2a_close_session.py --pilot-root "$ROOT" --subject N01
$PY scripts/g2a_close_session.py --pilot-root "$ROOT" --subject N02
```

## Freeze the primary QA subset

After both sessions close, generate `qa/primary_annotations.json` by copying the
complete assigned objects from the receipt-bound main streams in
`primary_assignments.json` order. This write-once command opens no schedule and
therefore reveals no hidden class, verb, or scheduled-object label:

```bash
$PY - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
event_ids = json.loads(
    (root / "qa/primary_assignments.json").read_text()
)["event_ids"]
main_rows = {}
for subject in ("N01", "N02"):
    rows = json.loads(
        (
            root
            / "subjects"
            / subject
            / "session_01"
            / "annotations"
            / "events.json"
        ).read_text()
    )
    for row in rows:
        if row["event_id"] in main_rows:
            raise SystemExit(f"duplicate main event_id: {row['event_id']}")
        main_rows[row["event_id"]] = row
selected = [main_rows[event_id] for event_id in event_ids]
with (root / "qa/primary_annotations.json").open("x") as handle:
    json.dump(selected, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
PY
```

Save the independently completed `qa/secondary_annotations.json` in its
`secondary_assignments.json` order before agreement and before any adjudication.
The agreement runner hashes both QA files, reconstructs the primary subset from
the fresh closed-session tree, and rejects any missing, duplicate, extra,
reordered, or changed primary object before kappa or boundary metrics run.

## Evaluate

Build both registered inputs, run agreement before adjudication, then run the
scientific reports in the order below. Run these literal commands from the
repository working directory; `ROOT` and every `--out` may be relative and are
resolved canonically before exact-root containment is checked. The skeleton
builder strictly loads the hash-pinned clean Phase32 ST-GCN and causal TCN
checkpoints; the cache builder uses the local-only frozen DINOv2 revision and the
entire RGB frame at each observation's generic causal decision frame.

```bash
$PY scripts/g2a_build_skeleton_endpoint.py --pilot-root "$ROOT" \
  --endpoint-run outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0/endpoint \
  --temporal-run outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0/temporal \
  --contract-data data/processed_xsubject_phase16 \
  --device cpu \
  --out "$ROOT/oracle/skeleton_endpoint_predictions.json"

$PY scripts/g2a_build_dinov2_cache.py --pilot-root "$ROOT" \
  --device cpu \
  --out "$ROOT/probe/dinov2_feature_cache.json"

$PY scripts/g2a_agreement.py --pilot-root "$ROOT" \
  --primary "$ROOT/qa/primary_annotations.json" \
  --secondary "$ROOT/qa/secondary_annotations.json" \
  --out "$ROOT/qa/agreement_report.json"

$PY scripts/g2a_two_way_oracle.py --pilot-root "$ROOT" \
  --skeleton-predictions "$ROOT/oracle/skeleton_endpoint_predictions.json" \
  --out "$ROOT/oracle/report.json"

$PY scripts/g2a_negative_controls.py --pilot-root "$ROOT" \
  --oracle "$ROOT/oracle/report.json" \
  --out "$ROOT/oracle/negative_controls.json"

$PY scripts/g2a_shortcut_probes.py --pilot-root "$ROOT" \
  --feature-cache "$ROOT/probe/dinov2_feature_cache.json" \
  --out "$ROOT/shortcut_probes/report.json"

$PY scripts/g2a_frozen_feature_probe.py --pilot-root "$ROOT" \
  --feature-cache "$ROOT/probe/dinov2_feature_cache.json" \
  --oracle "$ROOT/oracle/report.json" \
  --out "$ROOT/probe/report.json"
```

The shortcut recipe is frozen in
`docs/model_recovery/g2a_shortcut_recipe.json`: four deterministic folds derived
from the balanced capture blocks (never row position), 199 full-procedure
refits under label permutation,
permutations, empirical chance, and a conservative `chance + 0.10` accuracy
tolerance with permutation p-value at least 0.05. Session is a single-level
covariate in G2-A, so the check proves it is absent from model inputs and reports
it as structurally non-informative. Any other nuisance with fewer than two levels
or fewer than four rows per level enters review and cannot authorize G2-B.

The feature cache must come from receipt-bound real RGB media and the exact frozen
DINOv2 encoder provenance returned by `har.embed.dinov2_spatial_provenance()`.
Production APIs and CLIs have no synthetic-data option. Tests may inject private
in-memory evaluators, but their receipts are permanently ineligible for
production readiness.

The negative-control runner regenerates the exact seeded
within-subject/session/causal-state mapping and fails before fitting metrics unless
its changed fraction is in the inclusive `[0.25, 0.75]` band. The separate
matched wrong-object intervention must change exactly `1.0` of rows. These
pre-data limits and the 16–24 per-object subject support band must not be tuned
from results.

## Status

```bash
$PY scripts/g2a_readiness.py --pilot-root "$ROOT" \
  --out outputs/g2a_readiness_20260729_v9/readiness_report.json
```

G2-B is authorized only when physical structure, agreement, oracle, component
gains, controls, shortcuts, probe, causal exclusions, builder receipts, exact
media/model hashes, and a fresh closed-session tree all replay as passed.
`training_authorized` is always false and no training command is emitted.

## Recovery

Draft preparation is deterministic, so a never-used empty kit can be recreated at
a new path and its schedules compared. Do not delete or overwrite a receipt or
scientific report. A capture error requires a new registered session/replacement
event decision; an annotation correction requires a versioned annotation and
adjudication record after agreement is frozen. Missing media, hashes, predictions,
or nuisance support stays blocked—no report or evaluator can infer it.
