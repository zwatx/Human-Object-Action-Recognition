# Phase 3 metric fix proposal

*2026-07-02. Proposed by a gpt-5.5 codex review. **APPLIED 2026-07-02**: `object_identity_metrics` corrected (+ `cross_verb_rate`, old value kept as `takeput_supergroup_confusion_rate`), all phase0/1/3 reports and summaries recomputed from saved `val_preds.npz` via `scripts/recompute_object_metrics.py`, RGB probes re-run, docs updated. All four expected corrected values in the validation table below were reproduced exactly (0.090 / 0.054 / 0.067 / 0.044).*

## Problem

The Phase 0/1/3 docs describe the pooled object-identity metric as:

> object confusion rate = P(correct verb, wrong object)

For the separate `Take` and `Put down` rows, `har.evaluate.object_identity_metrics`
matches that definition. For the reported `pooled` row, it does not.

Current behavior in `src/har/evaluate.py` builds `pooled` by merging all Take and
Put-down classes into one super-group:

```python
groups["pooled"] = sorted({i for ids in groups.values() for i in ids})
```

Then it counts any prediction that remains inside that merged super-group but is
not the exact class as `object_confusion_rate`. That means a verb swap such as:

```text
Take component -> Put down component
```

is counted as object confusion, even though the object is the same and the verb is
wrong. This conflates two different failure modes:

- same-verb, wrong-object errors: the intended Gap 1 metric
- cross-verb Take/Put-down errors: a motion/temporal classification error

The consequence is that the reported pooled object-confusion rate partly masks the
Phase 3 object-cue effect. DINOv2 fusion reduces true same-verb object confusion
more strongly than the current pooled number suggests.

## Desired definition

Keep the per-verb metrics unchanged:

- `Take`: true class is one of the Take-X classes; predicted class is evaluated
  inside the Take-X group.
- `Put down`: true class is one of the Put-down-X classes; predicted class is
  evaluated inside the Put-down-X group.

For the pooled metric, aggregate the separate verb groups without merging their
prediction spaces:

```text
pooled_n =
  count(true in Take-X or Put-down-X)

pooled_verb_recall =
  count(true in Take-X and pred in Take-X)
  + count(true in Put-down-X and pred in Put-down-X)
  / pooled_n

pooled_object_acc_given_verb =
  count(exact correct among same-verb Take/Put-down predictions)
  / count(same-verb Take/Put-down predictions)

pooled_object_confusion_rate =
  count(true in Take-X and pred in Take-X and pred != true)
  + count(true in Put-down-X and pred in Put-down-X and pred != true)
  / pooled_n
```

Optionally report cross-verb Take/Put-down errors separately:

```text
pooled_cross_verb_rate =
  count(true in Take-X and pred in Put-down-X)
  + count(true in Put-down-X and pred in Take-X)
  / pooled_n
```

This preserves the original scientific intent: isolate whether the model gets the
verb family right but chooses the wrong object noun.

## Minimal implementation plan

1. Update `object_identity_metrics` in `src/har/evaluate.py`.
   - Keep the existing `Take` and `Put down` outputs unchanged.
   - Replace the current merged-supergroup `pooled` calculation with an explicit
     aggregation over the separate verb groups.
   - Add `cross_verb_rate` to the pooled row if useful for interpreting regressions.

2. Preserve backwards readability.
   - If the old merged-supergroup number is still useful, expose it under a clearly
     named key such as `takeput_supergroup_confusion_rate`.
   - Do not continue calling the merged-supergroup value `object_confusion_rate`.

3. Leave `har.compare` mostly unchanged.
   - Its `pooled` McNemar row measures exact-label accuracy on all Take/Put-down
     clips. That is a legitimate paired comparison.
   - If desired, add a second comparison for the corrected same-verb object-confusion
     event, but this is not required to fix the reporting bug.

4. Regenerate affected reports.
   - Re-run evaluation for Phase 0, Phase 1 controls, and Phase 3 runs, or add a
     small reporting script that recomputes the corrected metric from existing
     `val_preds.npz` files.
   - Re-run aggregation after the per-run reports contain the corrected fields.

## Validation checklist

Use existing predictions first so the model outputs remain unchanged.

Expected corrected same-verb object-confusion means from the completed Phase 3
artifacts:

| config | reported pooled confusion | corrected same-verb object confusion |
|---|---:|---:|
| official baseline | 0.140 | 0.090 |
| official DINOv2 fusion | 0.107 | 0.054 |
| xsubject baseline | 0.133 | 0.067 |
| xsubject DINOv2 fusion | 0.121 | 0.044 |

Acceptance criteria:

- Per-group `Take` and `Put down` values remain unchanged.
- Corrected pooled `object_confusion_rate` equals the weighted aggregate of the
  separate same-verb confusion counts.
- Cross-verb Take/Put-down errors are not counted as object confusion.
- Phase 3 writeup states the corrected result plainly:
  DINOv2 fusion improves xsubject accuracy from 76.6% to 83.3% and reduces true
  same-verb object confusion from about 6.7% to 4.4%.

## Reporting recommendation

Update the Phase 3 conclusion to separate three effects:

1. Overall recognition:
   DINOv2 fusion is the clear winner, especially on strict cross-subject
   evaluation.

2. Same-verb object identity:
   The corrected metric shows a real reduction in wrong-object errors.

3. Cross-verb Take/Put-down behavior:
   Track separately, because fusion can improve object identity while still
   shifting some errors into verb swaps.

This makes the result more honest and stronger: the RGB cue did not merely improve
top-line accuracy; it reduced the intended object-identity failure mode once the
metric is aligned with the documented definition.
