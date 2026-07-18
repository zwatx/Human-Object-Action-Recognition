# Phase 26 — unified structured-state diagnostic baseline

Status: complete diagnostic baseline. This phase does not promote R7 because
the prerequisite Phase 25 three-seed gate ended with `stop_causal_progress`.
The seed-0 progress head is retained only to quantify the integration gap.
Selection subjects and protected-final subjects remain unopened.
Decision: `<!-- har-claim:start phase26-decision -->stop_r7_diagnostic_only<!-- har-claim:end phase26-decision -->`.

## Artifact

`outputs/phase26/structured_state_s0.npz` is one 2090-update, pickle-free NPZ
covering P13_R02, P14_R01, and P14_R02. It stores recording and timestamp,
fixed actor role, verb and object, progress mean and interval, remaining time,
phase, event, confidence, abstention reason, and the exact source class,
boundary, completion-event, and progress arrays. The persisted class
probabilities, boundary probabilities, and one-shot completion events are
byte-identical to the Phase 25 source.

One Phase 25 update had a monotonic progress mean 0.0072 above its calibrated
upper bound. The NPZ preserves that original seed-0 interval under the
`source_progress_*` fields and expands the readable structured interval at that
single update so `lower <= mean <= upper` remains true. The manifest records
`interval_order_repairs: 1` rather than silently changing the source evidence.

## Diagnostic metrics

| metric | value |
|---|---:|
| Verb macro-F1 | 0.589764 |
| Object accuracy given correct verb | 0.849057 |
| Decomposed tuple macro-F1 | 0.382631 |
| Progress MAE | 0.248582 |
| Remaining-time MAE | 1.513311 s |
| Phase macro-F1 | 0.466177 |
| 80% interval coverage / mean width | 0.751385 / 0.637774 |
| Completion-event F1 | <!-- har-claim:start phase26-completion-f1 -->0.729335<!-- har-claim:end phase26-completion-f1 --> |
| Non-background usable coverage | 0.775629 |

Usable coverage uses no unregistered confidence cutoff: a decoded
non-background update is usable when its structured mapping has no abstention
reason. Unsupported Picking objects therefore remain `unknown` and abstain,
while background remains `none` and is outside the denominator.

The unified output exposes the integration gap directly. Verb recognition is
materially stronger than phase and exact-tuple performance, and the high
object-given-correct-verb diagnostic remains a decomposition of the 13-class
meta-action output rather than independent object recognition.

## Latency and verification

The CPU structured readout, excluding source inference, had a measured median
latency of 23.165229 ms for all 2090 updates, or 11.083842 microseconds per
update, over ten repetitions. This is offline batch packaging evidence, not a
live per-update scheduler measurement.

```sh
PYTHONPATH=src:scripts .venv/bin/python \
  scripts/phase26_build_structured_state.py --latency-repetitions 10
PYTHONPATH=src:scripts .venv/bin/python \
  scripts/check_phase26_structured_state.py
PYTHONPATH=src:scripts .venv/bin/python -m unittest \
  tests.test_phase26_structured_state
```

The checker validates the strict tracked manifest without requiring ignored
outputs, refuses any promoted decision, and locally reconstructs every NPZ
field and metric when the Phase 25/26 artifacts are available.
