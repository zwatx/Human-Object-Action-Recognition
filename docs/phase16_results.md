# Phase 16 — causal temporal segmentation results

Status: complete positive result. The exact seed-2 endpoint continuation reached
epoch 59, all three temporal prediction artifacts passed provenance audits, and
the registered three-seed promotion gate passed every row. Phase 16's temporal
family is promoted; the preselected age-boundary refinement is retained as the
three-seed streaming skeleton reference.

The registered contract is in `docs/finish_line_experiment_ledger.md` under T2.
The published plan is
`.plans/2026-07-10_causal_temporal_segmentation.html`.

## Pre-training audit

`outputs/phase16/audit.json` validates the frozen tau-zero Phase 15 report
protocol and aggregates the existing T1 error decomposition across seeds 0–2.
Of 224,945 wrong frames, 34.0% are background false positives, 29.6% are
misses, 18.4% are boundary errors, and 17.1% are ungrouped interior errors.
Boundary localization is therefore important but is not the largest frozen
error category.

The exact 30 Hz BVH timelines contain 3,589 training and 1,214 validation
actions. The median durations are 1.9 s and 2.0 s respectively. At the frozen
15-frame update cadence, 71 training actions and 17 validation actions contain
no update timestamp. They remain a measured limitation; cadence was not
changed after the audit.

| split | <1 s | 1–2 s | 2–4 s | >=4 s | no stride-15 update |
|---|---:|---:|---:|---:|---:|
| train | 433 | 1,483 | 1,272 | 401 | 71 |
| validation | 175 | 421 | 435 | 183 | 17 |

## Prepared causal data

`data/processed_xsubject_phase16` contains 45-frame causal skeleton windows at
15-frame updates. Each target is the action/background state at the exact
update timestamp. The transition target is positive when the annotated state
changes since the previous update (frame 0 is the first interval origin).

| split | shape | background fraction | transition fraction |
|---|---:|---:|---:|
| train | `(23603, 3, 45, 21)` | 0.298 | 0.209 |
| validation | `(9202, 3, 45, 21)` | 0.341 | 0.188 |

## Seed 0 endpoint control

The existing ST-GCN trained for 60 epochs on endpoint labels. An initial
non-resumable process was quarantined after epoch 24. The registered restart
completed exactly, using atomic model/optimizer/scheduler/sampler/augmentation/
Torch/NumPy/MPS RNG state. Its best window-validation checkpoint was epoch 35
at 0.5724 accuracy.

Continuous-stream tau-zero results from
`outputs/phase16/endpoint_stream_s0/stream_report.json`:

| frame accuracy | macro-F1 | F1@50 | edit | bg FP | median onset latency |
|---:|---:|---:|---:|---:|---:|
| 0.5497 | 0.3507 | 0.3354 | 48.19 | 0.4232 | 0.90 s |

This control already shows that endpoint supervision removes substantial
mixed-window ambiguity. It is an ablation result, not the registered temporal
candidate used by the continuation gate.

## Seed 0 temporal candidate

The endpoint checkpoint was frozen and produced cached `(23603, 256)` training
and `(9202, 256)` validation embeddings, pinned by checkpoint SHA-256 in
`data/phase16_embeddings_s0/embedding_config.json`. The fixed three-layer
causal TCN then trained for 60 epochs; epoch 5 minimized the registered
validation class-plus-boundary loss.

Continuous-stream tau-zero results from
`outputs/phase16/temporal_stream_s0/stream_report.json`:

| frame accuracy | macro-F1 | F1@50 | edit | bg FP | median onset latency | boundary F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5397 | 0.3374 | 0.3439 | 54.44 | 0.3697 | 0.93 s | 0.6044 |

Sustain-confirmed recall by action duration is 0.051 for <1 s, 0.451 for
1–2 s, 0.662 for 2–4 s, and 0.820 for >=4 s. The short-action limitation is
visible rather than hidden by aggregate recall.

## Three-seed result and decision

Seed 2 resumed from the registered epoch-12 state without changing the model,
optimizer, scheduler, sampler, augmentation, or RNG contract. The checkpointed
one-epoch process chunks changed only process lifetime. Its endpoint schedule
finished at epoch 59 with best window-validation accuracy 0.5511, then the
frozen embedding, TCN, prediction-audit, and adaptive age-boundary path ran with
seed 2 throughout.

| Three-seed mean | F1@50 | Macro-F1 | Edit | Frame accuracy | BG FP | Median latency | <1 s recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 16 TCN | 0.3119 | 0.2949 | 51.56 | 0.5286 | 0.4091 | 0.944 s | 0.0324 |
| Age-boundary gated + TCN | **0.3601** | **0.3398** | **53.55** | **0.5452** | **0.4006** | **0.911 s** | **0.0419** |

Against the registered Phase 15 T1 baseline, the Phase 16 TCN gains 0.1760
F1@50, 4.81 edit points, 0.0683 macro-F1, and 0.0715 frame accuracy while
reducing median onset latency by 0.556 seconds. Those changes clear the frozen
requirements of +0.020 F1@50, +3 edit, +0.010 macro-F1, no frame-accuracy loss
greater than 0.005, and no latency regression.

The preselected soft age-boundary gate also improves the three-seed TCN mean by
0.0483 F1@50, 0.0449 macro-F1, 1.99 edit points, and 0.0166 frame accuracy. It
reduces background false positives by 0.0085 and latency by 0.033 seconds while
raising sub-one-second recall by 0.0095. This confirms the recipe selected before
seed 2; no additional gate or parameter sweep was introduced after seeing the
third seed.

The portable evidence record is `docs/phase16_results_manifest.json`. It binds
each endpoint state, temporal checkpoint, report, prediction artifact, audit,
adaptive checkpoint, and adaptive report to SHA-256. Seed 2 completed the frozen
historical xsubject contract; it did not authorize a new recipe or branch on the
later protected-final subject role.

## Expanded streaming diagnostics

The shared evaluator now saves pickle-free class/boundary prediction artifacts
and reports calibration, endpoint accuracy by window content, frame-level
background→action/action→background/action→action recovery, decoded event F1,
spurious flips, and per-recording count triples. The old seed-0 metrics reproduce
exactly after the refactor. Multiple-action windows are the weakest endpoint
subset, and action→action recovery remains the most relevant stale-history
failure mode.

## Frozen endpoint cadence oracle

The seed-0 endpoint checkpoint was evaluated without retraining at stride
15/10/5. Every run keeps the same trailing 45-frame representation and uses a
causal adjacent total-variation boundary proxy. Boundary error decomposition
keeps a fixed 15-frame tolerance; the decoder intentionally keeps two-update
persistence, so this is an operational cadence oracle rather than a
representation-only comparison.

| stride | updates | F1@50 | Macro-F1 | Edit | BG FP | Median latency | <1 s recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 9,202 | 0.3464 | 0.3338 | 50.74 | 0.4170 | 0.93 s | 0.051 |
| 10 | 13,805 | 0.3528 | 0.3430 | 49.88 | 0.4151 | 0.70 s | 0.091 |
| 5 | 27,614 | **0.3537** | **0.3656** | 48.46 | 0.4170 | **0.47 s** | **0.171** |

Stride 5 more than triples sub-one-second recall and materially improves
latency, but its +0.0073 F1@50 gain misses the registered +0.01 gate and edit
drops 2.28 points. A uniformly dense branch is therefore not authorized; the
result supports investigating a cheaper transition-triggered two-rate scheduler.

## Typed transitions, duration weighting, and segment CDF

All candidate TCNs use the same seed-0 frozen embeddings, P01/P03/P04/P08–P12
fit subjects, P15/P16 checkpoint selection, batch size, sampler, optimizer, and
60-epoch budget. The historical xsubject-selected TCN is not used as the causal
control. Checkpoints before the CDF warm-up are ineligible, and final xsubject
data is never used to select an ablation.

| P15/P16 variant | F1@50 | Macro-F1 | Edit | BG FP | <1 s recall |
|---|---:|---:|---:|---:|---:|
| Matched control | 0.6847 | 0.6555 | **82.26** | 0.2195 | 0.149 |
| Duration/transition weights only | 0.6681 | **0.6748** | 82.02 | **0.2163** | 0.128 |
| Segment CDF only | 0.6768 | 0.6505 | 81.53 | 0.2161 | 0.149 |
| Typed transitions only | **0.7041** | 0.6629 | 82.15 | 0.2311 | 0.149 |
| Full bundle | 0.6981 | 0.6678 | 81.81 | 0.2275 | **0.170** |

Typed-only was frozen from selection. On final xsubject validation it improves
the matched control from 0.3449 to 0.3596 F1@50 and 0.3564 to 0.3633 macro-F1,
but edit falls from 54.29 to 53.53 and background FP rises from 0.4328 to
0.4636. It is a useful regularizer and improves short recall from 0.046 to
0.063, but it remains below the seed-0 age-boundary reference (0.3763 F1@50)
and is not promoted standalone. CDF and position weighting are rejected in
their current forms. The protocol-checked seed-0 scoreboard is saved at
`outputs/comparisons/phase16_accuracy_candidates_s0.md`; the existing
age-boundary + TCN system remains best at 0.3763 F1@50.

## Reliability-gated RGB/skeleton fusion

The contract-v3 RGB stream is exactly aligned to all 23,603 training and 9,202
validation updates. The RGB adapter fits eight subjects, scalar temperatures
use P13/P14, and the two-family gate checkpoints only on P15/P16. Fusion
preserves raw skeleton family mass; unavailable RGB returns the skeleton tensor
exactly.

| P15/P16 control | F1@50 | Macro-F1 | Edit | Mean RGB weight |
|---|---:|---:|---:|---:|
| Skeleton | 0.6580 | **0.6323** | 83.03 | 0.000 |
| Full fixed 50/50 | 0.6354 | 0.6156 | 81.83 | 0.500 |
| Factorized fixed 50/50 | **0.6608** | 0.6268 | **83.06** | 0.500 |
| Reliability gated | 0.6587 | 0.6322 | 83.03 | 0.106 |
| Gated, RGB delayed 8 updates | 0.6550 | 0.6268 | 83.04 | 0.103 |

The learned gate gains only 0.0007 F1@50 and mostly ignores RGB. Factorized
fixed gains 0.0029 but loses 0.0055 macro-F1. Both miss the registered fusion
gate, so protected final xsubject fusion was not opened. The implementation and
negative controls remain available for a future RGB expert with stronger
causal object evidence.

## Reproduction

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_audit.py
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_prepare.py
PYTHONPATH=src .venv/bin/python -m har.train \
  --data data/processed_xsubject_phase16 \
  --out outputs/phase16/endpoint_s0 --epochs 60 --seed 0 --save-state
PYTHONPATH=src .venv/bin/python -m har.stream_eval \
  --data data/processed_xsubject_phase16 \
  --run outputs/phase16/endpoint_s0 --window 45 --stride 15 \
  --thresholds 0.0 --out outputs/phase16/endpoint_stream_s0
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_embed_updates.py \
  --data data/processed_xsubject_phase16 \
  --run outputs/phase16/endpoint_s0 --out data/phase16_embeddings_s0
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_train_tcn.py \
  --data data/phase16_embeddings_s0 \
  --out outputs/phase16/temporal_s0 --seed 0
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_eval_tcn.py \
  --data data/phase16_embeddings_s0 \
  --run outputs/phase16/temporal_s0 \
  --out outputs/phase16/temporal_stream_s0
```

The registered Phase 16 path is closed. The temporal family passed promotion,
and the age-boundary refinement remains the streaming skeleton reference for
the next cadence experiment.
