# SSNet-inspired adaptive context experiment

This experiment keeps the Phase16 InHARD split, 15-frame update stride,
skeleton-only endpoint encoder, and continuous-stream metrics fixed. It caches
shared ST-GCN features for trailing 15-, 30-, and 45-frame contexts, then trains
a small head to predict the current state's age and select the shortest context
that should contain it.

The original SSNet selection rule uses the previous predicted action age. This
implementation adds the already-supervised Phase16 boundary probability as a
current-update reset: when a transition is detected, classification uses the
15-frame context immediately instead of carrying a confident long context into
the new action. The encoder is frozen for the first experiment, which isolates
the context policy and keeps the run inexpensive; shared activation caching is
an optimization to consider only if the policy wins.

Run seed 0:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/ssnet_embed_scales.py \
  --data data/processed_xsubject_phase16 \
  --run outputs/phase16/endpoint_s0 \
  --out data/ssnet_embeddings_s0
PYTHONPATH=src:scripts .venv/bin/python scripts/ssnet_train.py \
  --data data/ssnet_embeddings_s0 --out outputs/ssnet/head_s0 --seed 0
PYTHONPATH=src:scripts .venv/bin/python scripts/ssnet_eval.py \
  --data data/ssnet_embeddings_s0 --run outputs/ssnet/head_s0 \
  --out outputs/ssnet/stream_s0_gated_fusion \
  --boundary-data data/phase16_embeddings_s0 \
  --boundary-run outputs/phase16/temporal_s0 \
  --fusion-mode age-boundary
PYTHONPATH=src:scripts .venv/bin/python scripts/compare_stream_reports.py
```

The comparison ranks F1@50 because it measures action-segment overlap rather
than framewise correctness alone. Macro-F1, edit score, frame accuracy,
background false-positive rate, median onset latency, and sub-one-second recall
remain in the same table as guardrails.

## Seed-0 result

| Method | F1@50 | Macro-F1 | Edit | Frame accuracy | BG FP | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase16 endpoint | 0.3354 | 0.3507 | 48.19 | 0.5497 | 0.4232 | 0.90 s |
| Phase16 TCN | 0.3439 | 0.3374 | 54.44 | 0.5397 | 0.3697 | 0.93 s |
| Adaptive context | 0.3400 | 0.3490 | 48.37 | 0.5234 | 0.4128 | 0.90 s |
| Fixed 50/50 adaptive + TCN | 0.3679 | **0.3760** | 53.07 | 0.5502 | 0.3708 | **0.90 s** |
| Age-boundary gated + TCN | **0.3763** | 0.3602 | **54.25** | **0.5501** | **0.3575** | **0.90 s** |

The standalone adaptive head is only a small improvement over the fixed
endpoint model because its boundary F1 is 0.5036. Reusing the stronger TCN
boundary signal helps, but a fixed 50/50 class average perturbs stable action
interiors and lowers edit. The selected gate gives the adaptive class stream
weight only when its predicted action age is young and the TCN boundary
probability is high; otherwise the stable TCN class stream dominates. This
raises F1@50 while recovering edit and reducing background false positives.

Diagnostic ablations support the mechanism: fixed 15/30/45-frame contexts
reach 0.3251/0.3381/0.3109 F1@50, while ground-truth causal scale choices reach
0.3614. The scale selector therefore has useful headroom; a single fixed window
does not explain the hybrid improvement.

## Two-seed replication

Seed 1 resumed exactly from its registered epoch-49 endpoint checkpoint and
completed epochs 50–59 before any embeddings were generated. The downstream
TCN and adaptive head then used seed 1 throughout; encoder hashes and recording
grids are checked before fusion.

| Method | Seeds | F1@50 | Macro-F1 | Edit | Frame accuracy | BG FP | Median latency | <1s recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase16 TCN | 2 | 0.3490 | 0.3289 | **53.03** | 0.5449 | 0.4034 | 0.933 s | 0.0371 |
| Fixed 50/50 adaptive + TCN | 2 | 0.3696 | **0.3592** | 52.25 | 0.5480 | 0.4024 | **0.900 s** | **0.0429** |
| Age-boundary gated + TCN | 2 | **0.3751** | 0.3518 | **53.25** | **0.5524** | **0.3914** | **0.900 s** | 0.0371 |

The selected gate improves F1@50 on both seeds. Against the TCN two-seed mean,
its gains are +0.0261 F1@50, +0.0229 macro-F1, +0.218 edit, and +0.0075 frame
accuracy, with 0.0120 fewer background false positives and 0.033-second lower
median latency. Under-one-second recall is unchanged. The adaptive class weight
averages only 20.6%, concentrated at young, boundary-likely updates. This
replication is strong enough to continue to seed 2 under the registered
continuation rule, but three seeds are still required before promotion.

## Rejected follow-ups

Two parameter-free or single-setting follow-ups were tested on both completed
seeds and rejected against the same F1@50-first protocol:

| Candidate | F1@50 | Macro-F1 | Edit | Frame accuracy | BG FP | <1s recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected soft age-boundary gate | **0.3751** | 0.3518 | **53.25** | **0.5524** | 0.3914 | 0.0371 |
| Hard boundary-event gate | 0.3725 | **0.3610** | 51.98 | 0.5498 | **0.3910** | **0.0429** |
| Age-loss weight 10.0 | 0.3676 | 0.3487 | 52.99 | 0.5516 | 0.3934 | 0.0400 |

The hard event gate switches too freely on false boundary events: it improves
macro-F1 and short-action recall but loses F1@50 on both seeds and reduces edit
by 1.27 points. Increasing the normalized age-loss weight from 0.1 to 10.0
reduces streaming age MAE from roughly 13.5 to 11.1 frames, but it selects the
45-frame context much more often and loses 0.0074 mean F1@50. Better age
regression is therefore not a useful proxy for better causal segmentation in
this formulation. Both diagnostic comparisons remain under
`outputs/comparisons/`; neither candidate replaces the selected soft gate.

## Three-seed confirmation

Seed 2 completed the exact endpoint schedule through epoch 59, then ran the
frozen embedding, temporal, and soft age-boundary path. The selected gate
improved seed 2 from 0.2376 to 0.3303 F1@50 and from 48.62 to 54.16 edit. Across
all three seeds it improves the TCN mean from 0.3119 to 0.3601 F1@50, 0.2949 to
0.3398 macro-F1, and 51.56 to 53.55 edit. Frame accuracy rises from 0.5286 to
0.5452, background false positives fall from 0.4091 to 0.4006, median latency
falls from 0.944 to 0.911 seconds, and sub-one-second recall rises from 0.0324
to 0.0419.

This is a confirmation of the recipe selected before seed 2, not a third-seed
retune. The exact endpoint resume used atomically checkpointed one-epoch process
chunks through `--epochs-this-invocation`; that changed process lifetime without
changing the registered 60-epoch schedule or resume contract. The hashes and
per-seed metrics are retained in `docs/phase16_results_manifest.json`.

## Discrete cumulative-scale SSNet-v2 checkpoint

The v2 head directly predicts a useful 15/30/45-frame scale, adds an auxiliary
previous-action target for mixed windows, and can use the causal TCN boundary as
a short-scale prior. Training fits the head without final xsubject validation;
P15/P16 select the checkpoint and inference recipe. This is conditional
temporal-head selection because the frozen endpoint encoder and historical TCN
were trained on P15/P16, not a fully unseen end-to-end development split.

The initial seed-0 xsubject sweep was accidentally inspected before this
selection evaluator existed. Those reports are quarantined as exploratory.
After the protocol fix, every recipe choice used only P15/P16 and final
evaluation required explicit `--split final`.

| P15/P16 recipe | F1@50 | Macro-F1 | Edit | BG FP |
| --- | ---: | ---: | ---: | ---: |
| Fixed 45 | 0.6778 | 0.6804 | 80.50 | — |
| Soft learned scale | 0.6694 | 0.6669 | 78.62 | 0.2433 |
| Soft + TCN boundary only | 0.6891 | 0.6713 | 80.38 | 0.2435 |
| Soft + TCN class 0.5 | **0.6916** | 0.6664 | 83.30 | 0.2171 |
| Fixed 45 + TCN class 0.5 | 0.6889 | **0.6842** | **83.83** | 0.2173 |
| Soft + TCN class 0.5 + boundary prior 1 | 0.6924 | 0.6565 | 82.67 | 0.2193 |

The learned gate selected 45 frames for 90.9% of P15/P16 updates, so M2's
anti-collapse criterion failed. Its sub-0.01 F1 advantage over matched fixed45
also lost macro-F1 and edit, while the boundary prior's 0.0007 F1 gain caused
the same guardrail reversal. The frozen diagnostic recipe is therefore fixed45
plus 50/50 TCN class fusion with no boundary prior. A post-selection diagnostic
on the already-inspected xsubject split reaches 0.3653 F1@50, 0.3617 macro-F1,
and 54.17 edit; it is not a protected final result. It remains below the
existing seed-0 age-boundary system's 0.3763 F1@50, so SSNet-v2 is retained for
ablation but rejected as a replacement.
