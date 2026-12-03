# Hard negatives and ensemble inference cost

Use the **nine-head probability average** for the next accuracy-focused development runs on this Mac. It was one correct update behind the nine-head vote and had a 2.27-point advantage in segment F1@50. Use the **three-head vote on a single backbone** when inference cost needs to stay near the single model. The hard-negative recipe did not transfer, so the registered raw model is the single-head reference.

## Matched accuracy and latency

Accuracy and segmentation use the exact configurations timed. The single model and classifier use backbone 0 with head seed 177. The shared vote uses backbone 0 with three head seeds. The three-head probability average uses seed 177 on each backbone. Accuracy is measured on 2,090 updates from three reused calibration recordings with participants P13 and P14. Latency is per update on an Apple M3 Max CPU, running one prepared window at a time.

| Configuration | Update accuracy | Four-target macro-F1 | Segment F1@50 | Frame background FPR | p95, 1 thread | p95, 4 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single long TCN | 70.05% | 60.00% | 48.35% | 49.54% | 8.10 ms | 8.31 ms |
| Single + hard-negative classifier | 69.90% | 60.00% | 48.04% | 48.19% | 8.17 ms | 8.39 ms |
| One backbone, three-head vote | 71.44% | 60.71% | 50.71% | 45.31% | 8.33 ms | 8.36 ms |
| Three backbones, three-head average | 72.20% | 59.15% | 49.87% | 44.06% | 23.89 ms | 24.47 ms |
| Three backbones, nine-head average | 72.44% | 62.25% | 51.54% | 43.71% | 24.61 ms | 25.42 ms |
| Three backbones, nine-head vote | 72.49% | 64.52% | 49.28% | 43.36% | 24.65 ms | 25.29 ms |

The nine-head average was 72.44% accurate versus 72.49% for votes. Voting increased target macro-F1 from 62.25% to 64.52% and reduced segment F1@50 from 51.54% to 49.28%. The lower-cost three-head probability average across three backbones reached 72.11% when averaged over three matched head seeds. The shared-backbone vote averaged 69.68% across the three backbones against a 69.08% mean single-head baseline. See the [ensemble replay](../../outputs/causal_background_threshold_20261126/ensemble/ensemble_replay.json).

Inference includes the ST-GCN, per-head normalization, cached TCN updates and final decision with models resident in memory. The five model variants and the classifier diagnostic saw the same first 96 consecutive updates of each recording, with separate causal state and rotated execution order. There were 864 timed updates per path and thread setting across three repeats. Every timed label matched saved predictions. The model receives a prepared skeleton window, so the measurement excludes camera capture, pose extraction, building the input window, and any application I/O. Recorded updates were about 504 ms apart. See the [one-thread receipt](../../outputs/causal_hard_negative_20261126/latency/cpu_1.json) and [four-thread receipt](../../outputs/causal_hard_negative_20261126/latency/cpu_4.json).

## Hard-negative result

The classifier can revise decisions only between Assemble system and background, when Assemble system has the largest non-background score. It sees the current embedding and the mean of the last four updates, reset by recording. Both variants used logistic regression on true fit-set assembly and background rows. For each fold, the uniform classifier was fit on gradient recordings from the other six fit participants. The hard-negative variant tripled the weight of the quarter of background examples that the fold-local uniform classifier scored most like assembly. No held subject contributed to that fold's training, normalization or mining. The backbone embeddings retain their previous training and calibration-checkpoint exposure.

The fixed grid's best fit-only gain was 0.22 accuracy points for uniform training and 0.16 for hard-negative training. Neither cleared the predeclared 0.25-point minimum. In the replay, the fit-accuracy-only hard-negative rule took mean accuracy across nine single heads from 69.08% to 68.79% and frame background FPR from 44.02% to 43.84%. Per 2,090 updates, it made a net gain of 1.1 correct background calls and a net loss of 7.1 correct assembly calls on average. Uniform training reached 68.44% accuracy. These are diagnostic comparisons. Every guarded classifier fell back to raw argmax. See the [fit lock](../../outputs/causal_hard_negative_20261126/lock.json), [replay](../../outputs/causal_hard_negative_20261126/report.json) and [independent verification](../../outputs/causal_hard_negative_20261126/verification.json).

The [registered plan](../../configs/causal_hard_negative_20261126.json), [classifier runner](../../scripts/run_causal_hard_negative.py) and [latency runner](../../scripts/profile_causal_ensemble.py) specify inputs and settings. Both experiments remain development-only. Selection and protected-final were closed. Later promotion requires the registered evaluation gate.
