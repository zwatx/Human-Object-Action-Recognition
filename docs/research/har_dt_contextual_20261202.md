# Causal context for InHARD-DT

This experiment targets two outcomes together. The candidate must reduce false positives on label gaps and improve Put down component true positives and F1. It must preserve overall and foreground correct counts, four-target macro F1, and segment F1@50 against the repaired DT pose-and-wrist readout. The previous follow-up improved each objective in separate variants, and none cleared all seven paired safeguards. [Previous follow-up](har_dt_precision_20261202.md)

## Development experiment

The checkpoint baseline classified 113 of 141 annotated Put down component decisions as background. Release intervals often occurred early in development captures, with their position varying across workers and recording sessions. This motivated a test of capture phase alongside motion, using only features available when the model emits its decision.

The new heads use aligned skeleton embeddings and body-relative pose and wrist features. Each head sees the present update and fixed trailing averages and differences. The second arm adds elapsed updates and accumulated and trailing motion statistics. Histories restart on capture boundaries. There are no inputs for worker identity, recording ordinal, total recording length, or future updates. Elapsed capture time assumes a known capture start. The clock arm changes six inputs jointly and does not isolate elapsed time from accumulated motion.

Four worker pairs were held out in turn within the eight gradient workers. Each matched arm trained four heads, with six workers contributing to the fit and normalization for each head. Snapshots were fixed at epochs 12, 24, and 36. Out-of-fold predictions show the new heads' independent behavior on gradient workers, while the two checkpoint workers selected the streaming blend. The phase prior estimates how class frequencies vary with elapsed capture position using only gradient labels. [Fit registration](../../work/har-dt-contextual-20261202/registration.json) · [Development scores](../../work/har-dt-contextual-20261202/development.json) · [Policy registration](../../work/har-dt-contextual-20261202/policy_registration.json)

## Checkpoint selection

The fixed search scored 40,500 combinations. Of the 3,906 combinations that met the first six requirements, the ranking sent its top 360 to segment verification. All 360 cleared the segment requirement. Ranking favored margins on the paired safeguards and foreground improvements across both checkpoint workers.

The selected model uses epoch 36 of the clock arm, averaged across all four fits. It gives context 40% weight for class identity and 25% for background probability. The recipe includes a background log offset of −0.25, a 0.70 weight on the gradient phase prior, and a 0.22 blend with the preceding contextual update. It required no direct boost for Put down component. Both workers improved in foreground correct count, by 61 on D09 and 127 on D10. [Checkpoint selection](../../work/har-dt-contextual-20261202/selection.json)

| Checkpoint metric | Repaired DT | Context blend |
| --- | ---: | ---: |
| False positives on label gaps | 17.72% | 14.50% |
| Correct updates / 13,543 | 8,925 | 9,411 |
| Foreground correct / 4,354 | 1,331 | 1,519 |
| Four-target macro F1 | 20.65% | 26.58% |
| Segment F1@50 | 16.18% | 19.55% |
| Put down component correct / 141 | 4 | 18 |
| Put down component F1 | 4.79% | 13.58% |

The checkpoint ablation held the blend weights fixed. Disabling the phase prior left a similar gap FPR (14.48%) but reduced correct foreground calls to 1,305 and correct releases to four. Disabling the one-update smoothing raised correct releases to 20, with segment F1@50 falling from 19.55% to 19.00%. The selected combination balances timing, recognition and segment accuracy at this operating point. It passed exact prefix interventions on all six checkpoint recordings. [Ablation and causal audit](../../work/har-dt-contextual-20261202/checkpoint_audit.json)

A prespecified fallback fitted logistic calibration on out-of-fold gradient predictions. It reached 25 correct releases and 19.46% release F1 on checkpoint, with a substantially smaller reduction in gap FPR (17.72% to 17.61%). It remained a development comparison while the primary replay ran. [Fallback fit](../../work/har-dt-contextual-20261202/calibration/fit.json) · [Fallback checkpoint selection](../../work/har-dt-contextual-20261202/calibration/selection.json)

## Locked held replays

The initial context recipe reproduced its checkpoint selection before replay. It cleared six of the seven held safeguards, with 171 more correct foreground decisions and four correct releases. False positives on label gaps rose from 20.31% to 20.45%. This outcome motivated a single monotone background correction. Increasing the background score leaves the winner among action classes unchanged. Any changed decision moves from an action to background.

Fourteen positive background offsets were registered before checking their checkpoint outcomes. The rank preferred the smallest offset that lowered gap FPR by at least two points on each checkpoint worker, retained half of the initial foreground gain, and passed the seven paired guards. None met that preference. The registered fallback chose a +0.15 log-odds correction, with an additional reduction of 1.64 points on D09 and 2.11 points on D10. Foreground correct was 1,435 vs 1,331 for the operating baseline, and 18 of 141 releases remained correct. The final background offset is −0.10 relative to the calibrated blend. No individual held errors or alternate held thresholds informed selection. [First held result](../../work/har-dt-contextual-20261202/held_report.json) · [Threshold registration and selection](../../work/har-dt-contextual-20261202/guarded/selection.json)

| Held metric | Repaired DT | Context blend | Context with threshold |
| --- | ---: | ---: | ---: |
| False positives on label gaps | 20.31% | 20.45% | **17.88%** |
| False-positive frames in 83,315 gap frames | 16,920 | 17,039 | **14,893** |
| Correct updates / 9,583 | 6,252 | 6,421 | **6,511** |
| Foreground correct / 4,045 | 1,763 | 1,934 | **1,876** |
| Four-target macro F1 | 33.78% | 36.45% | **36.71%** |
| Segment F1@50 | 25.12% | 27.60% | **27.56%** |
| Put down component correct / 79 | 1 | 4 | **4** |
| Put down component F1 | 2.47% | 6.56% | **7.55%** |
| Seven paired safeguards met | — | 6 | **7** |

The final rule changed 248 decisions from foreground to background relative to the unadjusted context blend. It reduced gap FPR on both workers (D11 19.32% to 15.23%, D12 21.24% to 20.35%). D11 gained 136 correct foreground decisions, and D12 lost 23. Correct releases increased on D12 (1 to 4); D11 still had zero correct releases. Release precision was 4/27 (14.81%), compared with the baseline's 1/2 (50.00%). The earlier selective rule recognized six releases, with higher overall gap FPR. Four-target macro F1 improved, with lower F1 for Put down screwdriver (41.50% to 37.77%) and Take screwdriver (56.63% to 56.17%). Target onsets confirmed within one second increased from 20.79% to 25.08%.

The seven checks are pooled across four recordings from two repeatedly scored VR workers. Unannotated frames are a background proxy. The threshold revision followed the first held replay's aggregate result, and the second replay is a paired diagnostic on the same workers. Generalization to new workers and unsynchronized capture starts remains unmeasured. The physical protected final set stayed sealed. [Locked thresholded replay](../../work/har-dt-contextual-20261202/guarded/held_registration.json) · [Final metrics](../../work/har-dt-contextual-20261202/guarded/held_report.json)

## Verification

Repeated checkpoint searches reproduced both choices. Independent inference changed batch sizes and matched all 9,583 class decisions for each held candidate. The underlying context blend passed same-length suffix interventions in all six checkpoint and four held captures. The threshold is a pointwise rescaling and changed class IDs to background only. The fast segment scorer matched the canonical metric on randomized and actual checkpoint perturbations. All 41 focused causal tests passed. [Context prefix audit](../../work/har-dt-contextual-20261202/held_audit.json) · [Final replay verification](../../work/har-dt-contextual-20261202/guarded/held_verification.json)

Run from the project root with the registered DT caches and local weights.

```sh
p=work/har-dt-contextual-20261202
zsh "$p/run_local.sh" context_policy.py search
zsh "$p/run_local.sh" context_policy.py verify
zsh "$p/run_local.sh" replay_audit.py held
zsh "$p/run_local.sh" guarded_context.py search
zsh "$p/run_local.sh" guarded_context.py verify
```
