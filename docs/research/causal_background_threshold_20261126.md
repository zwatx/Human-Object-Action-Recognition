# Background thresholds for the causal skeleton TCN

The highest mean update accuracy was **69.16%** with the existing full class prior, compared with **69.08%** for raw argmax. All three nonzero thresholds that maximized fit accuracy reduced calibration accuracy against their own baselines. Keep raw argmax and cached inference as the project reference. The action-only prior is a candidate for improving recognition of the four target actions at the same background false-positive rate.

## Calibration replay

All rows use the same three recordings from P13 and P14, 2,090 causal updates, and nine matched long TCN fits. The nine fits share the same participants. Background false positives are measured on the frame timeline after deploying each update forward.

| Policy | Update accuracy | Four-target macro-F1 | Segment F1@50 | Frame background FPR | Target onset by 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw argmax | 69.08% | 58.92% | 47.31% | 44.02% | 40.90% |
| Full prior, strength 0.15 | 69.16% | 61.20% | 47.18% | 46.37% | 42.48% |
| Action-only prior, strength 0.15 | 69.06% | 59.93% | 47.43% | 44.02% | 41.55% |
| Raw + entry margin 0.10 | 68.99% | 58.74% | 47.29% | 43.40% | 40.71% |
| Full prior + global margin 0.20 | 68.83% | 60.53% | 47.03% | 43.54% | 41.83% |
| Full prior + entry margin 0.10 | 69.11% | 61.13% | 47.17% | 45.68% | 42.39% |

The last three rows are diagnostic policies chosen to maximize fit accuracy without the guardrails. Compared with its own base, the global margin on the full prior lowered frame background FPR by 2.83 percentage points and accuracy by 0.33 points. Per 2,090 updates it recovered 14.1 correct background calls and lost 21.1 correct action calls on average. The raw and full-prior entry margins lost 0.09 and 0.05 points of accuracy against their own bases. See the [verified paired results](../../outputs/causal_background_threshold_20261126/verified_summary.json).

The action-only prior kept every background decision identical, changed about 13 action labels per fit and gained 1.01 points in target macro-F1. Target F1 improved for both calibration participants (+3.03 and +0.71 points). Put down component F1 rose from 47.18% to 51.35% across only 18 labeled updates. The full prior’s +0.08-point accuracy gain averaged 1.7 more correct updates per fit. Accuracy fell 0.18 points on P13 and rose 0.28 on P14. Omitting one of the P14 recordings turned the pooled accuracy difference slightly negative. See the [verified paired results](../../outputs/causal_background_threshold_20261126/verified_summary.json).

## Fitting and verification

The experiment trained 12 long heads, covering three frozen backbones and four disjoint pairs of held-out fit participants. Head normalization, gradients, class priors and checkpoint selection used the other six fit participants in each fold. The heads scored 18,156 updates across 22 fit recordings. The backbone representations had already trained on fit subjects and used the calibration subjects for historical checkpoint selection. That limits what this screen says about transfer to a new worker. The median raw action-minus-background logit gap on true background updates shifted from −1.78 across the fit cross-fits to −0.74 on calibration. These sets also differ in head training size and seed coverage. The replay used no selection or protected-final data.

The three families gated all actions, the most frequent false-positive class, or only entries from background. Margins were applied to raw and full-prior scores separately. Selection required at least 0.10 percentage points of mean fit accuracy gain, constrained losses in target and overall macro-F1, segment F1@50 and one-second onset, no increase in frame background FPR, and target F1 at least as high as raw argmax. The greatest unconstrained fit accuracy gain across the grid was 0.064 percentage points, so all six guarded policies selected zero. The [locked settings and candidate grid](../../outputs/causal_background_threshold_20261126/lock.json) give the full trade-offs.

Fit cross-fits chose Assemble system (class 10), which accounted for 2,154 of 3,950 fit background updates called as actions across three backbones. In the calibration replay it accounted for 1,130 of 1,677 such calls across nine raw-head predictions. Review how those errors cluster around assembly starts, ends and sustained background before selecting training examples. A focused classifier trained on hard fit negatives can then be compared with the best static class margin using unchanged fit folds.

The [registered plan](../../configs/causal_background_threshold_20261126.json) specifies the grid, metrics and guardrails. The [runner](../../scripts/run_causal_background_threshold.py) saved fit-only scores, a threshold lock and replay predictions. Verification recomputed 108 conditions and their 324 recording scores from the saved labels and independently checked policy labels against the original logits. The totals include zero-margin policies that reproduce their baselines. Local inputs are required to rerun the study. See the [experiment index](../experiment_index.json), [replay receipt](../../outputs/causal_background_threshold_20261126/report.json) and [independent checker](../../scripts/check_causal_background_threshold.py).

## Ensemble follow-up

The review surfaced a preliminary voting gain on these same calibration recordings. The follow-up replay compared equal-weight mean probabilities and majority voting at each causal update. It used saved scores, without fitting any weights or choosing a cutoff.

| Policy | Update accuracy | Four-target macro-F1 | Segment F1@50 | Frame background FPR |
| --- | ---: | ---: | ---: | ---: |
| Mean of nine single heads | 69.08% | 58.92% | 47.31% | 44.02% |
| Three heads on one backbone, voting, mean across backbones | 69.68% | 59.93% | 47.74% | 43.77% |
| One head per backbone, probability average, mean across head seeds | 72.11% | 61.15% | 51.26% | 43.20% |
| Three backbones and nine heads, probability average | 72.44% | 62.25% | 51.54% | 43.71% |
| Three backbones and nine heads, voting | 72.49% | 64.52% | 49.28% | 43.36% |

With one head per backbone, probability averaging gained 2.44 to 3.44 accuracy points across the three matched head seeds. The gain persisted for both participants and after dropping any one recording. The matched fit-only comparison for seed 177 improved from 78.72% to 81.78%, with positive accuracy differences for all eight fit participants. The ensemble still inherits the backbone and calibration reuse limitations above. The best saved single head reached 70.91% on calibration.

Probability averaging with one head on each of three backbones is the next accuracy candidate to benchmark. It improved segment F1@50 by 3.95 points and reduced frame background false positives by 0.82 points versus the mean single head. Its three backbone passes add compute. The shared-backbone vote only adds two temporal heads, which makes it a smaller change for a live pipeline. End-to-end latency for either ensemble remains unmeasured. See the [ensemble receipt](../../outputs/causal_background_threshold_20261126/ensemble/ensemble_replay.json) and [runner](../../scripts/replay_causal_head_ensembles.py).
