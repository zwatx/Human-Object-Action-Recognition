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

