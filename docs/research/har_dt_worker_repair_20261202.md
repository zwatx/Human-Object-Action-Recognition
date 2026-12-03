# InHARD-DT worker and component-release follow-up

This experiment builds on the thresholded context model that lowered gap false positives to 17.88% and improved pooled foreground recognition. The follow-up requires higher Put down component true-positive count and F1, at least the context model's overall and foreground correct counts, four-target macro F1 and segment F1@50, and no higher gap FPR. Each replay worker must preserve the context model's gap error count and match or exceed the better foreground count of the repaired pose and thresholded context models. That sets D12's floor at 1,098 and D11's at 801. [Thresholded context result](har_dt_contextual_20261202.md)

## Diagnosis

D12's foreground count decreased from 1,098 to 1,075 when moving from repaired pose to thresholded context. Its largest losses were 93 correct Picking in front and 24 correct Put down screwdriver decisions. Picking in front accumulated 77 additional background classifications. Put down screwdriver was more often confused with Take screwdriver, with 137 such mistakes compared with 115. The context model recognized four of 79 Put down component decisions. Of D12's 59 instances, 51 were classified as background. D11 had 20 instances and zero correct calls. These findings come from the already-reviewed diagnostic workers. Candidate thresholds use D09/D10 alone.

## Interventions

The first intervention restores a confident older pose prediction when current motion corroborates it and checks release evidence from the separate out-of-fold context calibrator and the local wrist specialist. An ablation of the explicit elapsed-phase prior can support the older prediction. The calibrated context head itself still sees elapsed inputs. Prespecified banks were ranked on D09/D10 before their combined search. The winning choice cleared all 11 checkpoint checks, with 21 correct releases compared with 18 and three more correct foreground decisions for each checkpoint worker. An exact checkpoint repeat matched the selected settings. Its held replay restored six on D12, lost 12 on D11, added 136 false-positive frames and still recognized four releases. [Checkpoint selection](../../work/har-dt-worker-repair-20261202/selection.json) · [Held verification](../../work/har-dt-worker-repair-20261202/held_verification.json)

The second intervention adds two motion-only specialists trained on the eight gradient workers. Their three outputs address Put down screwdriver, Picking in front and Put down component, using pose, wrist, and aligned skeleton features with causal trailing differences and summaries. Weighted binary objectives emphasize plausible confusions. The relative clock, recording identity, and future samples are absent. The selected epoch-12 mixture restored one additional foreground decision per checkpoint worker and reached 20 correct releases. It passed the 11 checks, including canonical segment scoring, and saved its checkpoint decisions before the held lock. On held replay it lost seven foreground decisions on D12 and six on D11, added 60 gap false-positive frames, and recognized four releases. [Training registration](../../work/har-dt-worker-repair-20261202/motion/registration.json) · [Checkpoint proof](../../work/har-dt-worker-repair-20261202/motion/checkpoint_verification.json) · [Held verification](../../work/har-dt-worker-repair-20261202/motion/held_verification.json)

The third intervention uses sustained front-pick predictions, recent screwdriver pickups, and trailing evidence for a brief component release. All 39 checkpoint screwdriver-return intervals and 156 of 159 gradient intervals followed a screwdriver pickup. The median annotated release interval was about 0.81 seconds. These are properties of the published intervals used for scoring. Each decoder state starts over per recording. [Development chronology probe](../../work/har-dt-worker-repair-20261202/sequence_probe.py)

The sequence policy cleared all checkpoint safeguards, raising release true positives from 18 to 20 and adding six correct foreground decisions on D09 and one on D10. It improved D12 to 1,096 correct foreground, two shy of the original model. D11 retained 801 foreground matches and its gap count. The policy added 20 false-positive frames on D12 and recovered one additional release. The sequence rule preserved all four pooled recognition measures. [Checkpoint proof](../../work/har-dt-worker-repair-20261202/sequence/checkpoint_verification.json) · [Held result](../../work/har-dt-worker-repair-20261202/sequence/held_report.json)

A refinement seeking an explicit gap-error reduction for both checkpoint workers generated 48 candidates meeting the pre-segment requirements. All fell below the segmentation floor and were rejected before replay. A subsequent refinement limited suppression to weak class entries. It cleared all 11 checkpoints and removed 17 and 15 gap error frames on D09 and D10. The held variant reached 1,097 on D12 and retained five total release matches. It reduced D11 gap errors by 30 and increased D12 gap errors by 75. [Gap-reserve checkpoint results](../../work/har-dt-worker-repair-20261202/reserve/selection.json) · [Weak-entry checkpoint proof](../../work/har-dt-worker-repair-20261202/entry/checkpoint_verification.json) · [Held result](../../work/har-dt-worker-repair-20261202/entry/held_report.json)

## Paired results

| Held metric | Thresholded context | First correction | Motion experts | Sequence | Weak-entry refinement |
| --- | ---: | ---: | ---: | ---: | ---: |
| D12 correct foreground, floor 1,098 | 1,075 | 1,081 | 1,068 | 1,096 | 1,097 |
| D11 correct foreground, floor 801 | 801 | 789 | 795 | 801 | 802 |
| Correct updates / 9,583 | 6,511 | 6,496 | 6,494 | 6,531 | 6,534 |
| Pooled foreground correct / 4,045 | 1,876 | 1,870 | 1,863 | 1,897 | 1,899 |
| Put down component correct / 79 | 4 | 4 | 4 | 5 | 5 |
| Put down component F1 | 7.55% | 7.08% | 7.21% | 9.01% | 9.01% |
| False-positive gap frames / 83,315 | 14,893 | 15,029 | 14,953 | 14,913 | 14,938 |
| Label-gap FPR | 17.88% | 18.04% | 17.95% | 17.90% | 17.93% |
| Four-target macro F1 | 36.71% | 36.28% | 37.27% | 37.80% | 37.80% |
| Segment F1@50 | 27.56% | 27.40% | 26.75% | 27.83% | 27.74% |
| Safeguards met | — | 0 / 11 | 1 / 11 | 8 / 11 | 8 / 11 |

Each sequence variant added one correct release on D12. Release precision was 5/32 (15.63%) for both variants, compared with 4/27 (14.81%) for thresholded context. D11 still had no correct releases. Both sequence variants missed the pooled gap FPR, D12 gap FPR and D12 foreground checks. The thresholded context model remains the operating choice.

## Verification

Fresh inference reproduced all 9,583 decisions for every replay. The motion and sequence-derived candidates saved hash-bound decisions and recomputed all 11 checkpoint checks before held scoring. The sequence primitives passed 512 exact causal-prefix and recording-reset comparisons. The 41 focused causal tests passed. Review and checks reproduced the model and metric contracts without opening the protected physical final split. Both VR workers have been scored repeatedly, and the known D12 errors motivated this follow-up. These results describe the paired diagnostic. [Sequence verification](../../work/har-dt-worker-repair-20261202/sequence/held_verification.json) · [Weak-entry verification](../../work/har-dt-worker-repair-20261202/entry/held_verification.json)

```sh
p=work/har-dt-worker-repair-20261202
zsh "$p/run_local.sh" worker_repair.py verify
zsh "$p/run_local.sh" motion_policy.py verify
zsh "$p/run_local.sh" sequence_policy.py verify
zsh "$p/run_local.sh" entry_policy.py verify
zsh "$p/run_local.sh" audit_sequence.py
```
