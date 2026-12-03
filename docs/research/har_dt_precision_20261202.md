# Reducing false positives and improving component release on InHARD-DT

The prior DT pose-and-wrist model recovered foreground recognition but called an action on 20.31% of unannotated frames. It correctly recognized one of 79 held **Put down component** decisions. This follow-up compared each candidate with that repaired model at the same decision times and using the same 14 labels. [DT repair and baseline](har_dt_repair_20261202.md)

## Development evidence

The gradient split contained 359 component-release decisions and the checkpoint split contained 141. The median annotated interval was about 0.81 seconds in both splits. The decision clock fell inside 224 of 232 gradient intervals and 90 of 91 checkpoint intervals. This establishes that interval coverage alone cannot account for the low recall. On the checkpoint split, raising background log-odds by 0.15 reduced false positives at decision endpoints from 17.36% to 15.32%, with foreground accuracy falling from 30.57% to 29.10% and correct component-release decisions falling from four to three. Picking left and Take measuring rod accounted for the most checkpoint gap calls. [Development probe](../../work/har-dt-precision-20261202/probe.py)

Four fine-tunes used either a hard-negative weighted action classifier or a separate actionness and foreground classifier. The 3,185-setting sweep found one policy that met the six initial checks. It lost segment F1@50 and was rejected. A two-seed specialist on current and lagged wrist, hand and arm features also failed to find a joint pass across 1,296 policy settings. These experiments fit exclusively on the eight DT gradient workers and used only the two checkpoint workers for their policy decisions. [Fine-tuning selection](../../work/har-dt-precision-20261202/checkpoint_selection.json) · [Specialist selection](../../work/har-dt-precision-20261202/specialist/selection.json)

## Fusion selection

The fusion head joins 256 aligned skeleton embeddings and 153 pose-and-wrist features. A causal temporal model with two matched seeds learns from the eight gradient workers. It uses extra class weight for component release and a modest action-versus-background objective. The fixed checkpoint search combines fusion and existing posteriors separately for actionness and foreground class identity. It can suppress a weak action entry based on the previous provisional decision within the same recording.

The sweep evaluated 8,064 fixed settings. It selected the two epoch-24 heads with 50% fusion weight for actionness and 25% for class identity, a −0.15 background log-odds adjustment, no rare-class odds boost, and a 0.15 weak-entry margin. The selected candidate uses the component-release evidence learned by the fusion heads.

| Checkpoint metric | Repaired baseline | Selected fusion |
| --- | ---: | ---: |
| Label-gap frame FPR | 17.72% | 15.09% |
| Correct updates / 13,543 | 8,925 | 9,174 |
| Foreground correct / 4,354 | 1,331 | 1,336 |
| Four-target macro F1 | 20.65% | 21.10% |
| Segment F1@50 | 16.18% | 17.56% |
| Put down component correct / 141 | 4 | 8 |
| Put down component F1 | 4.79% | 8.94% |

The held rule requires lower label-gap frame FPR, higher release true-positive count and F1, and at least the existing total correct count, foreground correct count, four-target macro F1, and segment F1@50. The full checkpoint decision was reproduced and the chosen setting was fixed before held scoring. [Training registration](../../work/har-dt-precision-20261202/fusion/registration.json) · [Policy registration](../../work/har-dt-precision-20261202/fusion/policy_registration.json) · [Checkpoint selection](../../work/har-dt-precision-20261202/fusion/selection.json)

## First held replay

The broad fusion produced eight Put down component calls instead of two. Precision fell from 50% to 25%, while recall increased from 1.27% to 2.53%. Put down screwdriver had 18 fewer correct decisions. [Held report](../../work/har-dt-precision-20261202/fusion/held_report.json)

Fresh batch inference reproduced all 9,583 decisions from streaming inference with a maximum posterior difference of 4.77 × 10⁻⁷. Both heads and the combined rule preserved the first 16 outputs under a future-feature intervention in every recording. [Pre-score lock](../../work/har-dt-precision-20261202/fusion/held_registration.json) · [Verification](../../work/har-dt-precision-20261202/fusion/held_verification.json) · [Future-feature intervention](../../work/har-dt-precision-20261202/fusion/causal_prefix.json)

## Selective correction

The second policy preserves the existing decision by default. It verifies a weak foreground entry against both fusion and hard-negative model evidence, together with a small local-motion specialist. A separate component-release override requires agreement between the dedicated release expert and the component-release scores of trained multiclass heads. The policy also allowed a high-confidence foreground recovery rule. Checkpoint selection left that rule disabled.

Selection used the same checkpoint workers and seven checks, with preference for foreground gains shared across the two checkpoint workers and few changed decisions. Of 17,765 evaluated combinations, the selected policy changed 51 of 13,543 checkpoint predictions. It decreased gap false-positive frames from 24,426 to 24,409, improved correct component releases from four to eight, and passed all seven checks. The second policy was developed after the broad fusion failed held preservation. Its settings came from checkpoint data. Its held replay is a further diagnostic on the same two previously scored workers. [Selection](../../work/har-dt-precision-20261202/selective/selection.json)

On the held recordings, the selective rule correctly recognized six of 79 component releases, compared with one for the baseline. Release F1 rose from 2.47% to 11.32% and precision went from 50.00% (1/2) to 22.22% (6/27). It preserved the foreground count at 1,763 and improved four-target macro F1 from 33.78% to 35.78%. It missed three of the seven safeguards. It made one fewer overall correct decision, dropped segment F1@50 from 25.12% to 24.69%, and added 19 false-positive frames in label gaps (20.31% to 20.33%). A fresh batch replay matched every class decision. [Held report](../../work/har-dt-precision-20261202/selective/held_report.json) · [Verification](../../work/har-dt-precision-20261202/selective/held_verification.json)

## Relabeling existing action calls

The final rule gives the component-release specialist authority over the identity of existing action calls. The background veto may remove weak action calls but no rule can create a foreground decision where the baseline predicted background. As a result, this rule's label-gap frame FPR cannot increase for any recording on the same clock. Class accuracy and temporal segmentation still need empirical checks.

Checkpoint selection evaluated 7,680 threshold combinations after removing options that could not reduce gap errors or could not add a correct release. The chosen thresholds changed 15 of 13,543 decisions. They reduced gap false-positive frames by 105 (17.72% to 17.64%), preserved all 1,331 foreground matches, increased correct releases from four to six, and cleared all seven checks. [Checkpoint selection](../../work/har-dt-precision-20261202/foreground_only/selection.json)

On held replay, the foreground-only rule removed 45 gap false-positive frames out of 83,315 gap frames. It lost nine foreground matches, made six fewer overall correct decisions and still recognized one of 79 component releases. It passed only the gap FPR check. Batch inference reproduced every saved class ID. The rule also preserved exact prefixes and the no-new-foreground property on 960 randomized synthetic trials. [Held report](../../work/har-dt-precision-20261202/foreground_only/held_report.json) · [Verification](../../work/har-dt-precision-20261202/foreground_only/held_verification.json)

## Paired result

| Held metric | Repaired baseline | Broad fusion | Selective | Foreground-only |
| --- | ---: | ---: | ---: | ---: |
| Label-gap frame FPR | 20.31% | 18.30% | 20.33% | 20.25% |
| Overall correct | 6,252 | 6,279 | 6,251 | 6,246 |
| Foreground correct | 1,763 | 1,662 | 1,763 | 1,754 |
| Four-target macro F1 | 33.78% | 32.47% | 35.78% | 33.06% |
| Segment F1@50 | 25.12% | 22.82% | 24.69% | 24.65% |
| Put down component correct / 79 | 1 | 2 | 6 | 1 |
| Put down component F1 | 2.47% | 4.60% | 11.32% | 2.15% |
| Preservation and improvement checks met | — | 4 / 7 | 4 / 7 | 1 / 7 |

The broad fusion produced the largest gap-FPR reduction. The selective rule recovered five component-release decisions, all on D12, with one fewer overall correct decision. None jointly met the seven held requirements. The repaired DT readout remains the operating choice.

Four recordings from two repeatedly scored VR workers provide paired diagnostic evidence. The labels treat unannotated time as a background proxy. Generalization to new workers remains unmeasured. The protected physical final split stayed sealed.

## Reproduction

Run from the project root with the registered weights and local DT features already available. Each verify command independently replays head inference and metric aggregation against the streaming report. The broad fusion command also has a separate actual-input prefix audit. The 41 tests across the causal segmentation, causal benchmark, DT causality and causal step modules passed.

```sh
cd work/har-safeguarded-accuracy-20261128-worker
export PYTHONPATH=src:scripts:../../src:../../scripts:../har-unseen-20261201:../har-dt-transfer-20261201:../har-dt-repair-20261202
export PYTORCH_ENABLE_MPS_FALLBACK=0
py=../../.venv/bin/python
p=../har-dt-precision-20261202
"$py" "$p/fusion_policy.py" search
"$py" "$p/fusion_policy.py" verify
"$py" "$p/fusion_prefix.py"
"$py" "$p/selective.py" search
"$py" "$p/selective.py" verify
"$py" "$p/foreground_only.py" search
"$py" "$p/foreground_only.py" verify
```
