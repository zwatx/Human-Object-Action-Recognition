# Diagnosing and repairing InHARD-DT recognition

The previous frozen physical InHARD candidate classified 3 of 4,045 DT foreground decisions correctly. It predicted background on 96.93% of all 9,583 updates. The prior result included independent metric replay and sampling across CPU and GPU. [Frozen transfer baseline](har_dt_transfer_20261201.md)

## What caused the failure

The frozen model uses world XYZ coordinates after subtracting the root position at the oldest frame of the input window. It applies learned per-joint, per-axis batch normalization. The subtraction preserves body direction. The median horizontal shoulder angle was +107.7° on 18,156 physical FIT updates, −56.0° on DT gradient updates, and −67.7° on DT checkpoint updates. Bone lengths, vertical direction, joint naming, and decimation were consistent with the shared motion-capture setup. [Orientation audit](../../work/har-dt-repair-20261202/orientation.json) · [Physical input reconstructor](../../work/har-unseen-20261201/validate.py)

A 180° rotation around the vertical axis recreated the failure on a physical FIT recording. All 783 reconstructed windows matched the canonical cache before rotating. With the same model, labels, and timestamps, the half-turn dropped foreground accuracy from 83.79% to zero and raised background predictions from 31.67% to 96.93%. The test uses one FIT recording and demonstrates the frozen model's sensitivity to a change in heading. [Physical intervention](../../work/har-dt-repair-20261202/physical_counterfactual.json)

The reverse intervention on two DT checkpoint prefixes confirmed that direction explains part of the failure. The frozen candidate's foreground accuracy went from zero to 7.52%. Its forced-foreground accuracy, where the background class cannot win, increased from 0.15% to 13.35%. Its false-positive rate on unannotated time increased from 0.95% to 55.27%. The half-turn reduced the collapse and left most action rankings wrong. A background threshold change would leave those rankings untouched. [Paired checkpoint replay](../../work/har-dt-repair-20261202/orientation_checkpoint/report.json) · [Independent replay](../../work/har-dt-repair-20261202/orientation_checkpoint/verification.json)

## Repair design

Two causal heads use the same 14-class DT target mapping and half-second output clock. The first uses one frozen physical ST-GCN with its inputs rotated by 180° and a new DT feature normalizer and temporal head. The second uses the DT body-relative pose, motion, and local wrist cues. Each arm trains two fixed seeds for 24 epochs on eight DT gradient workers. Checkpoint choice and arm choice use two different DT workers. The objective gives equal weight to all-foreground macro F1 and four-target macro F1, with a penalty for false positives on background-proxy updates.

The aligned path uses the canonical 45-frame skeleton windows. The pose path uses the existing receipt-bound causal cue cache. Both reset temporal state at the start of each recording and preserve the 15-frame stride and 14 output labels. DT annotation gaps form the background proxy, and interval boundaries are based on the publishers' VR procedure. These results describe the known DT split. The two DT held workers were evaluated previously in the failed transfer, and their overlap with physical InHARD remains unresolved. The physical protected final split stays sealed.

The development input audit found one blank motion line inside D10_R02. The reader skips blank lines before counting and decimating motion rows. The audit checks declared frame counts in all 22 development BVHs, and a clean-record control compares both the windows and the cached embeddings to the original reader. [Cache completion and audit](../../work/har-dt-repair-20261202/complete_features.py) · [Training registration](../../work/har-dt-repair-20261202/adaptation/registration.json)

## Checkpoint selection and held results

The checkpoint split selected the two-seed DT pose-and-wrist ensemble. It achieved 20.65% target macro F1, 23.07% all-foreground macro F1 and 17.36% background-proxy update FPR on the checkpoint workers. The aligned frozen encoder with a DT-trained head achieved 12.40%, 20.40% and 16.96%, respectively. Both checkpoint posterior arrays and all four fit receipts were bound into the held registration before scoring. [Checkpoint decision](../../work/har-dt-repair-20261202/adaptation/decision.json) · [Held registration](../../work/har-dt-repair-20261202/adaptation/held_registration.json)

| Readout | Correct / 9,583 | Pooled accuracy | Foreground correct / 4,045 | Target macro F1 | Segment F1@50 | False positives on label gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always background | 5,538 | 57.79% | 0 | 0.00% | 0.00% | 0.00% |
| Frozen physical reference | 5,503 | 57.42% | 0 | 0.00% | 0.00% | 0.60% |
| Frozen physical 90/10 candidate | 5,411 | 56.46% | 3 | 0.00% | 0.00% | 2.37% |
| DT pose and wrist | **6,252** | **65.24%** | **1,763** | **33.78%** | **25.12%** | **20.31%** |

The DT model correctly recognized 481 of 1,033 target updates and confirmed 20.79% of target onsets within one second of their published VR timestamps. Foreground accuracy improved to 38.09% on D11 and 47.76% on D12. Recognition improved for all four target classes. Put down component remains the weakest target with 1 of 79 correct, versus 297 of 434 for Take screwdriver, 149 of 389 for Put down screwdriver and 34 of 131 for Take component.

The new model trades a 17.94-point increase in label-gap false positives for recovery of action recognition relative to the frozen 90/10 model. The results support a DT-specific repair. The new scoring path is confined to this transfer study. It carries no physical gate or promotion result.

## Verification and reproduction

Held scoring used one causal update at a time. A fresh full-recording head replay reproduced all 9,583 decisions with a maximum posterior difference of 5.36 × 10⁻⁷. Replacing later inputs left the first 16 updates exactly intact for both heads on every held recording. An independent scorer reproduced the metrics. The focused causal segmentation and benchmark tests passed 37/37. The broad historical repository validator was outside the data scope. [Held report](../../work/har-dt-repair-20261202/adaptation/held_report.json) · [Replay verification](../../work/har-dt-repair-20261202/adaptation/held_verification.json)

Run from the project root with the existing local weights and DT inputs. The final held scorer uses the corrected baseline receipt key and binds the actual causal inference source. The original training registration remains reproducible.

```sh
cd work/har-safeguarded-accuracy-20261128-worker
export PYTHONPATH=src:scripts:../../src:../../scripts:../har-unseen-20261201:../har-dt-transfer-20261201
export PYTORCH_ENABLE_MPS_FALLBACK=0
py=../../.venv/bin/python
p=../har-dt-repair-20261202
"$py" "$p/adapt.py" register
"$py" "$p/complete_features.py"
"$py" "$p/adapt.py" train --arm aligned_frozen_encoder
"$py" "$p/adapt.py" train --arm pose_wrist
"$py" "$p/evaluate_adaptation.py" lock
"$py" "$p/evaluate_adaptation.py" score
"$py" "$p/evaluate_adaptation.py" verify
```
