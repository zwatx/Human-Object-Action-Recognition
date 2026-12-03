# Frozen InHARD model on InHARD-DT

This is an exploratory transfer test on the four previously held digital-twin recordings for D11 and D12. It uses the same frozen physical-model checkpoints and fixed equal-fold probability aggregation as the earlier physical selection diagnostic. Both five-head arms apply the original 90/10 trailing readout independently within each recording. The reference uses its raw three-head posterior. The run uses native batched GPU encoding with causal, one-update CPU temporal heads. No models were fitted for this test. [Physical diagnostic](har_unseen_20261201.md) · [Transfer registration](../../work/har-dt-transfer-20261201/registration.json) · [Runner](../../work/har-dt-transfer-20261201/run.py)

## Inputs and interpretation

Each recorded BVH supplies the clock and joint positions. The runner verifies the published files against the local capture receipts and reconstructs the physical model's 21-joint, root-relative 45-frame windows at a 15-frame output stride. Parsed clocks and row counts must agree with the existing DT receipts. The pooled evaluation uses every decision from all four records. A separate sensitivity uses the first recording of each worker as fixed before scoring.

The 13 foreground action names map directly to the frozen vocabulary. Where different action intervals overlap, the later onset prevails, with lower canonical class ID as the tie-break. Uncovered time is the annotation-derived background proxy. Report foreground-only accuracy alongside pooled accuracy, and read event timing against the published VR intervals. The dataset describes distinct participants within this release. Cross-release participant overlap remains unresolved. The transfer results have no promotion authority. [Dataset release](https://zenodo.org/records/7644247) · [Action definitions](https://github.com/mejdidallel/InHARD-DT) · [Cohort audit](har_external_gate_20261201.md)

## Results

The candidate classified only **3 of 4,045 foreground updates** correctly. All three primary readouts recorded zero target macro F1, zero segment F1@50, and zero target confirmations within one second of the published VR onsets. Across 1,033 target updates the candidate had zero correct target predictions. The candidate predicted background on 9,289 of 9,583 updates (96.93%). An always-background rule earns 57.79% pooled accuracy on the same labels.

| Readout | Correct / total | Pooled accuracy | Foreground accuracy | Target macro F1 | Segment F1@50 | False positives on label gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Operating reference | 5,503 / 9,583 | 57.42% | 0 / 4,045 | 0.00% | 0.00% | 0.60% |
| Matched frozen 90/10 | 5,331 / 9,583 | 55.63% | 5 / 4,045 | 0.00% | 0.00% | 3.88% |
| Joint candidate 90/10 | 5,411 / 9,583 | 56.46% | 3 / 4,045 | 0.00% | 0.00% | 2.37% |
| Raw joint diagnostic | 5,403 / 9,583 | 56.38% | 3 / 4,045 | 0.00% | 0.00% | 2.50% |
| Raw frozen diagnostic | 5,322 / 9,583 | 55.54% | 4 / 4,045 | 0.00% | 0.00% | 4.03% |

The 90/10 candidate lost 92 correct updates against the reference and gained 80 against the matched frozen control. The same ordering held on the two first recordings, where the candidate correctly classified zero of 3,232 foreground updates. It met six of ten diagnostic rate and worker limits against the reference and ten of ten against the matched frozen control. Shared zeroes on the target and segment metrics explain why the matched-control checks could pass while recognition failed on this cohort. The four recordings had zero cross-label conflicts on the decimated label grid, so the overlap tie-break contributed no decisions.

| VR participant | Candidate correct / total | Operating reference correct / total | Matched frozen correct / total |
| --- | ---: | ---: | ---: |
| D11 | 2,660 / 4,427 | 2,679 / 4,427 | 2,626 / 4,427 |
| D12 | 2,751 / 5,156 | 2,824 / 5,156 | 2,705 / 5,156 |

## Verification

A separate process rebuilt every score from the saved logits and matched the independent recording and pooled metric implementations. A GPU perturbation run preserved all logits-derived probability readouts for the first 16 updates in each worker's first recording after replacing the next 16 windows. An independent source review checked role and receipt bindings, clock and normalization, and exercised the annotation rules on a synthetic timeline. [Full scores](../../work/har-dt-transfer-20261201/report.json) · [Metric replay](../../work/har-dt-transfer-20261201/verify.json) · [Causal prefix audit](../../work/har-dt-transfer-20261201/prefix.json)

CPU inference independently matched 2,400 GPU class decisions across 25 readouts on 48 updates per worker. The largest member logit difference was 7.63 × 10⁻⁶. A physical FIT probe reconstructed 783 archived input windows exactly. The median head-to-root distances were 125.53 raw coordinate units in that physical probe and 125.11 and 130.84 in the two first DT recordings. A whitespace-normalized skeleton hierarchy from one DT recording was identical to the physical probe's hierarchy, including all 72 offsets. A shared skeleton template is insufficient to identify people or explain performance. The checks found comparable coordinate scales. They leave the cause of the background collapse unresolved. [Cross-device and input measurements](../../work/har-dt-transfer-20261201/collapse_audit.json)
