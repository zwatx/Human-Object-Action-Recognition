# D12 foreground recovery with fixed component-release predictions

The weak-entry rule missed D12's original foreground count by one (1,097 versus 1,098). It recovered five of 79 Put down component decisions, including one more than the operating thresholded context model, but increased pooled gap false positives by 45 frames. This follow-up fixes the entire weak-entry release mask, aims to restore D12 to at least 1,098 foreground matches, and requires lower gap errors than the operating model on both workers. It also carries forward pooled accuracy, foreground recall, four-target macro F1, segment F1@50, and the D11 foreground floor of 801. [Prior worker repair](har_dt_worker_repair_20261202.md) · [Thresholded context model](har_dt_contextual_20261202.md)

The first sweep allowed existing foreground calls to change identity and used a veto triggered by weak motion and disagreement from the pose and phase-prior ablation. Of 34,020 settings, 315 met the pre-segmentation safeguards. Their segment F1@50 fell below the operating floor. The registered run ended at checkpoint. Independent review exercised all 34,020 rules on synthetic recording boundaries and confirmed unchanged release predictions and identical sweep and replay decisions. [First checkpoint selection](../../work/har-dt-worker-repair-20261202/lastmile/selection.json)

The next sweep used the background probability from the previous gradient out-of-fold calibration. A current weak wrist score requires corroboration before flipping a continuing action to background. The front-pick recovery uses current motion and wrist evidence, supported by sustained pose predictions or a recent front-pick call. The screwdriver-return correction uses the recent pickup cue. Each feature reads only the current or preceding updates, with per-capture resets. All weights are existing gradient-fit assets. The chosen D09/D10 setting removed 191 and 75 false-positive frames from the operating baseline, respectively. Overall and foreground counts, target macro F1 and segment F1@50 all exceeded the operating checkpoint values. The 20 correct release decisions and entire release mask matched the original weak-entry policy. [Continuity registration](../../work/har-dt-worker-repair-20261202/continuity/registration.json) · [Continuity checkpoint proof](../../work/har-dt-worker-repair-20261202/continuity/checkpoint_verification.json)

The locked continuity replay raised D12 from 1,097 to 1,111 and reduced pooled false-positive frames from 14,893 to 14,807 against the operating model. It retained all 32 release calls and their five matches. Relative to operating, D11 lost nine foreground matches and D12 added 22 gap false-positive frames. The subsequent narrower veto limits suppression to gap-prone classes. An aggregate confusion comparison showed that most of D11's losses came from classes outside that group. The new setting still came from D09/D10 only. It removed 121 and 100 gap false-positive frames, respectively, in the checkpoint comparison and cleared all checkpoint safeguards before scoring. [Class-specific selection](../../work/har-dt-worker-repair-20261202/stratified/selection.json) · [Class-specific checkpoint proof](../../work/har-dt-worker-repair-20261202/stratified/checkpoint_verification.json)

## Locked results

| Held metric | Operating context | Previous weak-entry | Continuity veto | Class-specific veto |
| --- | ---: | ---: | ---: | ---: |
| D12 correct foreground, floor 1,098 | 1,075 | 1,097 | 1,111 | 1,110 |
| D11 correct foreground, floor 801 | 801 | 802 | 792 | 800 |
| D12 gap false-positive frames | 8,755 | 8,830 | 8,777 | 8,808 |
| D11 gap false-positive frames | 6,138 | 6,108 | 6,030 | 6,063 |
| Pooled gap false-positive frames | 14,893 | 14,938 | 14,807 | 14,871 |
| Pooled gap FPR | 17.88% | 17.93% | 17.77% | 17.85% |
| Put down component correct / 79 | 4 | 5 | 5 | 5 |
| Put down component F1 | 7.55% | 9.01% | 9.01% | 9.01% |
| Overall correct | 6,511 | 6,534 | 6,547 | 6,549 |
| Pooled foreground correct | 1,876 | 1,899 | 1,903 | 1,910 |
| Four-target macro F1 | 36.71% | 37.80% | 38.04% | 37.98% |
| Segment F1@50 | 27.56% | 27.74% | 27.84% | 28.19% |

Both fixed candidates exceeded D12's original foreground count, lowered pooled gap FPR, and kept the exact 32 weak-entry release calls, including all five matches. The narrower veto reduced D11's foreground deficit from nine to one, while giving up some of the pooled gap improvement. Both candidates passed 10 of 13 checks. Both fell below the D11 foreground floor and increased D12 gap false positives. The remaining combined check required a gap reduction on both workers. The thresholded context model remains the operating choice. [Continuity replay](../../work/har-dt-worker-repair-20261202/continuity/held_report.json) · [Class-specific replay](../../work/har-dt-worker-repair-20261202/stratified/held_report.json)

## Verification

Fresh replay reproduced both sets of 9,583 decisions exactly using a different inference batch size. The report, class-ID archive, and lock digests matched, and comparison of archived class IDs independently confirmed exact preservation of the weak-entry release mask. The continuity features passed 768 synthetic prefix and capture-reset checks, and 41 focused causal tests passed. Development thresholds were chosen on D09/D10. The D11/D12 recordings were reused diagnostics, and prior aggregate replay results guided the refinement. Physical protected-final data stayed sealed. [Continuity verification](../../work/har-dt-worker-repair-20261202/continuity/held_verification.json) · [Class-specific verification](../../work/har-dt-worker-repair-20261202/stratified/held_verification.json)

```sh
p=work/har-dt-worker-repair-20261202
zsh "$p/run_local.sh" lastmile_policy.py search
zsh "$p/run_local.sh" continuity_policy.py prove
zsh "$p/run_local.sh" continuity_policy.py verify
zsh "$p/run_local.sh" stratified_policy.py prove
zsh "$p/run_local.sh" stratified_policy.py verify
zsh "$p/run_local.sh" audit_continuity.py
```
