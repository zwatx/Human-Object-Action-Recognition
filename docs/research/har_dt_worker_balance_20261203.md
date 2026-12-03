# D11 recognition and D12 false positives

The previous class-specific veto was one correct D11 foreground decision below the operating count (800 versus 801) and added 53 gap false-positive frames on D12. It retained all five correct component releases and raised D12 to 1,110 correct foreground decisions. The other continuity recipe reached 1,111 on D12 but lost nine foreground matches on D11. The operating floors are 801 correct foreground on D11 and 1,098 on D12. The gap ceilings are 6,138 false-positive frames on D11 and 8,755 on D12. This follow-up requires a strict reduction in both workers' gap errors and exact preservation of all weak-entry release calls. It reports preservation of pooled recognition relative to operating and the prior class-specific refinement. [Previous replay](har_dt_last_decision_20261203.md)

An aggregate change trace of the previous replay showed that D12's background-to-front-pick rule restored eight correct updates among nine changes, adding 22 gap false-positive frames. Existing vetoes removed 44 D12 gap frames and lost one correct foreground classification. On D11, the earlier veto removed 45 false-positive frames and lost one foreground hit, and the foreground relabeling also lost one net hit. These aggregates motivated keeping the front-pick recovery and fitting an independent gap probability. [Aggregate change audit](../../work/har-dt-worker-repair-20261202/balance_probe.py)

## Fitting and selection

Two new small gap heads use only the gradient split. Each update combines causal wrist and root motion with the current and preceding context posteriors. Every gradient posterior used as a head input comes from a model that omitted the subject. The soft training target is the annotated gap fraction in the frames that the decision represents, weighted by the number of represented frames. At inference, inputs use the current and past updates. All feature histories reset per recording.

The development search considered motion agreement for front picks and screwdriver returns, the new gap score, wrist activity, and protection for corroborated action calls. It selected on D09/D10 and froze the exact release mask. Of the 5,502 distinct retained settings evaluated, 219 passed the checks before segment scoring. The selected epoch-12 rule preserved all operating recognition floors, removed 122 D09 and 62 D10 gap frames, and matched all 20 checkpoint release hits from the previous refinement. The selected checkpoint target macro F1 of 26.38% was slightly below the previous class-specific refinement's 26.42%. This distinction is carried into the held analysis. [Gap-head fitting contract](../../work/har-dt-worker-repair-20261202/worker_balance/registration.json) · [Selected checkpoint recipe](../../work/har-dt-worker-repair-20261202/worker_balance/selection.json)

## Locked replay and refinements

The learned veto was too broad on the diagnostic workers. It reduced D11's gap errors by 498 against operating, but it lost seven D11 foreground decisions and increased D12's gap errors by 87. A narrower support test started with the previous class-specific rule and vetted front-pick restorations directly. It did not improve either worker's gap count over that parent. [Learned veto replay](../../work/har-dt-worker-repair-20261202/worker_balance/held_report.json) · [Restoration support replay](../../work/har-dt-worker-repair-20261202/support/held_report.json)

In the preceding class-specific rule, D12 had 2,469 gap frames labeled Take screwdriver. The next policy used only a preceding screwdriver return, current gap probability, pose, and wrist evidence to suppress unsupported pickup calls. It also permits returning independently corroborated Picking left calls to foreground. The selected checkpoint rule preserved the measured gains of the previous class-specific checkpoint. On held replay it reduced D12 gap errors to 8,740 and preserved 1,110 foreground matches, with D11 still one match below its floor. A subsequent foreground-only correction increased D12 to 1,111 without altering the background or release masks. It made no change to D11's foreground count. [Per-class diagnostic](../../work/har-dt-worker-repair-20261202/balance_class_probe.py) · [Screwdriver result](../../work/har-dt-worker-repair-20261202/screwdriver/held_report.json) · [Foreground-only result](../../work/har-dt-worker-repair-20261202/foreground_finish/held_report.json)

The final variant protected all Picking left calls from the weak-entry policy and concentrated the veto on unsupported screwdriver pickups. D09/D10 selected the rule and confirmed all checkpoint floors. On held replay this variant restored D11 to 801 and kept D12 at 1,111. D12 gap errors declined by 38 from the previous class-specific refinement and remained 15 above operating. The prior class-specific segment F1@50 declined by 0.20 percentage points, while accuracy, pooled foreground and target macro F1 improved. [Final checkpoint proof](../../work/har-dt-worker-repair-20261202/pick_rebalance/checkpoint_verification.json) · [Final held result](../../work/har-dt-worker-repair-20261202/pick_rebalance/held_report.json)

| Held metric | Operating | Previous class-specific | Foreground-only finish | Picking left protection |
| --- | ---: | ---: | ---: | ---: |
| D11 foreground correct | 801 | 800 | 800 | 801 |
| D12 foreground correct | 1,075 | 1,110 | 1,111 | 1,111 |
| D11 gap false-positive frames | 6,138 | 6,063 | 6,048 | 6,063 |
| D12 gap false-positive frames | 8,755 | 8,808 | 8,740 | 8,770 |
| Pooled gap false-positive frames | 14,893 | 14,871 | 14,788 | 14,833 |
| Put down component correct / 79 | 4 | 5 | 5 | 5 |
| Overall correct / 9,583 | 6,511 | 6,549 | 6,556 | 6,554 |
| Pooled foreground correct | 1,876 | 1,910 | 1,911 | 1,912 |
| Target macro F1 | 36.71% | 37.98% | 38.14% | 38.14% |
| Segment F1@50 | 27.56% | 28.19% | 28.11% | 27.98% |
| Operating safeguards passed | — | 10/13 | 12/13 | 11/13 |

All five candidates were scored on the same two reused VR workers and retained exactly the 32 weak-entry release calls, including five correct. A fresh inference replay reproduced every decision for every candidate. The source review and synthetic audits covered subject-disjoint fitting, frame-weighted training targets, per-capture causality, and the frozen release calls. The experiment additionally ran 1,152 gap-feature and foreground-policy prefix checks, 960 screwdriver prefix checks, and 41 focused unit tests. The checkpoint recipe for the gap-head policy reproduced exactly on a repeated search. The gradient-only registration did not separately hash the gap-target metric source. Subsequent support and screwdriver registrations include that source fingerprint. The replay results do not measure transfer to fresh workers. Physical protected-final data remained sealed. [Final replay verification](../../work/har-dt-worker-repair-20261202/pick_rebalance/held_verification.json)

Neither final option clears the joint gate. The foreground-only finish reduces D12 gap errors below operating and misses the D11 foreground floor by one. Picking left protection fixes that miss and leaves D12 gap errors above operating. Both are below the previous class-specific segment F1@50 and above operating on that metric.
