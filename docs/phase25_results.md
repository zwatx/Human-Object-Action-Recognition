# Phase 25 — causal action progress

Status: complete negative result. The three-seed progress head is not promoted.
Protected-final subjects P02/P05/P06/P07 and the selection arrays remained unopened.

The experiment froze the Phase 18 causal skeleton TCN and trained only a small
head from its 128-dimensional hidden state, class probabilities, and causal
decoded action age. Checkpoint selection used a fixed P11/P12 holdout inside the
fit partition; P13/P14 were evaluation-only. The head predicted normalized
progress, remaining seconds, an 80% interval, and a completion probability.

Seed 0 cleared the registered continuation rule with a mean 6.1% progress gain
and 0.109-second remaining-time gain, so all three head seeds ran. The final
gate stopped the candidate: P13 improved progress by 3.0% and remaining time by
0.031 seconds, while P14 improved by 7.6% and 0.189 seconds. P14 interval
coverage was 73.0%, below the 75% lower bound, and P13 completion F1 improved
by -0.016 while P14 improved by 0.009. <!-- har-claim:start phase25-gates-passed -->6<!-- har-claim:end phase25-gates-passed --> of twelve per-subject rows passed.

Completion is decoded as a one-shot event on an active-action exit with a
0.5 probability rising edge, one-update lookback, and one-update refractory
period, reset for each recording. The raw completion probability remains in
the prediction artifact for diagnostics.

The monotonic decoder reduced violations to zero on both subjects, and every
saved class and boundary probability remained byte-identical to the frozen
temporal source. The result therefore rejects this learned progress head without
changing the settled action recognizer. Its seed-0 outputs remain available as
a diagnostic input to the Phase 26 unified structured baseline, but they are not
a promoted operational component. Decision: `<!-- har-claim:start phase25-decision -->stop_causal_progress<!-- har-claim:end phase25-decision -->`.

Reproduce the portable decision with:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase25_manifest.py
PYTHONPATH=src:scripts .venv/bin/python -m unittest \
  tests.test_action_progress tests.test_phase25_progress \
  tests.test_phase25_train_eval tests.test_phase25_gate \
  tests.test_phase25_manifest
```
