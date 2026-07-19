# Phase 31 — boundary-conditioned residual life

Status: complete negative result. The deterministic residual-life table stops at
P13/P14 calibration; selection and protected-final artifacts remain unopened.

Phase 31 tested whether the frozen causal boundary probability adds useful
progress signal when conditioned on decoded class and exact causal action age.
The model is an empirical lookup table, not a formal survival estimator. It uses
the fallback order `(class, age, boundary bin)`, `(class, age)`, `age`, then the
FIT-global median, with zero progress and remaining time for decoded background.

The first checkpoint caught FIT-holdout leakage in exploratory figures before
implementation or calibration access. The corrected screen excluded every P11/P12
row while comparing 20 registered configurations. Two boundary bins and minimum
support 10 won, improving strict-holdout progress MAE by 10.1% and remaining-time
MAE by 0.087 seconds over elapsed isotonic, so the candidate was refit on all FIT
subjects and opened once on P13/P14.

The calibration result did not generalize. P13 progress MAE was 0.2691 versus
0.2678 for the best clock, and remaining-time improvement was 0.047 seconds.
P14 progress MAE was 0.2652 versus 0.2629, while its 0.148-second remaining-time
gain narrowly missed the registered 0.15-second threshold. Boundary conditioning
improved remaining-time MAE over the class-age ablation by only 0.005 seconds on
P13 and 0.004 seconds on P14. FIT-derived 80% intervals covered 55.1% and 56.7%,
well below the 75% floor. Only 3 of 12 subject-gate rows passed.

Monotonic decoding reduced progress violations to zero and the saved temporal
probabilities remained byte-identical, so the negative decision reflects utility
and uncertainty failures rather than causal or provenance drift. No threshold,
binning, or interval was retuned after P13/P14. Decision: `stop_at_calibration`.

Reproduce the result and portable decision with:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/phase31_fit_residual_life.py
PYTHONPATH=src:scripts .venv/bin/python scripts/phase31_eval_residual_life.py
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase31_manifest.py
```
