# Phase 23 — Frozen video representation feasibility screen

Phase 23 tested the roadmap's single permitted representation screen after
R0–R3. A frozen torchvision R3D-18 Kinetics-400 encoder saw the full overhead
quadrant through eight strictly trailing frames decoded at 6 Hz. A fixed
fit-only linear probe summarized 13 causal updates and was compared with the
ordered full-frame CLS baseline and its registered history-shuffle control.

The bounded screen used six recordings from fit subjects P10/P11/P12 and all
three recordings from calibration subjects P13/P14, for 7,202 updates. This
was a feasibility screen over one archive block, not a full development-set
estimate. No P15/P16 selection media or P02/P05/P06/P07 final media was
opened.

## Fit/calibration result

| arm | frame macro-F1 | F1@50 | edit |
|---|---:|---:|---:|
| ordered full CLS | 0.2065 | 0.1236 | 42.7379 |
| history shuffle | 0.1757 | 0.1039 | 39.9913 |
| frozen R3D-18 full scene | 0.1907 | 0.0949 | 35.7921 |

The video representation lost 0.0158 macro-F1 and 0.0287 F1@50 against
ordered CLS. Its P13 F1@50 fell from 0.1719 to 0.1452 and its P14 F1@50 fell
from 0.0986 to 0.0642. It also trailed history shuffle by 0.0089 F1@50. Only
the causal extraction-contract check passed; all four performance conditions
failed.

## Decision

Stop the video-representation branch. Selection evaluation and expert fusion
remain unauthorized, so the screen does not spend the P15/P16 gate or train a
full video expert. The result rejects this frozen R3D-18 full-scene feature
under the registered bounded probe; it does not claim that all temporal video
representations are ineffective.

Reproduce the portable decision check with:

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase23_gate.py
```
