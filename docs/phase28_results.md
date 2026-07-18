# Phase 28 — Downstream HRC usefulness pre-gate

Status: complete negative result. Decision: `<!-- har-claim:start phase28-decision -->close_r9_dataset_limitation<!-- har-claim:end phase28-decision -->`.

R9 requires a decision target that is independent of the recognition outputs:
either independently labeled assist/wait/avoid/no-action decisions or a frozen,
expert-reviewed scenario specification with recorded reviewer agreement. The
development evidence contains neither. The summer research proposal motivates
those decisions but does not specify or label them; repository documentation and
the InHARD annotations contain human action, timing, operation, and subject fields,
not robot-decision targets; and the Phase 21 result evidence concerns recognition
performance rather than HRC decisions.

The exact audited versions are bound in `docs/phase28_source_inventory.json`.
The proposal is recorded as an external SHA-256 receipt, while repository
sources are checked by confined path, byte count, and hash. This inventory
strengthens provenance but does not create an independent target artifact.

## Pre-gate result

| pre-gate condition | evidence | result |
|---|---|---|
| Independent labels or a frozen expert-reviewed specification | Neither source exists | fail |
| Target provenance independent of model outputs | No independent target artifact; zero labeled examples | fail |
| Reviewer agreement on the decision rule | No decision-rule review exists for either permitted target route | fail |
| Same coarse label with different decisions | Zero independently labeled pairs | fail |

<!-- har-claim:start phase28-gates-passed -->0<!-- har-claim:end phase28-gates-passed --> of four pre-gate rows pass, so usefulness evaluation and a usefulness claim are
unauthorized. No protected-final arrays or media were opened; P02/P05/P06/P07
remain closed.

Targets deterministically derived from the evaluated actor, verb, object, progress,
phase, confidence, or event fields may be used to test serialization and policy
plumbing. Because those labels restate the model outputs being evaluated, they
cannot satisfy the independence pre-gate or justify a claim that richer recognition
improves HRC decisions.

R9 can reopen only after an independent target artifact or frozen expert scenario
specification is registered, reviewer agreement is recorded, and the evaluation set
contains enough same-label/different-decision pairs to estimate object or phase
utility. Until then, the correct roadmap outcome is a documented dataset limitation,
not an offline assist/wait/avoid benchmark.

Reproduce the portable decision check with:

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase28_usefulness_pregate.py
```
