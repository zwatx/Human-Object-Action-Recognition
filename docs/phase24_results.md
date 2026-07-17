# Phase 24 — structured-label and evaluation contract

Status: complete. R5 is frozen, and R6 causal progress baselines may open.
Protected-final subjects P02/P05/P06/P07 remain unopened.
Decision: `<!-- har-claim:start phase24-decision -->open_r6_progress_baselines<!-- har-claim:end phase24-decision -->`.

## Source audit

The contract was generated from the fit, calibration, and selection annotation
rows only. The registered source contains 3,589 development segments, 13
meta-action classes, seven operations, and <!-- har-claim:start phase24-fine-labels -->102<!-- har-claim:end phase24-fine-labels --> operation-qualified fine labels.
The previously repeated count of 74 fine labels is not the schema present in
the checked source annotations.

Fine action text is not a deterministic substitute for the annotated meta
class. Twenty-one exact fine labels occur with more than one meta class; the
contract preserves every observed mapping and count instead of choosing the
majority label. Operation IDs and lexical action types are directly available,
but InHARD has no canonical procedure-step graph, ordinal, correctness label,
or multi-person actor-assignment target. `task_step` therefore remains
`unknown`/`unsupported`, while `actor_role=worker` is fixed and unscored.

## Evaluation contract

The primary learned tuple slice contains the eight discriminative Take/Put
meta-actions spanning screwdriver, measuring rod, component, and subsystem.
Actor role, background `none`, unsupported `unknown`, sheets/system values
fixed by the verb, operation metadata, and task step are excluded so easy
constants cannot inflate performance.

The evaluator reports pooled tuple accuracy and macro-F1 plus an unweighted
mean over recordings that contain eligible support. Empty recording slices are
reported and skipped rather than converted to zero. Object accuracy conditioned
on a correct verb remains diagnostic because the current output is a
deterministic decomposition of the predicted meta-action, not an independently
learned object estimate. Component calibration uses probability vectors, and
abstention reports risk/coverage, AURC, selective accuracy, and effective
correctness so rejected supported examples still reduce coverage.

## Artifacts and reproduction

- `docs/inhard_structured_contract_v1.json` contains the strict meta and
  fine-label maps, provenance, support levels, and evaluation slices.
- `docs/phase24_results_manifest.json` binds the portable contract bytes and
  protocol decision.
- `scripts/phase24_build_structured_contract.py` reproduces the tracked files
  from local development annotations without opening protected-final arrays or
  media.
- `scripts/check_phase24_contract.py` validates the tracked package from a
  fresh clone without requiring ignored raw data.

```sh
PYTHONPATH=src:scripts .venv/bin/python \
  scripts/phase24_build_structured_contract.py --check
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase24_contract.py
PYTHONPATH=src:scripts .venv/bin/python -m unittest \
  tests.test_structured_contract tests.test_structured_reporting
```

The focused suite contains 13 tests covering strict schema validation, all 102
fine labels, ambiguous fine-to-meta mappings, unknown versus none, fixed-field
exclusion, multi-participant ambiguity, tuple slicing, recording aggregation,
component calibration, and abstention accounting.
