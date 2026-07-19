# Phase 30 — evidence provenance and narrative drift hardening

Status: complete evidence hardening. Decision:
`retain_gated_closeout_with_hardened_evidence`.

Phase 30 does not reopen a model branch. It binds the exact evidence behind the
Phase 28 dataset-limitation conclusion and makes the most decision-relevant
numbers in the Phase 24–29 Markdown reports recompute from their JSON manifests.
Selection and protected-final arrays and media remained unopened.

## Source inventory

`docs/phase28_source_inventory.json` records five audited sources. The external
proposal is represented by its basename, byte count, six-page rendered review,
and SHA-256 receipt without storing an absolute user path. It motivates assist,
wait, and avoid decisions but contains no independent labeled examples, frozen
expert scenario specification, or reviewer agreement. The gitignored raw
InHARD CSV is independently bound by basename, byte count, SHA-256, and its
fourteen audited schema fields. The three repository sources are confined paths
with checked byte counts and hashes; they describe recognition annotations,
analysis, and experiment evidence rather than robot decision targets.

This strengthens the existing 0/4 Phase 28 pre-gate without changing it. A
source inventory documents what was inspected; it does not convert motivating
proposal language into independent decision labels.

## Narrative claims

`docs/phase30_narrative_claims_v1.json` registers twelve visible claim markers,
two in each Phase 24–29 result narrative. Each marker names a source manifest,
JSON pointer, and formatter. The checker requires exactly one start and end
marker, resolves the current manifest value, and compares it with the visible
Markdown token. Missing, duplicate, unregistered, or stale tokens fail.

## Verification

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase30_evidence_hardening.py
PYTHONPATH=src:scripts .venv/bin/python -m unittest \
  tests.test_phase28_usefulness_pregate \
  tests.test_phase29_protected_final_decision \
  tests.test_phase30_evidence_hardening
PYTHONPATH=src:scripts .venv/bin/python scripts/validate_repository.py
```
