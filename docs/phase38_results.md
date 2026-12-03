# Phase 38 — pre-HPC target-action benchmarks

Status: complete negative result. The four-class support contract passed, but the
frozen localized-appearance probe failed its registered control gate, so the
target-fusion benchmark stops before B3 and no target-fusion HPC run is warranted.

B0 reproduced the registered support totals with no source-linkage or role
violations: the take pair has 516 fit, 65 calibration, and 83 selection segments;
the put-down pair has 448 fit, 54 calibration, and 78 selection segments. The
benchmark remains frozen to classes 2, 3, 8, and 9.

B1 generated a deterministic 100-sample audit packet with 25 samples per class,
balanced 13 fit / 12 calibration per class. All 100 blinded causal crops were
recovered from 25 hash-verified development recordings and retained as portable
evidence with a contact sheet. Human object-identifiability annotations remain
pending, and no protected-final media was opened.

B2 used 2,569 fit updates and evaluated once on 297 P13/P14 calibration updates.
Ordered grid-and-position features reached 0.4052 target macro-F1, below the
localized-CLS control at 0.5149. Evidence deltas were negative on both subjects:
-0.1900 on P13 and -0.0850 on P14. Temporal shuffle reached 0.2201, spatial
permutation 0.3386, and the wrong-object control 0.1158. The ordered representation
contains signal, but it does not beat the strongest simpler control.

A post-hoc paired diagnostic leaves that decision unchanged. Localized CLS is
correct on 69 calibration updates where the ordered grid is wrong, versus 42 in
the opposite direction (exact McNemar p=0.0132), and it wins the paired count on
both P13 and P14. The sampled crop metadata shows 99/100 fresh localizations and
only 3/100 edge-clamped crops, so fallback/reuse and crop clamping do not
automatically explain the failed probe. This diagnostic is descriptive only and
was not used to select a model or threshold.

B3 now enforces the B2 prerequisite before creating an output directory. A
one-epoch implementation smoke exercised all six conditions, but it is labeled
`benchmark_eligible: false` and is not scientific evidence. B4 exercised the same
non-promotable path on CPU, confirmed the corrected causal RGB contract and exact
skeleton fallback, and measured 0.00126 ms/update p95 plus 284.8 MB/s cache read
throughput. These runtime numbers characterize only the local smoke path.

Reproduce the portable decision with:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_target_contract.py --out docs/phase38_target_contract.json
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_visibility_audit.py --out docs/phase38_visibility_audit --maximum-per-class 25
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_recover_visibility_media.py --manifest docs/phase38_visibility_audit/visibility_audit_manifest.json --out docs/phase38_visibility_audit
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_visibility_audit.py --manifest docs/phase38_visibility_audit/visibility_audit_manifest.json --out docs/phase38_visibility_audit --annotations visibility_annotations.json
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_target_probe.py
PYTHONPATH=src:scripts .venv/bin/python scripts/phase38_target_diagnostics.py
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase38_manifest.py
```

The next experiment should not be an HPC fusion sweep. Complete the blinded B1
annotations first; then replace or simplify the object representation only if the
audit identifies a measurable visibility or crop-coverage failure.
