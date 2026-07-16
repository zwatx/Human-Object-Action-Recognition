# Phase 21 — causal localized-RGB results

Status: complete negative result. The registered localized-RGB candidate failed
the frozen N3 selection gate, so the RGB branch stops and N4 residual fusion is
not authorized. Protected-final subjects P02/P05/P06/P07 remain unopened.

## Frozen experiment

The five registered arms used the same fit/calibration/selection roles, seeds
0 and 1, 60-epoch budget, 13-update causal context, and small temporal expert.
Fit subjects supplied normalization and optimizer updates, P13/P14 selected the
earliest maximum calibration endpoint macro-F1 checkpoint, and each completed
run made one claimed evaluation on P15/P16. The gate recomputed metrics from the
persisted prediction artifacts rather than trusting report summaries.

The shared legacy protocol object retains `checkpoint_role: selection` because
it describes the repository-wide subject partition. Phase 21's explicit
`n3_role_contract` is authoritative for this experiment and records calibration
checkpointing plus one-shot selection evaluation; training and gate validation
both enforce that contract.

| arm, mean over seeds 0/1 | macro-F1 | edit | F1@50 |
|---|---:|---:|---:|
| Ordered full CLS control | **0.3353** | **58.503** | **0.2586** |
| Ordered 2-frame 3x3 grid + center candidate | 0.3022 | 54.791 | 0.2249 |
| History shuffle | 0.2914 | 54.007 | 0.2007 |
| Fixed relative-cell permutation | 0.2130 | 47.059 | 0.1889 |
| Absolute-center shuffle | 0.3034 | 55.137 | 0.2326 |

The ordered grid candidate improved F1@50 by 0.0242 over history shuffle, but
it regressed by 0.0337 against ordered CLS. Its macro-F1 and edit deltas against
ordered CLS were -0.0331 and -3.713, well outside the registered -0.005 and
-1.0 guardrails.

## Frozen gate decision

The candidate had to clear every rule against both ordered CLS and history
shuffle. It failed seven checks:

- F1@50, macro-F1, and edit all failed against ordered CLS.
- P15 pooled F1@50 regressed by 0.0859 against ordered CLS and by 0.0119
  against history shuffle.
- Only two of four recordings were non-negative against ordered CLS, below the
  required three.
- Only family 4/5 improved by at least 0.020 against ordered CLS; families 2/3
  and 8/9 regressed by 0.0186 and 0.0655.

P16 was non-negative and the candidate cleared its aggregate guardrails against
history shuffle, so the cache contains useful spatial/temporal signal. The
ordered full-dimensional CLS representation still generalized better, while
the similar ordered-grid and absolute-center-shuffle means do not support a
claim that the frozen hand-centered crop isolated object-specific evidence.
Those observations are diagnostic only and do not override the preregistered
stop condition.

## Reproduction and evidence

The exact ten training runs are under `outputs/phase21/n3_<arm>_s<seed>` and
their one-shot selection evaluations are under
`outputs/phase21/n3_eval_<arm>_s<seed>`. Every evaluation has a persistent
selection claim, receipt, report, audit, and prediction artifact. The complete
decision, thresholds, exact hashes, recomputed metrics, subject/recording
deltas, and family deltas are in `outputs/phase21/n3_gate.json`. The compact
repository-portable ledger is `docs/phase21_results_manifest.json`; it preserves
the decision and gate hash even when large `outputs/` artifacts are excluded.

```sh
reports=()
for arm in ordered_cls ordered_grid_position history_shuffle \
  relative_cell_permutation absolute_center_shuffle; do
  for seed in 0 1; do
    reports+=(--report "outputs/phase21/n3_eval_${arm}_s${seed}/selection_report.json")
  done
done
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase21_local_rgb_gate.py \
  "${reports[@]}" --out outputs/phase21/n3_gate.json
```

The command exits nonzero because the registered gate failed; the persisted
decision is `stop_rgb_branch_no_fusion`. The existing causal skeleton TCN
remains the development reference at 0.6197 frame accuracy, 0.4332 macro-F1,
65.219 edit, and 0.4912 F1@50. No protected-final evaluation is justified by
Phase 21.

## Verification

- `PYTHONPATH=src:scripts .venv/bin/python -m unittest tests.test_phase21_local_rgb tests.test_phase21_local_rgb_gate tests.test_local_rgb_cache` — 37 passed.
- `PYTHONPATH=src:scripts .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` — 331 passed.
- Phase 21 Python sources compile, `git diff --check` passes, and the reviewed
  localized-cache filenames contain no protected-final subject.
- Two fresh read-only reviewers independently recomputed the N3 decision from
  the ten prediction artifacts and found no blocking issue. The gate artifact
  SHA-256 is `426c3b2ef4c12f49f588001b50af0903c8789871b615b5fd803562849fc54676`.
