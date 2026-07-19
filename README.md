# HAR — Skeleton Action Recognition for Human–Robot Collaboration

Research pipeline for fine-grained human–object–action recognition in continuous
industrial assembly. The repository now has two deliberately separate evidence
tracks: trimmed-clip recognition and causal continuous-stream segmentation. Results
from one track are never promoted into the other without an explicit registered gate.

## Current state

The active streaming development reference is the causal skeleton TCN evaluated on
the frozen subject-disjoint selection split:

| Frame accuracy | Macro-F1 | Edit | F1@50 |
|---:|---:|---:|---:|
| 0.6197 | 0.4332 | 65.219 | 0.4912 |

Phase 16 completed all three seeds and passed every registered temporal promotion
row. Its preselected age-boundary refinement is the historical xsubject streaming
reference at 0.3601 F1@50, 0.3398 macro-F1, and 53.55 edit across three seeds. The
later temporal-pooling, temporal-RGB, long-tail, CTR-GCN, BlockGC, MAMP,
subject-adversarial, and localized-RGB branches all completed their development
gates without earning promotion. The actionable-state roadmap is also complete:
it froze an honest structured contract and reproducible unified readout, while the
progress, object-memory, and downstream-usefulness gates stopped before protected-
final access. A final boundary-conditioned residual-life pre-gate also stopped on
P13/P14 without opening selection or protected final. The Phase 16 result remains
the frozen streaming reference.

## Dataset

[InHARD](https://github.com/vhavard/InHARD) (Dallel et al., IEEE ICHMS 2020) — industrial
assembly with a UR10 cobot. 16 subjects, 38 recordings, **13 meta-action classes** and
102 operation-qualified fine labels in the checked source annotations, ~4,800 action
segments. The often-repeated count of 74 low-level actions does not match this source
schema. Skeleton modality: Perception Neuron mocap at ~120 Hz, 59-joint BVH.

The original trimmed baseline uses the **official cross-recording split**
(`S_train`=26 recordings / `S_val`=12 recordings) with the authors'
expert/beginner tags. Later streaming experiments use the frozen subject roles in
`src/har/protocol.py`: eight fit subjects, two calibration subjects, two selection
subjects, and four protected-final subjects. Training, checkpoint selection, and
gating validate these roles before consuming artifacts.

The full ~50 GB RGB archive is not retained. RGB jobs range-fetch recordings,
derive versioned causal features, and delete remote video blocks afterward; a few
locally verified recordings may remain for QC.

## Core pipeline

| Stage | Command | Output |
|-------|---------|--------|
| Preprocess | `python -m har.prepare_data --data-root data/InHARD` | `data/processed/{train,val}.npz` (N, 3, 120, 21) |
| Train | `python -m har.train --out outputs/run1 --epochs 60` | `outputs/run1/best.pt`, `history.json` |
| Evaluate | `python -m har.evaluate --run outputs/run1` | `outputs/run1/figures/*`, `report.json` |

Run with `PYTHONPATH=src` and the project venv (`.venv`).

Continuous-stream work is artifact-first. Phase scripts under `scripts/` prepare
causal update data, train bounded candidates, persist pickle-free predictions, and
recompute decisions from those predictions. Shared protocol, reporting, audit, and
causal-decoding logic lives under `src/har/`; experiment-specific gates remain in
their named `check_phase*_gate.py` scripts.

## Evidence map

| Evidence | Status | Source of truth |
|---|---|---|
| Trimmed paper results | frozen | `docs/paper/results_manifest.json` |
| Phase 15 streaming baseline and background training | complete | `docs/phase15_results.md` |
| Phase 16 causal temporal segmentation | complete; temporal family promoted | `docs/phase16_results_manifest.json` |
| Accuracy-recovery architecture campaign | complete negative result | `.plans/2026-07-14_har_accuracy_recovery_final_closeout_review.html` |
| Phase 21 localized RGB | complete negative result | `docs/phase21_results_manifest.json` |
| Phase 24 structured-label contract | complete; contract frozen | `docs/phase24_results_manifest.json` |
| Phase 25 causal action progress | complete negative result | `docs/phase25_results_manifest.json` |
| Phase 26 unified structured state | complete diagnostic baseline | `docs/phase26_results_manifest.json` |
| Phase 27 object-memory screen | complete negative result | `docs/phase27_results_manifest.json` |
| Phase 28 HRC usefulness pre-gate | closed; dataset limitation | `docs/phase28_results_manifest.json` |
| Phase 29 protected-final decision | complete gated closeout; final unopened | `docs/phase29_results_manifest.json` |
| Phase 30 evidence hardening | complete; provenance and narrative claims bound | `docs/phase30_results_manifest.json` |
| Phase 31 boundary-conditioned residual life | complete negative result; stopped at calibration | `docs/phase31_results_manifest.json` |
| Actionable-state research roadmap | complete | `.plans/2026-07-16_har_roadmap_from_recognition_benchmarks_to_actionable_hrc_state.html` |

### Reproducible setup and checks

The frozen environment uses Python 3.13 and the pinned direct dependencies in
`requirements.txt`:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover \
  -s tests -p 'test_*.py' -v
PYTHONPATH=src:scripts .venv/bin/python scripts/validate_repository.py
PYTHONPATH=src:scripts .venv/bin/python scripts/smoke_pipeline.py
```

Datasets, checkpoints, feature arrays, and video archives are intentionally not
bundled. Repository-portable manifests contain compact metrics, provenance, and
hashes needed to reproduce published decisions. Large local artifacts remain under
ignored `data/` and `outputs/` paths unless a compact report is deliberately
force-added to a manifest-backed evidence package.

`docs/experiment_index.json` is the compact pipeline index. It records each active
or completed experiment's status, commands, inputs, outputs, reference metrics,
portable evidence, and gate decision. `scripts/validate_repository.py` checks that
index, recomputes the Phase 16 and Phase 21–31 portable decisions, validates every
paper result mapping, and reproduces the compact Phase 15 gate from tracked files.
The synthetic smoke exercises the real prepare, train, evaluate, environment,
one-shot claim, receipt, path-confinement, and hash-validation contracts on CPU.

### Baseline modeling choices
- **21 major body joints** selected from the 59-joint BVH (finger joints dropped for the
  baseline; they can return for the fine-grained phase). See `prepare_data.BODY_JOINTS`.
- Actions segmented from continuous recordings via `InHARD.csv` BVH frame annotations,
  downsampled 120→30 Hz, center-cropped/edge-padded to a 4 s (120-frame) window,
  first-frame root-centered.
- **ST-GCN** (Yan et al., AAAI 2018): spatial graph conv with distance partitioning +
  temporal conv, 10 blocks, learnable edge importance, ~3.1M params. Runs on Apple MPS.

The original `evaluate.py` path still produces training curves, confusion and
per-class metrics, feature projections, expert-versus-beginner accuracy, inference
latency, and early-recognition curves. Continuous-stream claims use the stricter
causal evaluator and segment metrics instead of treating trimmed accuracy as an
online result.
