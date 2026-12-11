# HAR — Action Recognition for Human–Robot Collaborative Assembly

Research codebase for skeleton-based and multimodal human–object action recognition in industrial assembly on InHARD (and IKEA ASM for trimmed clips). The repository keeps three evaluation tracks strictly separate—trimmed-clip classification, causal 13-class meta-action streaming, and causal 46-class object-level segmentation—and does not carry results across tracks without an explicit gate or protocol.

## Papers

| Paper | Status | Source | Build | Headline result |
|---|---|---|---|---|
| *Naming Objects the Sensor Cannot See: Online Fine-Grained Action–Object Segmentation from Body Motion* (Zachary Wilson, Ci-Jyun (Polar) Liang, and Fanru Gao) | Draft (`ieeeconf`) | [`docs/paper_fine/`](docs/paper_fine/) | [`main.pdf`](docs/paper_fine/main.pdf) | Causal skeleton-only MS-TCN reaches 61.1% accuracy / 54.4 F1@50 / 59.3 edit across 46 object-level classes on 10 unseen workers (held-out 4 workers: 62.9% / 54.3 / 58.5 vs. 57.0% / 39.5 / 47.6 baseline); 2 Hz overhead DINOv2 pulse glimpses reach 62.6% accuracy (62.7% object accuracy) with exact camera-off fallback. |
| *Context-Aware Multimodal Action Recognition for Human–Robot Collaboration in Construction* | Anonymous submission (ISARC 2027) | [`docs/paper_isarc2027/`](docs/paper_isarc2027/) | [`ISARC2027.pdf`](docs/paper_isarc2027/ISARC2027.pdf) | Frozen hand-crop DINOv2 lifts trimmed macro-F1 from 0.691 to 0.783 on InHARD and 0.225 to 0.373 on IKEA ASM (0.394 factorized); online correspondence controls reject late within-verb fusion (+0.0067 target macro-F1, beaten by shuffled and wrong-object controls) and confirm 2 Hz pulse injection (61.0% to 62.6% accuracy; -1.21 vs. -13.54 pts on camera outage). |

The fine-grained paper builds with `tectonic main.tex` in [`docs/paper_fine/`](docs/paper_fine/) once IEEE's `ieeeconf.cls` is placed beside `main.tex`. For ISARC 2027, [`docs/paper_isarc2027/make_figs.py`](docs/paper_isarc2027/make_figs.py) regenerates Figs. 5–6; `ISARC.sty`, the bibliography, and co-author figures live in the Overleaf project and are not tracked here.

## Current results

### Continuous-stream object-level segmentation (InHARD, Rounds 7–8)

Forty-six canonical action–object classes plus background at 15 Hz (decisions held to 30 Hz), 3-seed mean ± std over seeds. Source: [`docs/tas_results/README.md`](docs/tas_results/README.md) (Round 7), [`docs/tas_results/round7/heldout_protocol.md`](docs/tas_results/round7/heldout_protocol.md), and [`docs/tas_results/round8/README.md`](docs/tas_results/round8/README.md).

**Skeleton-only recipe: 10-worker 5-fold CV vs. one-shot held-out test (4 final workers)**

| Model | Delay (s) | Split (workers) | Frame acc | Macro-F1 | F1@50 | Edit | Object acc |
|---|---:|---|---:|---:|---:|---:|---:|
| `Flat`, crops (baseline) | 0 | CV (10) | 55.4 ± 0.3 | 50.5 ± 0.3 | 38.9 ± 0.7 | 47.4 ± 0.7 | 54.1 ± 0.5 |
| `Multi-W`, whole recordings | 0 | CV (10) | 58.0 ± 0.5 | 52.5 ± 0.7 | 41.6 ± 0.5 | 49.2 ± 0.2 | 56.4 ± 0.3 |
| `Multi-WD`, delayed targets | 0.53 | CV (10) | 61.0 ± 0.3 | 56.4 ± 0.6 | 48.1 ± 0.8 | 54.5 ± 0.7 | 59.4 ± 0.5 |
| `Multi-WD` + step-graph filter | 1.07 | CV (10) | 61.1 ± 0.3 | 56.3 ± 0.4 | 54.4 ± 1.0 | 59.3 ± 0.9 | 58.8 ± 0.4 |
| `Multi-WD` + order-free filter | 1.07 | CV (10) | 61.0 ± 0.3 | 56.2 ± 0.5 | 54.9 ± 1.0 | 59.4 ± 1.0 | 58.5 ± 0.5 |
| `Multi-WD` 3-seed ensemble + filter | 1.07 | CV (10) | 62.4 | 57.4 | 57.3 | 60.7 | 58.9 |
| `Flat`, crops (baseline) | 0 | Held-out (4) | 57.0 ± 0.4 | 52.9 ± 0.6 | 39.5 ± 0.6 | 47.6 ± 1.1 | 56.2 ± 0.5 |
| `Multi-WD` + step-graph filter | 1.07 | Held-out (4) | 62.9 ± 0.9 | 58.7 ± 1.1 | 54.3 ± 1.8 | 58.5 ± 1.1 | 61.4 ± 1.3 |
| `Multi-WD` 3-seed ensemble + filter | 1.07 | Held-out (4) | 64.5 | 60.0 | 57.1 | 61.7 | 62.0 |

- **What carries the gain:** whole-recording training, 0.53 s target delay, and 0.53 s fixed-lag duration smoothing. Removing step order and operation input from the filter leaves accuracy, F1@50, and edit essentially unchanged (61.0 / 54.9 / 59.4 on CV; 63.0 / 54.6 / 58.9 held-out). On the held-out test, the final system beats the baseline on 4 of 4 workers in frame accuracy, F1@50, and edit.
- **Motion vs. object:** given the true motion primitive (`Multi-W`, no delay), the skeleton-only network names the exact object-level class on 80.3% of action frames on CV (83.3% held-out) versus 42.2% for the most frequent class per primitive. Explicit procedure trackers do not improve on long-history pose. `"Consult sheets"` remains almost undetected (0.05 of its frames).
- **Worker enrolment:** adding one fully annotated session of a new worker (1.07 s final system) lifts frame accuracy from 62.5 ± 0.2 to 66.9 ± 0.2 across the 16 scored CV recordings (+5.1 points across the 9 enrolled workers) and from 61.6 ± 1.0 to 64.5 ± 0.5 on the 6 scored held-out recordings (+5.1 across the 3 enrolled workers; +0.7 on P06 with no session). Step order alone adds little beyond the extra training data.

**External causal backbones and sparse overhead visual glimpses (10-worker CV, 3 seeds; no held-out workers)**

| Configuration (1.07 s delay) | Cam (%) | CPU / GPU (ms) | Frame acc | Macro-F1 | F1@50 | Edit | Object acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Causal GRU + step-graph filter (0.92M) | 0 | 2.7 / 0.4 | 58.3 ± 0.4 | 53.8 ± 0.1 | 53.4 ± 0.8 | 56.7 ± 0.3 | 58.0 ± 0.4 |
| Causal Transformer + step-graph filter (0.66M) | 0 | 510† / 3.6† | 59.7 ± 0.1 | 54.7 ± 0.3 | 52.2 ± 0.3 | 55.7 ± 0.3 | 56.8 ± 0.3 |
| Causal MS-TCN + step-graph filter (1.29M) | 0 | 30.6 / 6.9† | 61.1 ± 0.3 | 56.3 ± 0.4 | 54.4 ± 1.0 | 59.3 ± 0.9 | 58.8 ± 0.4 |
| Skeleton only (`Multi-WD`, order-free filter) | 0 | — | 61.0 ± 0.3 | 56.2 ± 0.5 | 54.9 ± 1.0 | 59.4 ± 1.0 | 58.5 ± 0.5 |
| Trained on shuffled RGB (control) | 100 | — | 60.8 ± 0.2 | 55.7 ± 0.2 | 55.2 ± 0.3 | 58.4 ± 0.4 | 58.8 ± 0.7 |
| Always-on RGB (no modality dropout) | 100 | — | 62.3 ± 0.4 | 58.1 ± 0.5 | 52.8 ± 0.6 | 59.3 ± 0.5 | 61.9 ± 1.0 |
| `Active-Pulse`, camera off (exact fallback) | 0 | — | 61.2 ± 0.4 | 56.5 ± 0.6 | 55.3 ± 0.3 | 59.0 ± 0.2 | 59.8 ± 0.7 |
| `Active-Pulse`, uncertainty PI (0.4 Hz) | 20 | — | 61.8 ± 0.4 | 57.3 ± 0.5 | 55.7 ± 0.1 | 59.3 ± 0.3 | 60.6 ± 0.7 |
| `Active-Pulse`, all live 2 Hz frames | 100 | — | 62.6 ± 0.3 | 58.6 ± 0.5 | 56.3 ± 0.4 | 60.4 ± 0.6 | 62.7 ± 0.9 |
| `Active-Pulse`, test-time shuffled RGB (control) | 100 | — | 59.5 ± 0.7 | 53.9 ± 0.9 | 52.5 ± 0.8 | 56.7 ± 0.4 | 55.8 ± 1.1 |
| `Active-Pulse`, 3-seed ensemble (order-free) | 100 | — | 63.5 | 58.9 | 58.2 | 61.3 | 62.0 |

†Full 5-minute stream time (4,500 frames at 15 Hz); GRU and MS-TCN CPU numbers are exact single-frame streaming steps (MS-TCN ring-buffer equivalence `< 2e-7` max abs diff on CPU; amortized batch rate `0.12 ms/frame`). With the step-graph filter, `Active-Pulse` at 100% scores `62.6 ± 0.4` acc / `58.7 ± 0.6` macro-F1 / `55.8 ± 0.3` F1@50 / `60.4 ± 0.4` edit (`92.2%` op; 3-seed ensemble `63.9%` / `59.7%` / `58.2` / `62.1`). On 5-fold raw means (3 seeds), camera cutout drops always-on RGB by `-13.54` acc (`62.99` to `49.45`) and `-25.15` macro-F1 (`58.76` to `33.61`), versus `-1.21` acc (`63.77` to `62.57`) and `-2.02` macro-F1 (`59.96` to `57.95`) for `Active-Pulse` with bit-exact camera-off fallback. At 20% camera rate on `Active-Pulse`, PI uncertainty triggering beats uniform polling (`61.4 ± 0.4` / `56.9 ± 0.5`) on 8/10 workers in accuracy and 9/10 in macro-F1, while random querying (`61.7%` / `57.1%`) is close behind.

### Continuous-stream 13-class meta-actions and online late fusion

- **13-class causal TAS (Rounds 1–6):** on the one-shot `P02`/`P05`/`P06`/`P07` evaluation, the `all12` 3-seed ensemble + frozen CUSUM decoder scores `0.611` frame accuracy, `0.505` frame macro-F1, `0.486` F1@50, `58.9` edit, `0.498` target macro-F1, and `0.376` background FP rate ([`docs/tas_results/README.md`](docs/tas_results/README.md)). The earlier one-shot `P15`/`P16` confirmation (Step 2e, single models + `margin_or_persistence`) failed promotion (9 of 11 checks passed; edit `-4.25`, class 3 `-0.019`). InHARD-DT co-training and pretraining did not help; Round 5 causal running normalisation + partial hand rotation reached `0.648` acc / `0.514` macro-F1 / `62.6` edit on the 10 dev workers (unconfirmed on fresh subjects).
- **Online late fusion (ISARC 2027, 0.5 s updates, `P13`/`P14`):** verb-mass-preserving late fusion raises seed-0 target macro-F1 from `0.5418` to `0.5485` (`+0.0067`), but within-recording shuffle (`0.5531 ± 0.0027`, `+0.0112`) and wrong-object substitution (`0.5508`, `+0.0090`) both score higher, rejecting the gain ([`docs/paper_isarc2027/main.tex`](docs/paper_isarc2027/main.tex)). Across three backbone seeds, decoded mean target macro-F1 is `0.5155` (skeleton) vs. `0.5123` (fusion).

### Trimmed-clip recognition (InHARD and IKEA ASM)

Three-seed mean ± population std from [`docs/paper/tables.md`](docs/paper/tables.md) and [`docs/paper/results_manifest.json`](docs/paper/results_manifest.json):

| Dataset | Model | Top-1 (%) | Macro-F1 | Same-verb conf. (%) | Cross-verb err. (%) |
|---|---|---:|---:|---:|---:|
| InHARD (cross-subject) | ST-GCN baseline | 76.6 ± 1.5 | 0.691 ± 0.018 | 6.7 ± 0.7 | 6.6 ± 1.5 |
| InHARD (cross-subject) | + DINOv2 fusion | 83.3 ± 0.1 | 0.783 ± 0.011 | 4.4 ± 0.7 | 7.7 ± 0.9 |
| InHARD (cross-subject) | + factorized head | 83.1 ± 1.0 | 0.786 ± 0.025 | 5.1 ± 0.7 | 7.7 ± 1.5 |
| IKEA ASM (cross-env) | ST-GCN baseline | 50.9 ± 2.4 | 0.225 ± 0.038 | 19.0 ± 1.9 | 16.0 ± 1.2 |
| IKEA ASM (cross-env) | + shuffled-RGB control | 52.4 ± 1.9 | 0.245 ± 0.004 | 21.1 ± 3.0 | 13.7 ± 1.8 |
| IKEA ASM (cross-env) | + DINOv2 fusion | 63.0 ± 2.0 | 0.373 ± 0.007 | 7.2 ± 0.6 | 19.5 ± 2.2 |
| IKEA ASM (cross-env) | + factorized head | 66.9 ± 1.4 | 0.394 ± 0.014 | 8.3 ± 0.8 | 14.8 ± 0.6 |

Shuffled-RGB controls confirm that trimmed gains require aligned hand appearance. On IKEA ASM, the factorized verb/object head removes concatenation's cross-verb error increase (19.5% to 14.8%, McNemar `p = 3.1e-5`).

## Data and protocol

- **[InHARD](https://github.com/vhavard/InHARD)** (Dallel et al., IEEE ICHMS 2020): industrial assembly with a UR10 cobot; 16 subjects, 38 recordings, ~4,800 action segments, Perception Neuron mocap (~120 Hz, 59-joint BVH; 21 body joints used for the baseline and TAS pipeline). Source annotations in `InHARD.csv` provide 13 meta-actions and 102 operation-qualified fine labels (canonicalized into 46 object-level classes and operations `OP010`–`OP070` in Rounds 7–8; the often-quoted count of 74 low-level actions does not match this schema). The ~50 GB RGB archive is not stored in the repository; Zenodo record `4003541` is login-restricted, so 10 development recordings lacking raw BVH were reconstructed from 60-frame windows ([`window_reconstruction_check.json`](docs/tas_results/window_reconstruction_check.json), max abs error `3e-5`).
- **IKEA ASM** (Ben-Shabat et al., WACV 2021): furniture assembly benchmark used for trimmed-clip cross-environment evaluation (1,832 validation clips; pose wrists localize hand crops).

**Frozen subject roles and protected-data rules** ([`src/har/protocol.py`](src/har/protocol.py)):

| Role | Subjects | Recordings | Opening status |
|---|---|---:|---|
| Fit | `P01`, `P03`, `P04`, `P08`–`P12` | 22 | Development training (combined with Calibration as the 10-worker, 25-recording, 2.81 h 5-fold CV set). |
| Calibration | `P13`, `P14` | 3 | Development evaluation and `calib` CV fold. |
| Selection | `P15`, `P16` | 4 | **13-class TAS:** opened once in Step 2e ([`selection_freeze.json`](docs/tas_results/selection_freeze.json), failed promotion; re-decoded post-hoc in Round 4). **46-class object-level (Rounds 7–8) and ISARC 2027 online:** **unopened** (never trained on or scored). |
| Protected final | `P02`, `P05`, `P06`, `P07` | 9 | **Phases 15–31:** unopened ([`phase29_results_manifest.json`](docs/phase29_results_manifest.json)). **13-class TAS:** opened once on 2026-12-05 ([`final_freeze.json`](docs/tas_results/final_freeze.json)), plus a second look on 2026-12-05 ([`hand_check_freeze.json`](docs/tas_results/hand_check_freeze.json)) over the 4 final BVH recordings (`P02_R02`, `P05_R03`, `P07_R01`, `P07_R02`). **46-class object-level:** opened once on 2026-12-08 ([`heldout_protocol.md`](docs/tas_results/round7/heldout_protocol.md)) for Round 7 skeleton-only models; **unused in Round 8 and ISARC 2027 online**. |

No unopened split remains for the 13-class meta-action task. For the 46-class object-level task, `P15` and `P16` are the only unopened subjects remaining and must not be read outside a registered protocol.

## Repository layout

- [`src/har/`](src/har/): preprocessing, ST-GCN and causal models, evaluators, frozen subject protocol ([`protocol.py`](src/har/protocol.py)), online decoders, reporting, and evidence contracts.
- [`scripts/`](scripts/): phase experiment and gate scripts, repository checks ([`validate_repository.py`](scripts/validate_repository.py), [`smoke_pipeline.py`](scripts/smoke_pipeline.py)), and causal TAS entry points (`tas_causal.py`, `tas_decode.py`, `tas_selection.py`, `tas_final.py`, `tas_hand_check.py`, `tas_fine.py`, `tas_active.py`, `tas_summary.py`).
- [`docs/tas_results/`](docs/tas_results/): Rounds 1–8 causal TAS metrics, freeze files, Round 7 held-out protocol and scripts (`round7/`), and Round 8 backbone/active-vision tables (`round8/`).
- [`docs/paper_fine/`](docs/paper_fine/) and [`docs/paper_isarc2027/`](docs/paper_isarc2027/): LaTeX sources, figure/table scripts, and compiled PDFs for the two papers.
- [`docs/paper/`](docs/paper/): frozen trimmed-clip manifest ([`results_manifest.json`](docs/paper/results_manifest.json)) and generated tables ([`tables.md`](docs/paper/tables.md)).
- [`tests/`](tests/): unit tests for protocol invariants, causal evaluators, decoders, and portable manifests.
- `data/`, `outputs/`: git-ignored local datasets, caches, checkpoints, and large artifacts.

Planning notes and most working Markdown/HTML write-ups are kept locally and ignored by git; only documents bound into evidence manifests or the checks below stay tracked.

## Setup, reproduction, and checks

Use Python 3.13 and the pinned direct dependencies in [`requirements.txt`](requirements.txt):

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
PYTHONPATH=src:scripts .venv/bin/python scripts/validate_repository.py
PYTHONPATH=src:scripts .venv/bin/python scripts/smoke_pipeline.py
```

[`scripts/validate_repository.py`](scripts/validate_repository.py) checks [`docs/experiment_index.json`](docs/experiment_index.json), recomputes the Phase 15–38 portable manifest decisions, and validates [`docs/paper/results_manifest.json`](docs/paper/results_manifest.json). [`scripts/smoke_pipeline.py`](scripts/smoke_pipeline.py) exercises the prepare, train, evaluate, receipt, path-confinement, and hash-validation contracts on synthetic CPU data.

**Trimmed-clip core pipeline** (run with `PYTHONPATH=src` and `.venv`):

| Stage | Command | Output |
|---|---|---|
| Preprocess | `python -m har.prepare_data --data-root data/InHARD` | `data/processed/{train,val}.npz` `(N, 3, 120, 21)` |
| Train | `python -m har.train --out outputs/run1 --epochs 60` | `outputs/run1/best.pt`, `history.json` |
| Evaluate | `python -m har.evaluate --run outputs/run1` | `outputs/run1/figures/*`, `report.json` |

**Causal TAS development commands** (development folds only, `PYTHONPATH=src`):

```sh
# 13-class causal TAS cache, audit, 5-fold CV, and decoding
.venv/bin/python scripts/tas_causal.py prepare
.venv/bin/python scripts/tas_causal.py cv --holdout-calib --out outputs/tas/dev_s0 --seed 0
.venv/bin/python scripts/tas_decode.py --runs outputs/tas/dev_s0

# 46-class object-level segmentation (Round 7 CV; see docs/tas_results/round7/run_matrix.sh)
.venv/bin/python scripts/tas_fine.py cv --out outputs/tas/r7_mhfulldelay8_s0 \
  --holdout-calib --heads coarse,fine,op --crop 0 --batch 4 --delay 8 --seed 0
.venv/bin/python scripts/tas_fine.py decode --runs outputs/tas/r7_mhfulldelay8_s0 \
  --decoder graph --pows fine=1,op=1 --obs-pow 0.3 --lag 8

# External causal backbones, active-vision glimpses, and streaming latency (Round 8)
.venv/bin/python scripts/tas_active.py cv --help
.venv/bin/python scripts/tas_active.py eval-active --help
.venv/bin/python scripts/tas_active.py bench --help
```

## Earlier phases

Before the December 2026 frame-level TAS rebuild, Phases 15–38 and the November–December 2026 causal screens established the Phase 16 streaming reference (`0.3601` F1@50, `0.3398` macro-F1, `53.55` edit across three seeds; `0.6197` frame acc / `0.4332` macro-F1 / `65.219` edit / `0.4912` F1@50 on the selection reference), froze the structured-label contract, and closed several negative branches without opening protected final data. Full command logs and metrics are indexed in [`docs/experiment_index.json`](docs/experiment_index.json).

| Evidence | Status | Source of truth |
|---|---|---|
| Trimmed paper results | frozen | [`docs/paper/results_manifest.json`](docs/paper/results_manifest.json) |
| Phase 15 streaming baseline and background training | complete | [`docs/phase15_results.md`](docs/phase15_results.md) |
| Phase 16 causal temporal segmentation | complete; temporal family promoted | [`docs/phase16_results_manifest.json`](docs/phase16_results_manifest.json) |
| Accuracy-recovery architecture campaign | complete negative result | local planning notes (not tracked) |
| Phase 21 localized RGB | complete negative result | [`docs/phase21_results_manifest.json`](docs/phase21_results_manifest.json) |
| Phase 24 structured-label contract | complete; contract frozen | [`docs/phase24_results_manifest.json`](docs/phase24_results_manifest.json) |
| Phase 25–28 progress, unified state, object memory, HRC pre-gate | complete diagnostic / negative results | [`docs/phase25_results_manifest.json`](docs/phase25_results_manifest.json) – [`docs/phase28_results_manifest.json`](docs/phase28_results_manifest.json) |
| Phase 29–30 protected-final closeout and evidence hardening | complete; final unopened | [`docs/phase29_results_manifest.json`](docs/phase29_results_manifest.json), [`docs/phase30_results_manifest.json`](docs/phase30_results_manifest.json) |
| Phase 31 boundary-conditioned residual life | complete negative result; stopped at calibration | [`docs/phase31_results_manifest.json`](docs/phase31_results_manifest.json) |
| Phase 38 pre-HPC target-action benchmarks | complete negative result | [`docs/phase38_results_manifest.json`](docs/phase38_results_manifest.json) |
| Actionable-state research roadmap | complete | local planning notes (not tracked) |
