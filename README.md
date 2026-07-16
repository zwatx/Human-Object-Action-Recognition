# HAR — Skeleton Action Recognition for Human–Robot Collaboration

Phase-1 baseline for the summer research project on fine-grained human–object–action
recognition for HRC. Starts from a **basic model (ST-GCN) in a simplified scenario**
(single motion-capture sensor, one human worker, one UR10 cobot) to establish what the
model can do and where the gaps are.

## Dataset

[InHARD](https://github.com/vhavard/InHARD) (Dallel et al., IEEE ICHMS 2020) — industrial
assembly with a UR10 cobot. 16 subjects, 38 recordings, **13 meta-action classes** and 74
fine-grained low-level actions, ~4,800 action segments. Skeleton modality: Perception Neuron
mocap at ~120 Hz, 59-joint BVH.

We use the **official cross-recording split** (`S_train`=26 recs / `S_val`=12 recs) with the
authors' expert/beginner tags. The full ~50 GB RGB archive is not retained.
Phase 15 transiently range-fetches individual recordings, derives versioned
streaming features, and deletes remote video blocks afterward; a few locally
verified recordings may remain for QC.

## Pipeline

| Stage | Command | Output |
|-------|---------|--------|
| Preprocess | `python -m har.prepare_data --data-root data/InHARD` | `data/processed/{train,val}.npz` (N, 3, 120, 21) |
| Train | `python -m har.train --out outputs/run1 --epochs 60` | `outputs/run1/best.pt`, `history.json` |
| Evaluate | `python -m har.evaluate --run outputs/run1` | `outputs/run1/figures/*`, `report.json` |

Run with `PYTHONPATH=src` and the project venv (`.venv`).

### Reproducible setup and checks

The frozen environment uses Python 3.13 and the pinned direct dependencies in
`requirements.txt`:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover \
  -s tests -p 'test_*.py' -v
PYTHONPATH=src:scripts .venv/bin/python scripts/check_paper_results.py
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase15_gate.py
```

Datasets, checkpoints, feature arrays, and video archives are intentionally
not bundled. The paper checker depends only on the exact compact result JSON
files declared in `docs/paper/results_manifest.json`; the Phase 15 gate
checker likewise uses only the nine compact streaming reports in its frozen
comparison.

### Modeling choices
- **21 major body joints** selected from the 59-joint BVH (finger joints dropped for the
  baseline; they can return for the fine-grained phase). See `prepare_data.BODY_JOINTS`.
- Actions segmented from continuous recordings via `InHARD.csv` BVH frame annotations,
  downsampled 120→30 Hz, center-cropped/edge-padded to a 4 s (120-frame) window,
  first-frame root-centered.
- **ST-GCN** (Yan et al., AAAI 2018): spatial graph conv with distance partitioning +
  temporal conv, 10 blocks, learnable edge importance, ~3.1M params. Runs on Apple MPS.

## Gap analysis (Phase 2)
`evaluate.py` produces: training curves, row-normalized confusion matrix, per-class
accuracy/F1, t-SNE of features, expert-vs-beginner accuracy, inference latency (CPU/MPS ×
batch), and an early-recognition curve (accuracy vs. fraction of action observed) that
probes the **response-time** gap for online HRC use.
