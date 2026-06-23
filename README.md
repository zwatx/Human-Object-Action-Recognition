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
authors' expert/beginner tags. Only the `Skeleton/`, `Labels/`, and `InHARD.csv` were kept
(RGB not downloaded — 50 GB).

## Pipeline

| Stage | Command | Output |
|-------|---------|--------|
| Preprocess | `python -m har.prepare_data --data-root data/InHARD` | `data/processed/{train,val}.npz` (N, 3, 120, 21) |
| Train | `python -m har.train --out outputs/run1 --epochs 60` | `outputs/run1/best.pt`, `history.json` |
| Evaluate | `python -m har.evaluate --run outputs/run1` | `outputs/run1/figures/*`, `report.json` |

Run with `PYTHONPATH=src` and the project venv (`.venv`).
