# Round 8: External Causal Backbones, Streaming Latency, and Sparse Event-Triggered Visual Glimpses

Three-seed 5-fold cross-validation on the ten InHARD development workers (25 recordings, 46 canonical object-level action classes + background, 15 Hz skeleton features, whole-recording training, 0.53 s target delay + 0.53 s fixed-lag filter = 1.07 s total decision delay). No held-out workers (`P02, P05, P06, P07`) or untouched subjects (`P15, P16`) were used in Round 8.

## 1. Code & Artifacts
- Trainer, causal active-vision evaluator, and latency benchmark: `scripts/tas_active.py`
- LaTeX table generator & verified 3-seed summary: `docs/tas_results/round8/make_r8_tex.py`, `docs/tas_results/round8/logs/r8_verified_log.txt`
- Active-vision figure generator: `docs/tas_results/round8/fig_active.py` -> `docs/paper_fine/fig/active.pdf`
- Paper tables: `docs/paper_fine/auto/tab_backbones.tex` (Table IV) and `docs/paper_fine/auto/tab_active.tex` (Table V)

## 2. External Causal Sequence Backbones & Streaming Latency (Skeleton Only, 3 Seeds)

| Backbone (delay) | Params | CPU / GPU (ms) | Acc. | Macro-F1 | F1@50 | Edit | Object | Op Acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal GRU (0.53 s, raw) | 0.92M | 2.7 / 0.4 | 58.3 ± 0.4 | 54.1 ± 0.1 | 48.8 ± 0.8 | 53.7 ± 0.3 | 58.6 ± 0.4 | 82.1 ± 1.1 |
| + step-graph filter (1.07 s) | 0.92M | 2.7 / 0.4 | 58.3 ± 0.4 | 53.8 ± 0.1 | 53.4 ± 0.8 | 56.7 ± 0.3 | 58.0 ± 0.4 | 82.3 ± 1.1 |
| Causal Transformer (0.53 s, raw) | 0.66M | 510† / 3.6† | 59.3 ± 0.2 | 54.5 ± 0.3 | 39.2 ± 0.4 | 45.0 ± 0.3 | 57.6 ± 0.2 | 86.3 ± 0.1 |
| + step-graph filter (1.07 s) | 0.66M | 510† / 3.6† | 59.7 ± 0.1 | 54.7 ± 0.3 | 52.2 ± 0.3 | 55.7 ± 0.3 | 56.8 ± 0.3 | 87.3 ± 0.1 |
| Causal MS-TCN (`Multi-WD`, 0.53 s, raw) | 1.29M | 30.6 / 6.9† | 61.0 ± 0.3 | 56.4 ± 0.6 | 48.1 ± 0.8 | 54.5 ± 0.7 | 59.4 ± 0.5 | 88.6 ± 0.6 |
| **Causal MS-TCN + filter (1.07 s)** | **1.29M** | **30.6 / 6.9†** | **61.1 ± 0.3** | **56.3 ± 0.4** | **54.4 ± 1.0** | **59.3 ± 0.9** | **58.8 ± 0.4** | **88.7 ± 0.6** |

†Full 5-minute sequence time (4,500 frames at 15 Hz); GRU and MS-TCN CPU numbers are exact single-frame streaming steps (MS-TCN ring-buffer equivalence verified `< 2e-7` max abs diff against batch inference on CPU; amortized batch rate `0.12 ms/frame`).
- Per-worker wins (filtered, 10 unseen workers): MS-TCN beats GRU on **8/10** in accuracy (`+1.90`), **6/10** in F1@50 (`+0.61`), and **8/10** in edit (`+2.64`); MS-TCN beats Transformer on **8/10** in accuracy (`+1.21`), **7/10** in F1@50 (`+2.61`), and **10/10** in edit (`+3.63`).

## 3. Sparse Event-Triggered Visual Glimpses (2 Hz Live DINOv2-Base, 3 Seeds, 1.07 s Order-Free Filter)

| Model / query policy | Cam (%) | Acc. | Macro-F1 | F1@50 | Edit | Object |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Skeleton only (`Multi-WD`) | 0 | 61.0 ± 0.3 | 56.2 ± 0.5 | 54.9 ± 1.0 | 59.4 ± 1.0 | 58.5 ± 0.5 |
| Trained on shuffled RGB (control) | 100 | 60.8 ± 0.2 | 55.7 ± 0.2 | 55.2 ± 0.3 | 58.4 ± 0.4 | 58.8 ± 0.7 |
| Always-on RGB (no modality dropout) | 100 | 62.3 ± 0.4 | 58.1 ± 0.5 | 52.8 ± 0.6 | 59.3 ± 0.5 | 61.9 ± 1.0 |
| `Active-Decay`, cam off (exact fallback) | 0 | 60.8 ± 0.1 | 55.6 ± 0.1 | 54.7 ± 0.2 | 58.5 ± 0.4 | 58.8 ± 0.6 |
| `Active-Decay`, uniform (0.4 Hz) | 20 | 61.6 ± 0.2 | 56.8 ± 0.2 | 55.7 ± 0.5 | 59.7 ± 0.6 | 60.4 ± 0.7 |
| `Active-Decay`, uncertainty PI (0.4 Hz) | 20 | 61.7 ± 0.0 | 56.8 ± 0.1 | 55.6 ± 0.3 | 59.6 ± 0.6 | 60.4 ± 0.6 |
| `Active-Decay`, all live frames (2 Hz) | 100 | 62.1 ± 0.1 | 57.5 ± 0.1 | 56.0 ± 0.5 | 60.1 ± 0.3 | 61.1 ± 0.6 |
| `Active-Pulse`, cam off (exact fallback) | 0 | 61.2 ± 0.4 | 56.5 ± 0.6 | 55.3 ± 0.3 | 59.0 ± 0.2 | 59.8 ± 0.7 |
| `Active-Pulse`, uniform (0.4 Hz) | 20 | 61.4 ± 0.4 | 56.9 ± 0.5 | 55.4 ± 0.6 | 59.4 ± 0.2 | 60.4 ± 0.8 |
| `Active-Pulse`, uncertainty PI (0.4 Hz) | 20 | 61.8 ± 0.4 | 57.3 ± 0.5 | 55.7 ± 0.1 | 59.3 ± 0.3 | 60.6 ± 0.7 |
| **`Active-Pulse`, all live frames (2 Hz)** | **100** | **62.6 ± 0.3** | **58.6 ± 0.5** | **56.3 ± 0.4** | **60.4 ± 0.6** | **62.7 ± 0.9** |
| `Active-Pulse`, test-time shuffled RGB | 100 | 59.5 ± 0.7 | 53.9 ± 0.9 | 52.5 ± 0.8 | 56.7 ± 0.4 | 55.8 ± 1.1 |
| `Active-Pulse`, 3-seed ensemble | 100 | 63.5 | 58.9 | 58.2 | 61.3 | 62.0 |

*(With the step-graph filter, `Active-Pulse` 100% scores `62.6 ± 0.4` acc / `58.7 ± 0.6` mF1 / `55.8 ± 0.3` F1@50 / `60.4 ± 0.4` edit / `92.2%` op, ahead of Round 7 `Multi-WD + filter` on 10/10 workers in accuracy, 9/10 in macro-F1, and 8/10 in F1@50; its 3-seed step-graph ensemble reaches `63.9%` acc / `59.7%` mF1 / `58.2` F1@50 / `62.1` edit.)*

## 4. Camera-Off Robustness & Key Controls
- **Camera-off collapse (5-fold raw mean, 3 seeds):** Always-on RGB drops **-13.54** acc (`62.99 → 49.45`) and **-25.15** mF1 (`58.76 → 33.61`) when camera cuts out; `Active-Pulse` drops **-1.21** acc (`63.77 → 62.57`) and **-2.02** mF1 (`59.96 → 57.95`) with bit-exact camera-off fallback (`torch.equal` verified).
- **Null/modest findings stated openly:** Causal running RGB standardization (`62.1%`) matches static training-fold standardization (`62.0%`). At 20% camera rate on `Active-Pulse`, PI uncertainty triggering beats `uniform` on 8/10 workers in acc and 9/10 in mF1, while `random` (`61.7%` / `57.1%`) is close behind (6/10 workers); on `Active-Decay`, `uniform` (`61.6%`) and PI uncertainty (`61.7%`) are nearly tied. `"Consult sheets"` remains hard (`3.5 → 6.4` F1).
