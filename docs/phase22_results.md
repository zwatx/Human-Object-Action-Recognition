# Phase 22 — Adaptive update cadence

Phase 22 tested one causal two-rate scheduler around the frozen Phase 16
encoder and matched-control temporal head. The model runs at stride 15 by
default, enters a 30-frame stride-5 burst after high boundary probability,
high class uncertainty, or a recent predicted-label change, and uses a
120-frame cooldown plus a hard per-recording budget. Boundary and uncertainty
thresholds are the 95th percentiles on the P13/P14 calibration subjects. P15
and P16 were claimed once for the registered comparison; P02/P05/P06/P07 were
not opened.

This is a conditional development result, not an unseen end-to-end estimate:
the frozen historical endpoint encoder and matched-control temporal head had
already used P15/P16 for checkpoint selection. The one-shot claim governs the
new scheduler comparison and prevents post-result cadence tuning; only the
still-closed final subjects could support a later unbiased estimate.

## Three-seed result

| metric | fixed 15 mean | adaptive mean | delta / ratio | gate | result |
|---|---:|---:|---:|---:|---|
| F1@50 | 0.7098 | 0.7180 | +0.0082 | >= +0.010 | fail |
| frame macro-F1 | 0.6882 | 0.7180 | +0.0297 | >= +0.005 | pass |
| edit | 84.8065 | 82.6822 | -2.1243 | >= -1.0 | fail |
| median onset latency | 0.9000 s | 0.6778 s | 0.2222 s faster | >= 0.15 s faster | pass |
| sub-one-second recall | 0.1631 | 0.3333 | +0.1702 | >= +0.05 | pass |
| updates | 3,357/seed | 4,503 mean | 1.3413x | <= 1.5x | pass |

The fixed stride-5 compute ceiling reached 0.7517 F1@50, 0.7782 macro-F1,
0.3444 s median latency, and 0.7163 sub-one-second recall, but its mean edit
fell to 75.7780 and it used about three times the stride-15 updates. This
confirms that denser evidence helps short actions and latency while also
creating extra segment fragmentation.

## Decision

Stop the adaptive-cadence branch. Four of six registered gates pass, but the
candidate misses the F1@50 gain by 0.0018 and exceeds the allowed edit loss by
1.1243 points. The result does not justify promotion or threshold tuning after
selection. Phase 16 remains the settled temporal family and age-boundary
reference.

Reproduce the compact decision with:

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/check_phase22_gate.py
```
