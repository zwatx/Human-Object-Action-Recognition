# Phase 1 Gap Analysis — ST-GCN Baseline on InHARD

**Setup:** ST-GCN (3.1M params), 21 body joints, 30 Hz, 4 s windows, 13 meta-action
classes, official InHARD cross-recording split (3,302 train / 1,501 val clips).
Trained 60 epochs on Apple M3 Max (MPS), ~22 s/epoch. Run: `outputs/run1/`.

**Headline result: 82.7% val accuracy, macro-F1 0.711.**
(Reference point: the InHARD paper's RNN baselines report ~85% on segmented meta-actions.)

## Gap 1 — Object confusion, not motion confusion (the dominant failure mode)

The confusion matrix shows errors are concentrated *within* motion types and *across*
object identities:

| True class | Predicted as | Rate |
|---|---|---|
| Take subsystem (n=12) | Take component | **67%** |
| Take measuring rod (n=23) | Take component | **48%** |
| Consult sheets (n=51) | Put down component / Assemble | 31% / 22% |
| Put down measuring rod (n=22) | Put down component | 18% |

The skeleton modality carries almost no information about *which object* the hand is on —
"take X" looks kinematically identical for different X. This is precisely the coarse-label
insufficiency identified in the research proposal: fixing it requires **object-aware
recognition** (RGB hand-object features or object detections fused with the skeleton
stream), not a bigger skeleton model.

Class imbalance amplifies the problem (423 "Assemble system" vs. 12 "Take subsystem" in
val), which is why macro-F1 (0.711) sits 11 points below accuracy. Mitigations to test:
class-balanced sampling/loss first; it will help but cannot resolve the object ambiguity.
