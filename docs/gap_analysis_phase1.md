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

## Gap 2 — Early recognition, not compute latency

- **Compute latency is a non-issue:** 3.3 ms/clip on MPS (19 ms on CPU) for a 4 s window —
  two orders of magnitude below any HRC control-loop requirement.
- **Observation delay is the real response-time gap:** accuracy is only 41% with 10% of an
  action observed, 57% at 20%, and doesn't cross 80% until ~60% of the action has elapsed.
  For a ~3 s action, the robot waits ~1.8 s before the label is trustworthy.

For proactive assistance ("hand over the screwdriver as the reach begins"), the model needs
explicit early/anticipatory training (e.g., prefix-sampling augmentation, anticipation
losses) and streaming evaluation on the continuous (unsegmented) recordings — the current
number comes from a prefix-masking simulation on segmented clips.

## Gap 3 — Scenario-specific weaknesses

- **Expert vs. beginner subjects: 84.2% vs. 82.0%.** Small, reassuring gap — subject
  style is not the main problem (though val has only 4 expert recordings).
- **Sheet-interaction actions** (Consult sheets 33%, and its confusion with desk actions)
  fail because the discriminating signal (gaze/paper) is invisible to the skeleton.
- t-SNE confirms all of the above: motion families form clean clusters; the confused
  classes overlap inside the "take/put down" clusters.

## What the baseline is already good at

Motion-family discrimination is essentially solved: Picking left 91%, Assemble system 95%,
Put down subsystem 92%, screwdriver actions ~74–79% with most residual error going to
adjacent desk actions.

## Recommended next steps (Phase 3 candidates, in order of expected value)

1. **Class-balanced training** (reweighting / balanced sampler) — cheap; isolates how much
   of Gap 1 is imbalance vs. true object ambiguity.
2. **Object-aware fusion** — add RGB hand-crop or object-detection features to the skeleton
   stream. Directly targets the dominant failure mode and is the bridge to the proposal's
   fine-grained human–object–action recognition. (Requires re-downloading RGB for the
   needed recordings; disk is the constraint — consider per-recording streaming or an
   external drive.)
3. **Online/streaming evaluation** on continuous recordings (sliding window over the
   `Online/` BVH with the anvil timeline) to measure true detection latency, plus
   prefix-augmented training for early recognition.
4. **Fine-grained head**: predict the 74 low-level action classes (already in
   `InHARD.csv`) to quantify how far skeleton-only can go on fine-grained labels.
5. Skeleton-transformer comparison (e.g., SkateFormer) once the data pipeline gaps are
   addressed — model class is unlikely to fix Gaps 1–2 by itself.

## Figures

All in `outputs/run1/figures/`: `training_curves.png`, `confusion_matrix.png`,
`per_class_metrics.png`, `tsne_features.png`, `expert_vs_beginner.png`, `latency.png`,
`online_delay.png`. Raw numbers in `outputs/run1/report.json`.
