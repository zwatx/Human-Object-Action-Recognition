# Frozen Hand-Region Embeddings Reduce Object Confusion in Skeleton-Based Assembly Action Recognition

*Draft v1 — 2026-07-03. Numbers in this draft are generated into
[tables.md](tables.md) by `scripts/make_paper_tables.py`; do not edit them
here without regenerating there.*

## Abstract

Skeleton-based action recognition dominates human–robot collaboration (HRC)
research because pose is compact, fast, and privacy-preserving — but a
skeleton cannot see objects. In assembly tasks, where many actions are the
same motion applied to different parts ("pick up leg" vs "pick up shelf"),
this produces a characteristic failure we call *same-verb object
confusion*. We show that a remarkably cheap addition — a frozen DINOv2
embedding of a square crop around the hands, late-fused into an ST-GCN
through a BatchNorm and two linear layers — more than halves this confusion
on IKEA ASM (19.0 → 7.2%, n=1,224 pooled test clips, McNemar p ≈ 7e-15 on
the per-clip confusion event) and reduces it by a third cross-subject on
InHARD (6.7 → 4.4%; directionally consistent, but underpowered for the
event-level test at n=527). The method uses no object detector, no box or
mask supervision, no camera calibration, and no RGB fine-tuning; hand
localization is the only dataset-specific component. A parameter-matched
control trained on shuffled-segment embeddings retains none of the
confusion reduction (p = 0.76 vs baseline), isolating that effect to the
visual object cue itself. We characterize where the cue fails — fastening actions whose part
is occluded by the hands, and verb-direction ambiguity that pose must still
resolve — and argue this frozen-encoder point on the supervision–accuracy
curve is the right default for HRC perception stacks.

## 1. Introduction

An HRC perception system must know not just *that* the human is reaching,
grasping, or fastening, but *which part* they are handling: "operator picked
up the measuring rod" and "operator picked up a component" trigger different
robot responses. Skeleton models answer the first question well. On IKEA ASM,
the largest residual error category of a well-trained ST-GCN is not verb
confusion but object confusion within a verb: 19.0% of all verb-family test
clips are classified as the *right motion on the wrong part*, exceeding all
cross-verb errors combined (16.0%; Table 1). On InHARD, same-verb confusion
matches the cross-verb total (6.7% vs 6.6%), and whole confusable families
(Take X / Put down X) differ only in the object handled. The information is
simply absent from the input: joint trajectories for picking up a leg and
picking up a shelf are nearly identical.

The obvious fixes import heavy machinery — object detectors trained on the
target furniture, calibrated multi-camera geometry, or end-to-end video
backbones. We take the opposite point on the curve: the object identity is
visible in a generic, training-free signal, the appearance of whatever is
near the hands. Concretely, we mean-pool frozen DINOv2 embeddings of K=8
square hand-region crops per segment and concatenate one linear projection
of that vector with the pooled ST-GCN feature (Fig. 2).
The skeleton carries the verb; the embedding supplies the noun.

Contributions:

1. **A method claim, not a model claim.** Frozen hand-region embeddings,
   late-fused with pose, reduce same-verb object confusion by −62% relative
   on IKEA ASM (the statistically powered result) and −34% on InHARD
   (directionally consistent; underpowered at the event level) — with zero
   object supervision and the
   encoder never fine-tuned. Identical recipe on both datasets; only hand
   localization differs (dark-glove blobs on InHARD's overhead view, pose
   wrists on IKEA ASM).
2. **An evaluation protocol for object confusion.** A pooled per-clip
   outcome partition (correct / same-verb object confusion / cross-verb;
   Fig. 1) that gives the object question statistical
   power (n=1,224) where per-class accuracies (n ≤ 12) have none, plus
   paired McNemar tests on the confusion *event*, not just exact-label
   accuracy.
3. **Controls that isolate the mechanism.** A shuffled-segment fusion
   control (kills the added-capacity explanation), an RGB-only linear probe
   on unseen environments (kills the scene-shortcut explanation), and a
   qualitative occlusion analysis of where the cue cannot work.

## 2. Related work and positioning

**Skeleton-based action recognition.** ST-GCN (Yan et al., 2018) and its
successors define the standard verb-recognition stack for HRC; we
deliberately keep the pose stream vanilla so that all gains are attributable
to the object cue.

**Object cues for assembly recognition.** The closest precedent is Aganian
et al. (2023), who fuse detected object centers into PoseConv3D on IKEA
ASM. Their backbone differs from ours and their skeleton baseline is
stronger, so all comparisons are deltas, not absolutes: they report
≈ +10 mAcc with a trained Mask R-CNN detector and +17–19 with ground-truth
masks; our +12.4 mAcc (Table 1) sits between
their detector and GT-mask numbers while requiring *neither* — no detector,
no boxes, no fine-tuning. The claim is not state of the art; it is the
supervision-free point on the supervision–accuracy curve.

**Frozen foundation features.** DINOv2 (Oquab et al., 2023) features are
strong off-the-shelf descriptors for fine-grained appearance; CLIP (Radford
et al., 2021) features underperformed DINOv2 in our setting (Phase 3:
not significant vs a class-balanced control on the pooled metric, and the
worst cross-verb rate) — consistent with DINOv2's stronger dense/fine-grained
structure. We use DINOv2 throughout.

**Datasets.** InHARD (Dallel et al., 2020): 16 subjects assembling with a
UR10 cobot, 13 meta-action classes, BVH skeletons + RGB; our HRC-domain
demonstration, evaluated on a cross-subject split (the released
cross-recording split leaks 8 of 9 validation subjects into training and
overstates accuracy by ~7 points). IKEA ASM (Ben-Shabat et al., 2021):
31 classes of furniture assembly with an official cross-environment split
and enough confusable-pair test clips (n=1,224) to power the statistics.

## 3. Method

One trimmed segment → two streams (Fig. 2):

- **Pose stream (trainable).** ST-GCN over the segment's skeleton sequence
  (3D BVH joints on InHARD; 2D COCO-17 Keypoint R-CNN pose with confidence
  channel on IKEA ASM), globally pooled to 256-d.
- **Object stream (frozen).** Localize the hands per frame — the only
  dataset-specific step: on InHARD, the operator's black mocap gloves are
  found as dark blobs gated by motion in the overhead view; on IKEA ASM,
  the pose wrists are used directly (99.8% of segments localized). Take
  K=8 square crops spanning the segment, embed each with frozen DINOv2
  ViT-B, mean-pool and re-normalize → 768-d.
- **Fusion (trainable, minimal).** BatchNorm + Linear projects the
  embedding to 256-d; concatenate with the pose feature; one linear layer
  classifies. Two linear layers and a BatchNorm are the entire trainable
  addition.

Nothing else: no detector, no boxes, no camera calibration, no RGB
fine-tuning, no temporal attention over crops (deliberately — see §6).

## 4. Evaluation protocol

Per-class accuracy cannot carry the object-confusion question: the
smallest confusable classes have ≤ 12 test clips, so one flipped clip moves
per-class accuracy by ≥ 8 points. We instead bucket every test clip whose
true label belongs to a *verb family* (same verb, different object — e.g.
the eight "pick up X" classes) by prediction destination: **correct**,
**same-verb object confusion** (right family, wrong object),
**cross-verb error** (prediction lands in another family), and — the
remainder, completing the partition — predictions into classes outside
every family (Fig. 1). Pooling
families gives n=1,224 (IKEA ASM) / 527 (InHARD) and a per-clip binary
event for paired tests.

We report both McNemar tests on seed-0 pairs (Table 3): exact-label
correctness on pooled clips, and the same-verb-confusion *event* itself.
The two answer different questions; only the second tests the headline
claim directly. All aggregate numbers are mean ± population std over 3
seeds; A-vs-B claims require McNemar, per the small-n discipline
pre-registered in Phase 0.

## 5. Results

Table 1 (generated — [tables.md](tables.md)) is the main result. Note that
Table 3's rates differ slightly from Table 1's: McNemar is a paired test on
the seed-0 run pair only (e.g. IKEA baseline confusion is 16.4% at seed 0
vs 19.0 ± 1.9 over three seeds), while Table 1 averages seeds.

**IKEA ASM (statistical proof).** Same-verb object confusion 19.0 ± 1.9 →
7.2 ± 0.6%; the per-clip confusion-event McNemar has 156 clips leaving
confusion vs 47 entering (p = 7.4e-15). Top-1 rises 51.0 → 63.0, mAcc
23.2 → 35.6 (+12.4; the Aganian detector-based precedent gains ~+10 with a
trained detector). Object accuracy given the correct verb reaches
89.7 ± 0.5%.

**InHARD (HRC-domain demonstration).** Identical recipe: confusion
6.7 ± 0.7 → 4.4 ± 0.7% cross-subject, accuracy 76.6 → 83.3%. The pooled
exact-label McNemar is decisive (p = 5.1e-10); the event-level test is
directionally consistent but not significant at n=527 (24 vs 13,
p = 0.099) — InHARD lacks event-level power, which is precisely why the
statistical claim rests on IKEA ASM and InHARD serves as the domain
transfer demonstration.

**Shuffled-RGB control (mechanism isolation).** Retraining the identical
fusion architecture with segment→embedding pairings permuted within each
split leaves the primary metric at baseline (21.1 ± 3.0%; event McNemar vs
baseline p = 0.76) while real fusion beats the control at p = 8.4e-16
(Table 3). The confusion reduction is the object cue, not added capacity.
The control's scope matters: shuffled features do move pooled exact-label
accuracy slightly (48.9 → 52.6%, p = 0.0068) — a real but small
regularization effect that leaves the confusion metric untouched — so we
attribute only the confusion reduction, not every point of accuracy, to
the cue. Two further honest
attributions fall out of the same control: (i) the *align* family's
exact-label gain is reproduced by shuffled features (0.52 → 0.70 vs
baseline, p = 5e-11; real fusion no better than shuffled, p = 0.71) and is
therefore a regularization effect, whereas *pick up*'s gain requires real
crops (0.43 vs 0.61, p = 6e-11); (ii) seed stability (macro-F1 std
0.038 → 0.007) is conferred by *any* frozen high-dimensional input —
shuffled fusion is equally stable (0.004) — so we claim it for the
architecture, not for object information.

**RGB-only probe (shortcut check).** A linear probe on the embeddings alone
reaches 55.5% top-1 on *unseen environments*, with weak verb structure —
consistent with the embedding carrying object identity rather than a
scene/background shortcut (a check, not a proof of absence), and fusion's
89.7% object-acc-given-verb still clearly exceeds the probe's. The
division of labor holds: pose for the verb, appearance for the noun.

## 6. Failure analysis

**The cue names the part, not the verb (pre-registered caveat, diagnosed).**
Cross-verb errors rise 16.0 → 19.5% on IKEA ASM (Table 1). A per-family
transition analysis (`scripts/verb_transitions.py`) locates the increase
precisely: it is not primarily direction swaps (pick up ↔ lay down
contributes ~0.7 pooled points) but part evidence leaking into the *align*
family, whose classes name the same parts — pick up → align errors rise
5.1 → 17.3% and attach → align 9.4 → 21.1%. The verb-agnostic cue boosts
every class naming the part in hand, whatever the verb. The same
qualitative pattern appeared with CLIP on InHARD. The natural next lever
is therefore verb-protected fusion — let the object cue inform the class
only *within* the skeleton-supported verb family — and it is deliberately
*not* built here: it would muddy the attribution that makes the current
claim clean. Notably, fusion also *repairs* part of the verb boundary
(attach clips predicted into ungrouped fastening classes drop 29.0 → 6.9%),
so the protection must be soft, not a hard skeleton-only gate.

**Attach fails by leaving the family, and the panel shows why.** The attach
family's exact-label accuracy is flat under fusion (0.559 → 0.552, p = 1.0)
— but Table 2 shows its *same-verb* confusion is already near zero for both
models: attach errors are cross-verb (align, spin, insert). Fig. 3
makes the mechanism visible: in every sampled
pick-up clip that fusion fixed, the part is plainly exposed at the hands;
in every attach clip fusion still misses, the worker is bent over the part
with hands covering it, and the model's error is another
hands-on-fastener action. This is a curated qualitative pattern consistent
with the family-level statistics, not a quantified claim — but it marks the
plausible boundary of the method: the cue helps where the part is visible
and cannot help where the hands hide it.

**Small classes stay small.** Tiny lay-down classes (n ≤ 8) remain at zero
under every model; we make no per-class claims below the pooled metric's
power, and the per-family table reports means over 3 seeds with n stated.

## 7. Limitations and future work

Trimmed-segment classification only: our earlier streaming evaluation shows
trimmed accuracy does not survive contact with continuous video without an
explicit background class and shorter windows — untrimmed operation is
future work, as is the verb-direction lever above and instance-level part
identity (invisible at InHARD's resolution; occluded during fastening on
IKEA ASM). Embedding latency (~9 ms/crop on Apple MPS, batched) has not yet
been integrated into the streaming harness, though it is far from the
bottleneck. Two datasets with consistent effects is the claim; broader
generalization (other domains, other encoders) is deliberately unexplored.

## 8. Reproducibility

Every number regenerates from saved artifacts: `scripts/run_phase4.sh`
(IKEA pipeline end-to-end), `scripts/run_phase5_b1.sh` (shuffled control),
`scripts/make_paper_tables.py` (all tables), `scripts/run_phase3.sh` +
`scripts/run_phase0.sh` (InHARD). Reports carry per-clip predictions
(`val_preds.npz`), so every statistical test is recomputable without
retraining; `scripts/recompute_object_metrics.py --check` verifies metric
provenance.

## References

- Aganian et al., 2023. *How object information improves skeleton-based
  human action recognition in assembly tasks.* arXiv:2306.05844.
- Ben-Shabat et al., 2021. *The IKEA ASM Dataset.* WACV.
- Dallel et al., 2020. *InHARD — Industrial Human Action Recognition
  Dataset.* IEEE ICHMS.
- Oquab et al., 2023. *DINOv2: Learning Robust Visual Features without
  Supervision.* arXiv:2304.07193.
- Radford et al., 2021. *Learning Transferable Visual Models From Natural
  Language Supervision.* ICML.
- Yan et al., 2018. *Spatial Temporal Graph Convolutional Networks for
  Skeleton-Based Action Recognition.* AAAI.

---

### Figure list

1. `fig_metric.svg` — **Fig. 1 caption:** *The pooled object-confusion
   metric. Every test clip whose true label is in a verb family lands in
   one of three buckets; the paper's claim is the red bucket shrinking —
   19.0 → 7.2% on IKEA ASM (p ≈ 7e-15), 6.7 → 4.4% on InHARD
   (directionally consistent, underpowered at n = 527) — without the amber
   bucket's rise erasing it. Predictions into classes outside every family
   form the small remainder completing the partition.* (The figure itself
   is definition-only, so numbers cannot go stale.)
2. `fig_method.svg` — **Fig. 2 caption:** *Two-stream architecture: pose
   for the verb, a frozen hand-region embedding for the noun. Blue =
   trainable, gray = frozen; the red box lists what is absent by design.*
   Full-width figure.
3. `fig_occlusion_panel.jpg` — **Fig. 3 caption:** *Top: six pick-up clips
   where the baseline confused the object and fusion is correct — the part
   is visible at the hands. Bottom: six attach clips fusion still gets
   wrong — the part being fastened is under the hands, and every residual
   error is another fastening action (align leg screw with table thread,
   spin leg, align side panel holes with front panel dowels, insert drawer
   pin).* Provenance in `outputs/phase5/occlusion_qc_panel.json`.
