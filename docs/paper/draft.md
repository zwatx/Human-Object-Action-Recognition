# Frozen Hand-Region Embeddings Reduce Object Confusion in Skeleton-Based Assembly Action Recognition

*Draft v3 — 2026-07-10. Confirmatory table numbers are generated into
[tables.md](tables.md) by `scripts/make_paper_tables.py`; do not edit them
here without regenerating there. v3 preserves the Phase 6/7 confirmatory
mechanism sequence, labels later recipe/encoder improvements as
validation-selected, and records the completed contract-v3 streaming stress
test.*

## Abstract

Skeleton-based action recognition dominates human–robot collaboration (HRC)
research because pose is compact, fast, and privacy-preserving — but a
skeleton cannot see objects. In assembly tasks, where many actions are the
same motion applied to different parts ("pick up leg" vs "pick up shelf"),
this produces a characteristic failure we call *same-verb object
confusion*. We show that a remarkably cheap addition — a frozen DINOv2
embedding of a square crop around the hands, late-fused into an ST-GCN
through a BatchNorm and two linear layers — more than halves this confusion
under plain concat fusion, the ablation that isolates the cue: 19.0 → 7.2%
on IKEA ASM (n=1,224 pooled test clips, McNemar p ≈ 7e-15 on the per-clip
confusion event) and 6.7 → 4.4% cross-subject on InHARD (directionally
consistent, but underpowered for the event-level test at n=527). The method uses no object detector, no box or
mask supervision, no camera calibration, and no RGB fine-tuning; hand
localization is the only dataset-specific component. A parameter-matched
control trained on shuffled-segment embeddings retains none of the
confusion reduction (p = 0.76 vs baseline), isolating that effect to the
visual object cue itself. The cue names the part, not the verb: naive concat
fusion leaks part evidence across verb boundaries (cross-verb errors
16.0 → 19.5% on IKEA ASM). Factorizing the classifier over verb families —
one sentence of architecture, no new supervision — closes the leak (14.8%,
indistinguishable from baseline) and lifts top-1 to 66.9% (+3.9 over concat
fusion), at the cost of one point of same-verb confusion (7.2 → 8.3%,
still less than half the baseline's); on
InHARD the factorized head transfers at parity. We characterize where the
cue fails — fastening actions whose part is occluded by the hands, and
verb-direction ambiguity that pose must still resolve — and argue this
frozen-encoder point on the supervision–accuracy curve is the right default
for HRC perception stacks.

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
   (directionally consistent; underpowered at the event level) under the
   cue-isolating concat ablation, and −56% / −24% under the final
   verb-protected model — with zero object supervision and the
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
4. **A verb-protected head that keeps the gain without the leak.**
   Factorizing the classifier over verb families —
   log p(family | x) + log p(object | family, x), families being the same
   verb groups the metric already defines — restores cross-verb errors to
   baseline level on IKEA ASM (19.5 → 14.8%, p = 3.1e-5 vs concat fusion)
   while adding +3.9 mean top-1 (66.9 ± 1.4, above concat fusion on every
   seed). On InHARD, where
   concat fusion's cross-verb leak was small to begin with, the factorized
   head transfers at parity (83.1 ± 1.0 vs 83.3 ± 0.1) — it costs nothing
   where there is no leak to close.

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
masks; our +12.4 mAcc with concat fusion (+13.5 with the factorized head;
Table 1) sits between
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
- **Verb-protected classifier (final model).** The concat variant above
  isolates the cue for the controls in §5, but it lets part evidence buy
  logit mass across verb boundaries (§6). The final model replaces the
  single linear classifier with a factorized one: a family head over verb
  families (the same verb groups the evaluation metric defines, ungrouped
  classes as singletons) and an object head conditioned on the family;
  the class log-probability is
  log p(family | x) + log p(object | family, x). The protection is soft —
  both heads see the fused feature — and the change is one classifier
  layer; training, losses, and everything upstream are untouched.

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

We report McNemar tests on seed-0 pairs (Table 3): exact-label
correctness on pooled clips, the same-verb-confusion *event* itself, and —
for the factorized-head comparisons — the *cross-verb event* (prediction
landing in another verb family; predictions into ungrouped classes count as
the remainder, not as cross-verb), which is the test behind the restoration
claims in §5. The tests answer different questions; only the confusion
event tests the headline claim directly. All aggregate numbers are mean ± population std over 3
seeds; A-vs-B claims require McNemar, per the small-n discipline
pre-registered in Phase 0.

## 5. Results

Table 1 (generated — [tables.md](tables.md)) is the main result. Note that
Table 3's rates differ slightly from Table 1's: McNemar is a paired test on
the seed-0 run pair only (e.g. IKEA baseline confusion is 16.4% at seed 0
vs 19.0 ± 1.9 over three seeds), while Table 1 averages seeds.

**IKEA ASM (statistical proof).** Same-verb object confusion 19.0 ± 1.9 →
7.2 ± 0.6%; the per-clip confusion-event McNemar has 156 clips leaving
confusion vs 47 entering (p = 7.4e-15). Top-1 rises 50.9 → 63.0, mAcc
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

**Verb-protected fusion (final model).** The concat results above isolate
the cue; the factorized head deploys it. On IKEA ASM it reverses fusion's
cross-verb regression — 19.5 → 14.8 ± 0.6%, statistically indistinguishable
from the baseline's 16.0 (p = 0.80) and decisively below concat fusion
(p = 3.1e-5 on the cross-verb event) — while raising top-1 to 66.9 ± 1.4
(above concat fusion on every seed; overall McNemar p = 0.013) and pooled
verb recall to 76.3. The trade is honest: same-verb confusion gives back
one point (7.2 → 8.3 ± 0.8), unchanged on the seed-0 paired event test
(p = 1.0) but missing our pre-registered ≤ 8.0% target (3-seed mean
8.25%) — we report the miss rather than adding seeds to chase it. The
shuffled-segment control re-run under the factorized head still fails to
reproduce the confusion reduction (20.9 ± 2.0%, *worse* than baseline;
Table 1), so the family bottleneck does not manufacture the gain; §6
traces the mechanism at the transition level.

On InHARD — where concat fusion's cross-verb rise was small (6.6 → 7.7%) —
the factorized head transfers at parity under a pre-registered replication:
top-1 83.1 ± 1.0 (seed-0 vs fusion p = 0.61), confusion 5.1 ± 0.7, and
cross-verb unchanged at 7.7 ± 1.5, missing the pre-registered restoration
target. The verb-boundary repair is an IKEA-specific effect, present where
the leak it closes exists. A small bonus: against the baseline, InHARD's
event-level confusion test — underpowered for concat fusion (p = 0.099) —
reaches significance under the factorized head (9 entering vs 23 leaving,
p = 0.020), though the powered claims remain IKEA's.

**Validation-selected strong configuration.** Subsequent bounded recipe work
is reported separately from the confirmatory mechanism sequence above. On
IKEA ASM, adding joint+bone+velocity streams and then swapping the frozen
object encoder to DINOv3 reaches 80.79 ± 0.51% top-1; InHARD remains the
Phase 7 factorized DINOv2 result at 83.1 ± 1.0%. These rows were selected
through later registered sweeps and therefore provide system context, not
additional evidence for the causal claims in Tables 1–3.

## 6. Failure analysis

**The cue names the part, not the verb (pre-registered caveat, diagnosed).**
Cross-verb errors rise 16.0 → 19.5% on IKEA ASM (Table 1). A per-family
transition analysis (`scripts/verb_transitions.py`) locates the increase
precisely: it is not primarily direction swaps (pick up ↔ lay down
contributes ~0.7 pooled points) but part evidence leaking into the *align*
family, whose classes name the same parts — pick up → align errors rise
5.1 → 17.3% and attach → align 9.4 → 21.1%. The verb-agnostic cue boosts
every class naming the part in hand, whatever the verb. The same
qualitative pattern appeared with CLIP on InHARD. This diagnosis is what
motivates the factorized head (§3): let the object cue inform the class
only *within* the verb family. Notably, concat fusion also *repairs* part
of the verb boundary (attach clips predicted into ungrouped fastening
classes drop 29.0 → 6.9%), which is why the protection is soft — composed
log-probabilities over a family head, not a hard skeleton-only gate — and
the transition table confirms the bottleneck works as designed
(pick up → align 17.3 → 6.9% under the factorized head). Two residuals
are worth naming: clips forced back into the right family sometimes land
on the wrong object (pick-up same-family confusion 12.3 → 14.0%, net
strongly positive: exact-label 0.605 → 0.744, p = 1.1e-14), and the attach
family is not rescued (0.552 → 0.531, p = 0.76) — no classifier
factorization can supply a part the hands are hiding.

**Attach fails by leaving the family, and the panel shows why.** The attach
family's exact-label accuracy is flat under fusion (0.559 → 0.552, p = 1.0)
— but Table 2 shows its *same-verb* confusion is already near zero under
both fusion models: attach errors are cross-verb (align, spin, insert). Fig. 3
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

The headline task remains trimmed-segment classification. We did complete a
separate continuous-stream stress test with an explicit background class,
shorter windows, and contract-v3 causal live RGB features. Live-trained
fusion improved the three-seed mean over its matched skeleton control from
45.22 → 47.49% frame accuracy and 0.2478 → 0.2787 macro-F1, but F1@50 rose
only 0.1325 → 0.1388. Against the incumbent T1, the corresponding F1@50
gain was smaller still (0.1358 → 0.1388). Macro-F1 cleared its +0.01 gate
against both controls, but the conjunctive F1@50 gate did not; the live
branch was therefore not promoted. These streaming values are separately
verified from nine compact reports by `scripts/check_phase15_gate.py` and
are not part of the confirmatory trimmed tables. Instance-level part identity
remains outside scope (invisible at InHARD's resolution; occluded during
fastening on IKEA ASM). The factorized head's one-point same-verb give-back
on IKEA ASM is unexplained beyond the descriptive transition analysis;
recovering it without reopening the cross-verb leak is an open lever.
Embedding latency (~9 ms/crop on Apple MPS, batched) is not included in the
streaming evaluator's model-only timing. Two datasets with consistent
trimmed effects is the claim; broader generalization is deliberately
unexplored.

## 8. Reproducibility

Every confirmatory table number regenerates from saved artifacts:
`docs/paper/results_manifest.json` declares the source, split, seed set, and
evidence status for every row; `scripts/make_paper_tables.py` validates those
contracts and writes both `tables.md` and `tables.provenance.json`; and
`scripts/check_paper_results.py` rejects stale generated outputs or missing
source evidence. The underlying experiment entry points are `scripts/run_phase4.sh`
(IKEA pipeline end-to-end), `scripts/run_phase5_b1.sh` (shuffled control),
`scripts/run_phase6.sh` (factorized head + its shuffled control, IKEA),
`scripts/run_phase7.sh` (factorized replication, InHARD; gates
pre-registered in-repo before training),
`scripts/make_paper_tables.py` (all tables), `scripts/run_phase3.sh` +
`scripts/run_phase0.sh` (InHARD). Reports carry per-clip predictions
(`val_preds.npz`), so every statistical test is recomputable without
retraining; `scripts/recompute_object_metrics.py --check` verifies metric
provenance. The continuous-stream commands, exact gates, seed-level reports,
and final non-promotion decision are recorded in
`docs/finish_line_experiment_ledger.md`.
`scripts/check_phase15_gate.py` independently recomputes the streaming
seed-0 continuation and final three-seed non-promotion against both the
matched S0 control and incumbent T1 from nine compact stream reports.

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
   (directionally consistent, underpowered at n = 527), both under the
   cue-isolating concat ablation (8.3% / 5.1% under the final
   verb-protected model) — without the amber
   bucket's rise erasing it. Predictions into classes outside every family
   form the small remainder completing the partition.* (The figure itself
   is definition-only, so numbers cannot go stale.)
2. `fig_method.svg` — **Fig. 2 caption:** *Two-stream architecture: pose
   for the verb, a frozen hand-region embedding for the noun. Blue =
   trainable, gray = frozen; the red box lists what is absent by design.
   The classifier is the factorized family/object head of §3 —
   log p(family | x) + log p(object | family, x); the cue-isolating concat
   ablation of §5 replaces it with a single linear layer.* Full-width
   figure.
3. `fig_occlusion_panel.jpg` — **Fig. 3 caption:** *Top: six pick-up clips
   where the baseline confused the object and fusion is correct — the part
   is visible at the hands. Bottom: six attach clips fusion still gets
   wrong — the part being fastened is under the hands, and every residual
   error is another fastening action (align leg screw with table thread,
   spin leg, align side panel holes with front panel dowels, insert drawer
   pin).* Provenance in `outputs/phase5/occlusion_qc_panel.json`.
