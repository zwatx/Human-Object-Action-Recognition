# Evidence-Gated Multimodal Recognition of Fine-Grained Industrial Assembly Actions

**Zachary Wilson**

**Working manuscript — 28 July 2026**

> **Evidence boundary.** This manuscript separates three bodies of work that use
> different protocols: verified historical trimmed-clip experiments and
> current causal development/calibration experiments, including the completed
> true-S3 HPC retrain. The dense-joint appearance screen and true-S3 baseline
> gate are clean negative results. No object-detector improvement or
> protected-final result is claimed.

## Abstract

Fine-grained industrial action recognition must distinguish actions that share
nearly identical body motion but involve different objects, such as taking a
screwdriver and taking a component. Skeleton sequences provide compact and
stable motion evidence, but they omit appearance. Earlier trimmed-clip
experiments in this project showed that frozen hand-region visual embeddings
could reduce same-verb object confusion on InHARD and IKEA ASM. Those results
motivated a stricter causal streaming study in which appearance is localized
from present and past frames, aligned to each skeleton update, admitted through
availability and reliability controls, and forced to reproduce the skeleton
output exactly whenever appearance is missing. Under the current
development-only protocol, the simpler localized-CLS representation
outperformed an ordered grid-and-position representation on the four target
actions (target macro-F1 0.5149 versus 0.4052 on 297 P13/P14 calibration
updates). A subsequent dense-joint plus localized-CLS screen was also negative:
its target macro-F1 delta was +0.0067 for every fusion seed, below the
registered +0.05 threshold, and it did not beat the shuffle and wrong-object
controls, while the exact fallback invariant passed. A separate visibility
review left 15 negative and 4 uncertain cases after context repair, so the
object-detector branch stopped before detector evaluation. The completed
fit-only joint+bone+velocity true-S3 retrain then failed the baseline gate for
all three seeds, including a P14 target macro-F1 regression for every seed, so
its fusion branch remained closed. We present the resulting fail-closed
experimental protocol and analyze why the current model and appearance
evidence are insufficient.
The central contribution is therefore an evidence-gated multimodal evaluation
framework that preserves a strong unimodal baseline and turns unsupported
fusion hypotheses into explicit negative results rather than performance
claims.

**Keywords:** human action recognition; industrial assembly; skeleton action
recognition; multimodal fusion; localized appearance; negative results;
reproducibility

## 1. Introduction

Human–robot collaboration depends on more than recognizing broad movement.
During assembly, a robot may need to distinguish “take screwdriver” from “take
component,” or “put down screwdriver” from “put down component,” even though
the worker’s reach, grasp, and release motions are similar. Skeleton-based
recognition is attractive because joint trajectories are compact, relatively
insensitive to texture and background, and naturally compatible with
spatiotemporal graph models [1]. The same abstraction creates a hard
information limit: a skeleton can describe how the body moved, but it cannot
directly identify the object at the hand.

The project began with a simple hypothesis: pair pose with a localized visual
descriptor near the hands. Historical trimmed-clip experiments supported that
hypothesis. On InHARD and IKEA ASM, frozen DINOv2 hand-region embeddings reduced
same-verb object confusion, and a factorized classifier reduced a cross-verb
leak observed on IKEA ASM. Those experiments are valid within their saved
clip-level protocols, but they do not establish that appearance improves a
causal continuous stream. Trimmed clips provide action boundaries, dense access
to the full segment, and a different sampling problem. A live recognizer must
operate before future frames arrive, survive missing or stale visual evidence,
and avoid using calibration subjects to tune the model.

This manuscript consolidates the project through the present boundary and
reframes its contribution accordingly. The current work does not support a
claim that object detection has been merged with skeleton recognition, and it
does not support a claim that the tested localized-appearance correction
improves the dense-joint baseline. It does support a complete causal screening
path with explicit provenance, controlled negative conditions, subject-role
isolation, and an exact unimodal fallback. That path found two meaningful
negative results: the ordered localized representation lost to a simpler
localized-CLS control, and the later reliability-aware fusion screen failed its
registered gate.

The paper makes four contributions:

1. **A separated evidence account.** We distinguish historical trimmed-clip
   evidence from current causal development/calibration evidence so that a
   result cannot migrate across protocols by wording alone.
2. **A fail-closed multimodal screen.** The current runner compares skeleton
   only, appearance only, ordered fusion, within-recording appearance shuffle,
   wrong-object substitution, and forced missing appearance across three fusion
   seeds.
3. **An exact fallback contract.** When localized appearance is unavailable,
   the fused probability vector and decoded sequence must equal the skeleton
   output exactly, not merely approximately.
4. **Actionable negative evidence.** The failed visibility gate, representation
   probe, fusion screen, and true-S3 baseline gate identify a bounded recovery
   path: shorten the causal window only after a registered label-purity gate,
   run one seed before broader training, and collect new object-contact data
   under a separate six-subject protocol.

## 2. Related Work and Platform Context

### 2.1 Skeleton-based action recognition

ST-GCN represents a skeleton sequence as a spatiotemporal graph whose vertices
are joints and whose edges encode anatomical and temporal relations [1]. This
formulation makes joint motion a natural input for action recognition while
remaining far smaller than raw video. The present project uses ST-GCN-style
encoders as the motion backbone and treats visual appearance as additional
evidence rather than as a replacement for pose.

Multi-stream skeleton models commonly derive complementary representations
from joint coordinates, bones, and motion. In this manuscript, **dense joint**
refers to the clean joint-stream source used by the completed
localized-appearance screen. **True S3** refers to the completed
joint+bone+velocity ST-GCN retrain under the current fit/calibration contract.
An older checkpoint selected under a retired split is used only as the locked
baseline reference, not as a trainable current model.

### 2.2 Appearance and object cues

The IKEA ASM dataset was introduced as a multi-view furniture-assembly resource
with action, object, pose, and segmentation annotations [2]. Prior work has
shown that explicit object information can improve skeleton-based assembly
recognition [3]. Our historical experiments investigated a lower-supervision
point: frozen DINOv2 embeddings from hand-region crops [4], without training an
object detector. CLIP was also evaluated historically as a generic visual
representation [5], but DINOv2 supplied the stronger local descriptor in that
protocol.

The current causal study makes a narrower claim. Localized CLS features are
appearance descriptors; they are not detections, boxes, masks, or object
identities. A separate open-vocabulary detector was considered, but the
precondition for evaluating it was strict object visibility. Because the
visibility review failed, the detector branch stopped before scientific
evaluation. This distinction is important: a localized crop may contain useful
material or part cues even when no detector can reliably name the object, but
such cues must still beat controls before they can support a fusion claim.

### 2.3 Industrial assembly datasets

InHARD contains industrial human actions collected from multiple subjects in a
collaborative robotics setting [6]. It is the current causal-streaming
development platform because its synchronized skeleton and RGB data permit
explicit update-level alignment. IKEA ASM provides a complementary historical
clip-level setting with a larger collection of visually confusable assembly
actions [2]. Results from the two datasets are not pooled, and the current
InHARD protocol does not inherit performance claims from the earlier IKEA ASM
experiments.

## 3. Evidence Layers and Experimental Questions

The project contains three evidence layers.

**Historical trimmed clips.** Saved three-seed experiments classify complete
action clips. Their purpose was to test whether a frozen hand-region embedding
could supply object information missing from pose and whether a factorized
classifier could prevent that evidence from leaking across verb families.

**Current causal development/calibration.** The current protocol constructs an
appearance feature at every skeleton update using only frames available at or
before that update. Model fitting uses the designated fit subjects.
P13 and P14 are calibration-only: they are evaluated after a seed is frozen and
cannot change optimizer state, checkpoint choice, thresholds, or model
selection. Protected-final subjects remain sealed and are not used in this
paper.

**Completed true-S3 experiment.** The HPC job trained a new
joint+bone+velocity ST-GCN on fit data only, performed fit-internal checkpoint
selection, froze each seed, and evaluated once on P13/P14. No seed passed the
baseline gate, so the appearance controls were correctly not run.

These layers answer different questions:

- Can localized appearance reduce object confusion when the action segment is
  already known?
- Does a causal localized representation contain target-action signal beyond a
  simpler CLS control?
- Does reliability-aware fusion improve a fixed dense-joint stream and beat
  causal negative controls?
- If the current skeleton representation is the limiting factor, does a clean
  joint+bone+velocity encoder change the answer without weakening the gates?

## 4. Data and Protocol

### 4.1 Current subject roles

The current InHARD protocol uses eight fit subjects, P13/P14 for calibration
only, and a sealed winner-only set. Four additional subjects remain fully
closed. The distinction is enforced in data manifests and runners rather than
left as an informal convention.

![Figure 1. Current data boundary and experimental flow.](fig_protocol_boundary.svg)

*Figure 1. The current development contract. Fitting and checkpoint selection
occur only in the fit partition. P13/P14 provide one frozen-seed calibration
evaluation. Protected-final data remain sealed and do not appear in the
manuscript’s results.*

### 4.2 Four-action target set

The present benchmark focuses on two verbs and two objects:

| Target action | Fit segments | P13/P14 calibration segments |
|---|---:|---:|
| Take screwdriver | 254 | 33 |
| Put down screwdriver | 249 | 32 |
| Take component | 262 | 32 |
| Put down component | 199 | 22 |

The support totals justify a focused screen but not a broad claim about every
industrial action. The smallest calibration class contains 22 segments, so
per-class estimates remain noisy. The principal target metric is therefore
macro-F1 across the four actions, accompanied by family confusion counts and
per-subject deltas.

### 4.3 Causal localized appearance

The appearance cache covers 25 allowed development recordings and 20,246
update rows. At update t, the cache uses the newest RGB frame available at
or before t, together with the immediately preceding frame. Each crop is
localized around the hand/object interaction region, embedded by a frozen
visual encoder, projected by a fixed registered transform, and stored as two
ordered 32-dimensional tokens, for 64 dimensions total. Availability and
freshness travel with every row.

This design prevents two common shortcuts. First, no future frame may leak into
the current prediction. Second, missing appearance cannot silently reuse an
unmarked feature: availability explicitly controls whether the appearance
correction is eligible.

### 4.4 Dense-joint stream and temporal output

The completed screen consumes a fixed clean dense-joint skeleton source. It is
not a three-seed skeleton retrain: the three seeds belong to the lightweight
appearance and fusion fitting performed on top of the fixed skeleton source.
The skeleton path produces class evidence over time, including background, and
is decoded into a causal action stream. The current paper treats this path as
the baseline because the appearance candidate did not pass.

### 4.5 Reliability-aware fusion and exact fallback

Let ℓ_s(t) be skeleton logits, z_a(t) the localized appearance
representation, a(t)∈{0,1} the availability flag, and r(t) the
freshness or reliability input. The tested fusion architecture learns a small
appearance model and a gate that adds an appearance-conditioned correction to
the skeleton evidence when a(t)=1.

The hard invariant is **a(t) = 0 ⇒ ℓ_f(t) = ℓ_s(t)**.

and the decoded sequence must also match. The implementation checks exact
element-wise equality for both the probability representation and decoded
predictions. This makes the multimodal path safe to reject: a failed appearance
experiment does not require replacing the working skeleton output.

![Figure 2. Causal two-stream architecture and exact fallback.](fig_current_architecture.svg)

*Figure 2. Implemented causal screen. Dense-joint motion and localized
appearance are aligned to the same update. Availability and freshness gate the
appearance correction. When appearance is absent, the output is exactly the
skeleton output. The detector branch is excluded from the tested architecture.*

### 4.6 Controls and acceptance gate

Each fusion seed produces six conditions:

| Condition | Purpose |
|---|---|
| Skeleton only | Fixed unimodal reference |
| Appearance only | Measures standalone localized-appearance information |
| Ordered fusion | Candidate two-stream model |
| Within-recording shuffle | Preserves recording context while breaking temporal correspondence |
| Wrong-object substitution | Preserves the verb family while breaking the object association |
| Forced missing appearance | Verifies exact skeleton fallback |

Promotion requires every seed to pass every check:

- target macro-F1 improves by at least 0.05 over skeleton only;
- same-family confusion falls by at least 20% for both Take and Put down;
- target macro-F1 is nonnegative on both P13 and P14;
- global macro-F1 is no worse than −0.02 and edit score no worse than −2;
- ordered fusion strictly beats both the within-recording shuffle and
  wrong-object controls; and
- missing appearance reproduces the skeleton probabilities and decoded output
  exactly.

The conjunction matters. A small average gain is not enough if the candidate
loses on one subject, fails to reduce object confusion, or is reproduced by
misaligned evidence.

## 5. Historical Trimmed-Clip Evidence

The earlier clip-level study remains useful because it establishes the original
mechanism under a different protocol. Table 1 summarizes the saved three-seed
means. These rows are reproduced from the existing provenance-checked paper
tables; they are not recomputed from the current causal screen.

| Dataset and model | Top-1 (%) | Macro-F1 | Same-verb confusion (%) | Cross-verb error (%) |
|---|---:|---:|---:|---:|
| InHARD ST-GCN baseline | 76.6 | 0.691 | 6.7 | 6.6 |
| InHARD + frozen DINOv2 | 83.3 | 0.783 | 4.4 | 7.7 |
| InHARD + factorized head | 83.1 | 0.786 | 5.1 | 7.7 |
| IKEA ASM ST-GCN baseline | 50.9 | 0.225 | 19.0 | 16.0 |
| IKEA ASM + frozen DINOv2 | 63.0 | 0.373 | 7.2 | 19.5 |
| IKEA ASM + factorized head | 66.9 | 0.394 | 8.3 | 14.8 |

*Table 1. Historical trimmed-clip results, mean over three seeds. The InHARD and
IKEA ASM rows use their saved cross-subject and cross-environment protocols,
respectively. They are positive historical evidence for localized appearance,
not current streaming results.*

On IKEA ASM, shuffled segment-to-embedding assignments failed to reproduce the
same-verb confusion reduction: the saved three-seed confusion rate was 21.1%
for shuffled appearance versus 7.2% for aligned appearance. The factorized head
then reduced the cross-verb error introduced by concatenation from 19.5% to
14.8% while preserving most of the same-verb improvement. This supported a
“motion for the verb, appearance for the object” interpretation within trimmed
clips.

The result also exposed a limit that carries into the current work. Appearance
evidence may identify a part without identifying the action direction, and
hands may occlude the very object that the visual branch is expected to name.
That is why the current protocol requires verb-preserving wrong-object controls,
per-family confusion checks, and a skeleton-primary fallback rather than
assuming that any visual feature is beneficial.

## 6. Current Causal Results

### 6.1 Localized representation probe

The first current-protocol question was whether an ordered grid-and-position
representation added useful evidence beyond the simpler localized CLS feature.
The model fit on 2,569 updates and was evaluated once on 297 P13/P14 calibration
updates.

| Representation | Target macro-F1 | Difference from localized CLS |
|---|---:|---:|
| Localized CLS control | 0.5149 | 0.0000 |
| Ordered grid and position | 0.4052 | −0.1096 |
| Spatial permutation control | 0.3386 | −0.1763 |
| Temporal shuffle control | 0.2201 | −0.2948 |
| Wrong-object control | 0.1158 | −0.3991 |

*Table 2. Current four-action representation screen on P13/P14 calibration
updates. The ordered representation contains signal but loses to the simpler
localized-CLS control.*

The ordered-minus-control delta was negative on both calibration subjects
(−0.1900 on P13 and −0.0850 on P14). A post-hoc paired diagnostic found 69
updates correct only under localized CLS and 42 correct only under the ordered
representation (exact McNemar p=0.0132). The diagnostic is descriptive; it
did not select a new model or threshold.

The failure was not automatically explained by missing localization. In a
100-crop audit sample, 99 localizations were fresh and only 3 crops were
edge-clamped. That evidence narrows the likely causes to representation quality,
crop content, alignment precision, or insufficient object-specific information
rather than a simple cache-availability defect.

### 6.2 Visibility and detector decision

The object-detector branch required every one of 100 blinded causal crops to
end with a positive object-identifiability judgment. The review was explicitly
model-assisted rather than presented as purely human annotation. Human quality
control covered every model `no` or `uncertain` judgment plus a deterministic
sample of 20 model `yes` judgments, followed by a human context-repair review.
The final decisions were 81 yes, 15 no, and 4 uncertain, with no pending rows.

Because the criterion was 100 yes, the visibility gate failed and the detector
screen recorded a stop. No detector threshold was tuned, no detector
calibration metric was produced, and no detector feature was fused with
skeleton data. This is a negative feasibility result for the strict visibility
contract, not evidence that object detection can never help.

### 6.3 Dense-joint plus localized-CLS fusion screen

The later screen used the simpler causal localized-CLS representation with the
fixed dense-joint skeleton source and ran the six conditions described above
across three fusion seeds. The completed project record classifies the screen
as a clean negative result: ordered fusion failed the registered +0.05 target
macro-F1 requirement, and the shuffle and wrong-object controls were slightly
stronger than ordered fusion. The exact missing-appearance fallback passed, and
the dense-joint model remained the baseline.

The restored immutable report verifies an ordered-fusion target macro-F1 delta
of +0.006680 for each of the three fusion seeds, versus the registered +0.05
requirement. P13 regressed by 0.007183 while P14 improved by 0.007821. Ordered
fusion lost to within-recording shuffle and wrong-object substitution for every
seed, while forced missing appearance reproduced the skeleton metrics exactly.

![Figure 3. Evidence-gated outcome of the current appearance screen.](fig_negative_result.svg)

*Figure 3. The current screen stopped. The verified ordered-fusion change was
far below the registered +0.05 requirement and did not beat the negative
controls. Exact missing-appearance fallback passed, so the dense-joint output
remains the current baseline.*

## 7. Negative-Result Analysis

The current results reject a specific combination, not the general idea of
multimodal action recognition.

### 7.1 The visual feature may not be object-specific enough

Within-recording shuffle preserves camera, workstation, subject, and recording
context while breaking the update-level appearance association. Wrong-object
substitution preserves the action family while breaking object identity. If
either control matches or exceeds ordered fusion, the candidate cannot be
credited to correctly aligned object evidence. That is what the recorded screen
indicates. The feature may carry background, hand pose, lighting, or material
statistics that help regularize the gate without identifying the object.

### 7.2 Localization quality is necessary but not sufficient

The audit found high freshness and little edge clamping, yet the ordered
representation still lost to localized CLS. A crop can be technically valid
while containing an occluded tool, an ambiguous component, or too little
spatial context. The failed visibility gate reinforces this point: 19 of 100
context-repaired samples remained negative or uncertain under a rule designed
to support detector evaluation.

### 7.3 The fixed skeleton source may limit the interaction

The completed screen uses one fixed dense-joint skeleton source. Three fusion
seeds measure stability of the lightweight appearance correction, not
uncertainty across independently trained skeleton encoders. If the skeleton
logits do not provide a sufficiently stable verb structure on the target
actions, an appearance correction may be asked to repair motion errors and name
the object simultaneously. The true-S3 retrain tested this possibility without
changing the appearance gate, but every seed failed baseline eligibility.

### 7.4 The four-action calibration set is intentionally narrow

The four-class focus makes object confusion measurable, but it limits
generalization. The smallest calibration class has 22 segments, and subject
effects can be large. That is why the gate requires nonnegative target
macro-F1 on both P13 and P14 and why no conclusion is drawn about unrelated
actions.

### 7.5 A clean stop is scientifically useful

The project could have produced a positive-looking result by reporting only the
small ordered-fusion delta, averaging away subject regressions, ignoring the
controls, or relaxing the all-visible criterion. The registered conjunction
prevents those moves. The negative result therefore contributes a reusable
evaluation design: causal features, provenance receipts, explicit
missing-modality behavior, controls that target temporal and semantic leakage,
and a hard separation between calibration and protected-final evaluation.

## 8. Completed True-S3 HPC Experiment

The HPC experiment replaced only the skeleton representation while preserving
the evidence contract. It trained a new ST-GCN with joint, bone, and velocity
channels on 45-frame, stride-15 windows. Seeds 0, 1, and 2 received independent
training state. Checkpoint selection was fit-internal; P13/P14 were evaluated
once after each seed was frozen.

For each seed, the runner records:

- exact inputs, normalization, graph, class weights, and random state;
- best, last, and resumable training states;
- fit-internal checkpoint-selection evidence;
- frozen embeddings and probabilities with checkpoint hashes;
- P13/P14 class, boundary, macro-F1, F1@50, edit, background false-positive,
  and target-action metrics; and
- the full localized-appearance screen with ordered, shuffle, wrong-object, and
  missing conditions.

The experiment completed, but all three seeds failed the preregistered baseline
gate. P14 target macro-F1 regressed by 0.055129, 0.000885, and 0.008463 for
seeds 0, 1, and 2. Global macro-F1 changed by −0.022237, −0.032618, and
+0.019189, while F1@50 changed by −0.054112, −0.029100, and +0.015321. No seed
satisfied the full conjunction, so the localized-appearance fusion stage was
not run.

The recovered archive contains the campaign summary, per-seed reports, frozen
checkpoint receipts, exact reference hashes, and the recomputed baseline gate.
The importer verified the 125-member archive inventory and reproduced the
three gate decisions from the recovered reports. Protected-final data remained
redacted and unopened.

## 9. Reproducibility and Provenance

The manuscript’s quantitative claims are mapped in
`current_evidence_manifest.json`. Each entry declares an evidence status,
source paths, metrics, and caveats. Historical trimmed-clip tables retain the
existing `results_manifest.json` and generated provenance. Current target
support, representation results, visibility decisions, and cache contracts are
stored as JSON artifacts. The fusion runner writes immutable output and refuses
to overwrite a completed report.

Reproduction of the current appearance screen requires:

1. the 25-recording cache manifest and binary receipts;
2. the fixed dense-joint skeleton logits and labels;
3. the registered projection and causal same-update appearance contract;
4. the three fixed fusion seeds and six conditions;
5. evaluation restricted to P13/P14; and
6. the immutable real-data report and its input-manifest hash.

Unit tests verify binary receipt mismatches fail closed, the runner executes all
conditions deterministically, and missing appearance exactly reproduces the
skeleton result. Structural tests are not substituted for scientific evidence;
they establish that the evaluation machinery obeys its contract.

## 10. Limitations

First, the current causal results are development/calibration evidence only,
and protected-final performance is intentionally unknown. Second, the
dense-joint screen varies fusion seeds over a fixed skeleton source rather than
retraining that encoder for each seed. Third, visibility was judged on 100
sampled crops under a strict all-visible rule; failure of that rule does not
establish that no partial or class-conditional detector could be useful.
Fourth, the paper combines a historical positive trimmed-clip study with
current negative causal results. Their contrast is informative, but the
protocols are too different for a direct numerical comparison.

The localized crops can also be affected by hand occlusion, object scale,
camera viewpoint, and imperfect time alignment. Frozen CLS embeddings may encode
material or scene context rather than the object relation required by the
control gate. Finally, all current conclusions concern four target actions in
an industrial assembly dataset; broader action families and environments
remain untested under the causal contract.

## 11. Conclusion

This project began with a plausible multimodal intuition and produced both
positive and negative evidence. Frozen hand-region embeddings reduced object
confusion in historical trimmed clips, but the stricter causal streaming path
did not validate the current localized-appearance correction. The ordered
representation lost to localized CLS, the detector lane failed its visibility
precondition, and the dense-joint plus localized-CLS screen did not clear its
registered gate or beat the negative controls. The exact missing-appearance
fallback did pass, which preserves the dense-joint model as a safe baseline.

The true-S3 retrain also failed the baseline gate for all three seeds, so the
current recovery path changes one variable at a time. A registered label-only
analysis authorized one 30-frame, stride-5 seed-0 run; broader model training
remains locked behind that result, while a separate six-subject capture
protocol targets the missing object-contact evidence directly.

## References

[1] S. Yan, Y. Xiong, and D. Lin, “Spatial Temporal Graph Convolutional
Networks for Skeleton-Based Action Recognition,” *Proceedings of the AAAI
Conference on Artificial Intelligence*, vol. 32, no. 1, 2018.
https://doi.org/10.1609/aaai.v32i1.12328

[2] Y. Ben-Shabat, X. Yu, F. Saleh, D. Campbell, C. Rodriguez-Opazo, H. Li,
and S. Gould, “The IKEA ASM Dataset: Understanding People Assembling Furniture
Through Actions, Objects and Pose,” *Proceedings of the IEEE/CVF Winter
Conference on Applications of Computer Vision*, pp. 847–859, 2021.
https://openaccess.thecvf.com/content/WACV2021/html/Ben-Shabat_The_IKEA_ASM_Dataset_Understanding_People_Assembling_Furniture_Through_Actions_WACV_2021_paper.html

[3] D. Aganian, M. Köhler, S. Baake, M. Eisenbach, and H.-M. Groß, “How
Object Information Improves Skeleton-Based Human Action Recognition in
Assembly Tasks,” 2023. https://arxiv.org/abs/2306.05844

[4] M. Oquab et al., “DINOv2: Learning Robust Visual Features without
Supervision,” 2023. https://arxiv.org/abs/2304.07193

[5] A. Radford et al., “Learning Transferable Visual Models From Natural
Language Supervision,” *Proceedings of the 38th International Conference on
Machine Learning*, vol. 139, pp. 8748–8763, 2021.
https://proceedings.mlr.press/v139/radford21a.html

[6] M. Dallel, V. Havard, D. Baudry, and X. Savatier, “InHARD—Industrial
Human Action Recognition Dataset in the Context of Industrial Collaborative
Robotics,” *2020 IEEE International Conference on Human-Machine Systems*,
pp. 1–6, 2020. https://doi.org/10.1109/ICHMS49158.2020.9209531

## Appendix A. Evidence-status matrix

| Work item | Implemented | Scientific result | Evidence status | Current decision |
|---|:---:|:---:|---|---|
| Historical trimmed hand-region fusion | Yes | Yes | Verified saved clip-level reports | Positive within the historical protocol |
| Ordered current appearance representation | Yes | Yes | Verified P13/P14 calibration reports | Negative; localized CLS retained |
| Strict object-visibility review | Yes | Yes | Model-assisted; human QC of all no/uncertain rows, 20 yes rows, and context repair | Negative; detector branch stopped |
| Open-vocabulary detector fusion | No | No | Visibility prerequisite failed | Excluded |
| Dense-joint + localized-CLS causal screen | Yes | Yes | Verified report; +0.006680 target macro-F1 versus +0.05 required | Dense-joint baseline retained |
| Exact missing-appearance fallback | Yes | Contract test | Deterministic equality test | Passed |
| Clean true-S3 retrain | Yes | Yes | Verified three-seed negative P13/P14 calibration result | Fusion branch remained closed |
| Window-30 recovery lane | Started | Pending | Label-purity gate passed; one seed-0 run authorized | Seeds 1–2 remain locked |

## Appendix B. Submission checklist

- Re-run the manuscript checker and confirm every evidence source is present.
- Keep protected-final data sealed unless a separately authorized frozen-winner evaluation is performed.
- Import and verify the window-30 seed-0 receipt before changing the recovery decision.
- Keep localized appearance distinct from detection and preserve the historical/current protocol split.
