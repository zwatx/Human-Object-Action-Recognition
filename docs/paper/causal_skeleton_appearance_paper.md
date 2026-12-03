# From Trimmed Clips to Causal Streams: Evidence-Gated Skeleton-Appearance Fusion for Industrial Action Recognition

**Zachary Wilson**

## Abstract

Skeleton-based action recognition represents motion efficiently, but fine-grained industrial actions can share nearly identical kinematics while differing in the manipulated object. Appearance should help resolve this ambiguity, yet evidence from trimmed action clips does not establish that the same cue remains useful in a causal stream. We study this protocol gap using historical clip-level experiments on InHARD and IKEA ASM and a separate causal InHARD experiment centered on four confusable actions: taking or putting down either a screwdriver or a component. The causal system combines a fixed skeleton stream with two strictly trailing, hand-localized DINOv2 CLS features, compressed to a 64-dimensional appearance vector. A learned gate can redistribute probability only between object alternatives inside each verb family, while preserving the skeleton family mass and reproducing the complete skeleton output exactly when appearance is unavailable. A representation probe favored localized CLS over an ordered grid-and-position representation, with target macro-F1 of 0.5149 (95% run-cluster bootstrap CI [0.4487, 0.5795]) versus 0.4052 [0.3405, 0.4725]. In the primary causal fusion screen, target macro-F1 increased from 0.541826 to 0.548506, a gain of 0.006680, but within-recording shuffled appearance reached 0.553070 ± 0.002655 and wrong-object appearance reached 0.550798. The candidate also regressed on one of two evaluation subjects. It therefore failed the registered acceptance gate, although exact missing-appearance fallback passed. A separate visibility audit returned 81 visible, 15 not visible, and 4 uncertain crops under a 100-of-100 requirement, so detector evaluation stopped. These results show that positive trimmed-clip appearance evidence can fail under causal alignment and semantic controls, and they support evidence-gated fusion as a method for rejecting unsupported multimodal gains without weakening the skeleton baseline.

**Keywords:** industrial action recognition; skeleton action recognition; causal inference; multimodal fusion; localized appearance; negative results

## 1. Introduction

Industrial action recognition must often distinguish actions whose motions are similar but whose object roles are different. Taking a screwdriver and taking a component may contain the same reach and grasp pattern; putting either object down may contain the same release pattern. Skeleton trajectories capture the shared movement well, but they remove texture, material, and local object identity. This abstraction is useful for efficient and viewpoint-tolerant recognition, yet it creates an information bottleneck precisely where an assembly system needs object-specific predictions.

Graph convolutional models have made skeleton sequences effective recognition inputs [1-3]. A natural extension is to add appearance near the hands, where the object interaction occurs. Historical experiments in this study supported that approach on complete, trimmed action clips: frozen DINOv2 features improved top-1 accuracy and reduced same-verb object confusion on both InHARD and IKEA ASM. Those results motivated a causal evaluation, but they could not answer it. A trimmed clip supplies action boundaries and complete segment context. A streaming recognizer must decide from present and past observations, maintain temporal state across background and action transitions, and remain safe when visual evidence is stale or absent.

This paper asks a narrower question than whether vision can help action recognition in general: does a causally aligned, hand-localized appearance stream provide object-specific evidence beyond a fixed skeleton stream under controls that break temporal correspondence or object identity? The answer for the tested system is negative. A richer ordered appearance representation underperformed a simpler localized-CLS control. The retained 64-dimensional localized-CLS branch produced a small fused gain, but temporally shuffled and wrong-object controls produced larger gains, and one evaluation subject regressed. The appearance evidence therefore did not earn causal attribution.

The contribution is threefold. First, the study separates historical trimmed-clip evidence from causal update-level evidence, preventing scores from incompatible protocols from being treated as replications. Second, it introduces a skeleton-primary fusion rule that preserves verb-family probability mass and guarantees exact output equality when appearance is missing. Third, it evaluates aligned fusion against temporal, semantic, appearance-only, and forced-missing controls under a conjunctive acceptance gate. The resulting negative finding is informative because the baseline is preserved rather than displaced by a weak multimodal candidate.

## 2. Related Work

### 2.1 Skeleton-based action recognition

ST-GCN models a skeleton sequence as a graph whose vertices are joints and whose spatial and temporal edges represent anatomy and motion [1]. Later work expanded this formulation through adaptive graph topology and complementary joint and bone streams [2], as well as multiscale spatial-temporal aggregation [3]. These models establish that skeletal dynamics can be highly discriminative while remaining compact. They also expose the limitation relevant here: object identity is not directly observed when the input contains only joint coordinates.

The present method does not replace or retrain the skeleton encoder during the fusion screen. It treats the fixed skeleton probability stream as the motion source and asks whether appearance can safely refine the object alternative within two fixed verb families. This design isolates the evidence supplied by appearance from changes in the motion backbone.

### 2.2 Object and appearance evidence in assembly actions

InHARD provides synchronized industrial action data for collaborative robotics [4], while IKEA ASM adds multiview video, pose, action, object, and segmentation annotations for furniture assembly [5]. Aganian et al. showed that explicit object information can improve skeleton-based recognition in assembly tasks [6]. Their result makes object quality and alignment central concerns, but their object masks and centers, trimmed sequences, and evaluation protocol differ from the localized frozen features and causal stream studied here.

Self-supervised visual encoders offer a lower-supervision route to local appearance. DINOv2 produces general visual features without task-specific object labels [7], and CLIP supplies a complementary language-aligned representation [8]. The historical experiments evaluated both families of representation and retained localized DINOv2 evidence. In the causal experiment, a DINOv2 CLS token is an appearance descriptor rather than a detection: it does not assert a box, mask, object class, or object identity. The distinction matters because a feature can correlate with recording context without encoding the manipulated object.

### 2.3 Online and causal action understanding

Temporal action segmentation methods often use future context. Lea et al. explicitly compared causal and acausal temporal convolutions [9], while MS-TCN uses acausal convolutions to refine offline segmentations [10]. Online action detection instead restricts a prediction to current and historical observations [11]. Online localization further requires post-processing that does not revise prior decisions after future frames arrive [12].

This distinction has become important in procedural video. Weakly supervised online segmentation has been evaluated on multiview instructional data including IKEA ASM [13], and progress-aware models address the train-inference mismatch created when an offline model is deployed online [14]. Assembly101 likewise frames recognition, anticipation, and segmentation as related but distinct procedural tasks [15]. These studies motivate the causal boundary used here: every appearance frame and every decoded prediction must be available at the update being evaluated. They do not provide the exact fallback or semantic-control contract introduced in this work.

## 3. Data and Evidence Protocol

### 3.1 Historical and causal evidence are separate

The study contains two non-comparable empirical protocols. The historical protocol classifies complete action clips under saved InHARD cross-subject and IKEA ASM cross-environment splits. It evaluates whether localized appearance can resolve object ambiguity when the action segment is already known. The causal protocol operates on continuous InHARD recordings at a 0.5-second update cadence. It evaluates whether a present-and-past appearance descriptor can improve a fixed streaming skeleton prediction without using future frames.

Historical results are reported as prior evidence for the hypothesis, not as baselines for the causal system. The datasets, sampling units, background treatment, temporal context, and output decoders differ. No numerical difference between the historical and causal tables is interpreted as progress or regression.

![Protocol boundary between historical trimmed clips and the causal stream](fig_protocol_boundary.svg)

*Figure 1. Evidence boundary. Historical models classify complete trimmed clips, while the causal experiment fits on designated subjects and evaluates frozen recipes on P13/P14 using only evidence available at each update. Results do not transfer across the boundary by numerical comparison.*

### 3.2 Causal InHARD split and target set

The causal screen uses eight fit subjects, P01, P03, P04, P08, P09, P10, P11, and P12, and two evaluation subjects, P13 and P14. P13/P14 are calibration evidence: they are evaluated after each recipe is fixed and do not update normalization, classifier weights, gate weights, thresholds, or model choice. Protected-final subjects remain sealed, and no result from them is reported. The causal input contains 20,246 updates from 25 allowed recordings, with 18,156 fit-role updates and 2,090 evaluation-role updates across 14 classes including background.

The target question is restricted to two objects crossed with two verb families. The target-support contract reproduces 964 fit segments and 119 P13/P14 segments. The update-level representation probe contains 2,569 fit target updates and 297 P13/P14 target updates because the stream is sampled at the causal update cadence.

*Table 1. Target-action support under the causal protocol.*

| Class ID | Target action | Verb family | Fit segments | P13/P14 segments | P13/P14 target updates |
|---:|---|---|---:|---:|---:|
| 2 | Take screwdriver | Take | 254 | 33 | 105 |
| 3 | Put down screwdriver | Put down | 249 | 32 | 109 |
| 8 | Take component | Take | 262 | 32 | 65 |
| 9 | Put down component | Put down | 199 | 22 | 18 |
| **Total** |  |  | **964** | **119** | **297** |

### 3.3 Causal alignment and evidence integrity

At update time `t`, the appearance cache selects the newest RGB frame whose decoded upper time bound does not exceed `t`, together with its immediately preceding frame. Both frames use a hand-adjacent interaction crop localized from evidence available no later than `t`. Recording boundaries reset the temporal context. Availability and freshness are explicit row-level variables, so missing or reused localization cannot masquerade as fresh evidence.

The fit partition supplies all normalization and model fitting. P13/P14 predictions are generated from frozen parameters, and the report declares that evaluation data were not used for training or selection. Binary inputs are bound to a manifest by SHA-256 receipts before evaluation. These controls address protocol leakage; they do not turn P13/P14 into an independent final test set, so the causal findings remain development/calibration evidence.

## 4. Method

### 4.1 Fixed skeleton stream

The skeleton source is a fixed dense-joint endpoint-plus-temporal model that produces a 14-class probability vector and a boundary probability at every 0.5-second update. The fusion study does not retrain this source. Consequently, variation across seeds 0, 1, and 2 belongs to the appearance classifier and the family gates, not to independent skeleton backbones.

The fixed source supplies two properties that the fusion rule preserves. Its probability assigned to each verb family remains unchanged, and its timing evidence continues to drive the decoder. The appearance stream may redistribute probability between screwdriver and component inside the Take family or inside the Put down family, but it cannot move probability into a different family or alter non-target classes.

### 4.2 Localized appearance representation and classifier

Each causal update contains two hand-localized DINOv2-base CLS tokens ordered from older to newer, with 768 dimensions per token [7]. For the primary fusion screen, a registered fixed Gaussian projection maps each token from 768 to 32 dimensions; concatenation yields a 64-dimensional appearance vector. The projection is deterministic and is not learned from evaluation data. Feature dimensions are standardized using fit-role means and population standard deviations.

A class-balanced multinomial linear classifier maps the 64-dimensional vector to 14-class appearance probabilities. It is optimized on all fit-role updates for 240 full-batch epochs with learning rate 0.12 and L2 coefficient 0.0001. The three registered seeds initialize the small classifier independently. This appearance model is evaluated both alone and through the skeleton-primary gate.

Before the fusion screen, a separate four-class representation probe compared the two full localized CLS tokens with a richer ordered representation containing two projected 3 x 3 patch grids and the applied crop center. Each condition used the same fit-only standardization and a balanced multinomial logistic regression with `C=1`, the `lbfgs` solver, and at most 500 iterations. Spatial permutation, within-recording temporal shuffle, and verb-preserving wrong-object label substitution served as controls. This probe was diagnostic and did not tune the later fusion report.

### 4.3 Per-family reliability gate

For a target family `f={left,right}`, let `M_s,f(t)` be the skeleton probability mass assigned to the two family members at update `t`. The skeleton and appearance probabilities are normalized within that family to obtain `q_s(c|f,t)` and `q_a(c|f,t)`. A separate sigmoid gate is fitted for Take and Put down:

$$g_f(t) = sigmoid(w_f dot [1, fresh(t), boundary(t), H_s,f(t), C_a,f(t)])$$

Here `H_s,f(t)` is the binary entropy of the skeleton conditional distribution and `C_a,f(t)` is the absolute appearance preference between the two objects. The gate is trained only on available fit rows belonging to its family for 160 full-batch epochs, with learning rate 0.08 and L2 coefficient 0.001. Fusion is

$$p_fused(c,t) = M_s,f(t) * ((1 - g_f(t)) q_s(c|f,t) + g_f(t) q_a(c|f,t))$$

The expression preserves `M_s,f(t)` exactly. Classes outside the two target families remain equal to the skeleton probabilities. If appearance is unavailable, the implementation skips the gate and copies the complete skeleton vector. The required invariant is therefore

$$availability(t) = 0  =>  p_fused(t) = p_skeleton(t)$$

with exact element-wise equality. The decoded prediction sequence must also equal the skeleton sequence exactly under forced missing appearance.

![Causal skeleton-appearance architecture](fig_current_architecture.svg)

*Figure 2. Causal skeleton-primary architecture. Two strictly trailing localized CLS tokens form the appearance descriptor. Family-specific gates may redistribute probability only within Take or Put down while preserving skeleton family mass. Unavailable appearance follows the exact skeleton path.*

### 4.4 Causal decoder

Predictions are decoded independently within each recording. The first update takes the maximum-probability class. A later candidate replaces the current state immediately when boundary probability is at least 0.5 and the one-update refractory period is inactive; otherwise, the candidate must persist for two consecutive updates. This stateful rule prevents single-update label flicker while using no future evidence.

Evaluation reports frame accuracy, global macro-F1 over all 14 classes, macro-F1 over the four target classes, segmental F1 at 50% overlap, normalized edit score, background false-positive rate, and a transition-latency proxy in seconds. Target macro-F1 is the primary fusion metric because the four target classes are imbalanced.

### 4.5 Controls and acceptance gate

The primary screen evaluates six conditions with the same causal decoder.

*Table 2. Primary fusion conditions and the evidence each condition tests.*

| Condition | Construction | Question |
|---|---|---|
| Skeleton only | Fixed skeleton probabilities | What does the unimodal stream achieve? |
| Appearance only | Appearance classifier probabilities | Is the localized descriptor sufficient by itself? |
| Fused | Aligned appearance through the family gates | Does aligned appearance improve the fixed skeleton stream? |
| Within-recording shuffle | Appearance probabilities permuted only inside each recording | Does a gain survive after update-level correspondence is broken? |
| Wrong object | Screwdriver and component appearance probabilities swapped within each verb family | Does a gain survive after object identity is contradicted? |
| Forced missing | Appearance disabled for every update | Does the complete output reproduce skeleton only exactly? |

Acceptance is conjunctive and must pass for every seed. Fused target macro-F1 must improve by at least 0.05; same-family confusion must fall by at least 20% in both families; the target delta must be nonnegative on P13 and P14 separately; global macro-F1 may fall by no more than 0.02 and edit score by no more than 2 points; aligned fusion must strictly beat both the within-recording shuffle and wrong-object controls; and the forced-missing probabilities and decoded labels must equal skeleton only exactly. A candidate that passes only the aggregate non-degradation checks is rejected.

### 4.6 Statistical analysis

The representation probe reports percentile intervals from 5,000 deterministic, class-stratified bootstrap resamples of contiguous P13/P14 target-update runs. There are 111 resampling clusters: 33 Take screwdriver, 32 Put down screwdriver, 32 Take component, and 14 Put down component runs. Conditions are resampled in paired form when estimating differences. The intervals quantify uncertainty within the observed runs and do not create additional subjects.

Historical and fusion tables report means and population standard deviations across three registered seeds. For the fusion screen, the fixed skeleton source and converged lightweight models make several decoded outputs identical across seeds; a zero seed standard deviation should not be interpreted as zero sampling uncertainty.

## 5. Results

### 5.1 Historical trimmed-clip evidence

The historical experiments support the underlying object-cue hypothesis only in the trimmed-clip setting. On InHARD, DINOv2 fusion increased top-1 accuracy from 76.6% to 83.3% and reduced same-verb confusion from 6.7% to 4.4%. On IKEA ASM, it increased top-1 accuracy from 50.9% to 63.0% and reduced same-verb confusion from 19.0% to 7.2%. The factorized IKEA head increased top-1 accuracy to 66.9% while reducing the concatenation model's cross-verb error from 19.5% to 14.8%.

*Table 3. Historical trimmed-clip results. Values are three-seed mean ± population SD. Top-1, verb recall, same-verb confusion, and cross-verb error are percentages. These rows are not causal-streaming results.*

| Dataset, protocol, and model | Top-1 | Macro-F1 | Verb recall | Same-verb confusion | Cross-verb error |
|---|---:|---:|---:|---:|---:|
| InHARD cross-subject, ST-GCN baseline | 76.6 ± 1.5 | 0.691 ± 0.018 | 79.6 ± 4.8 | 6.7 ± 0.7 | 6.6 ± 1.5 |
| InHARD cross-subject, DINOv2 fusion | 83.3 ± 0.1 | 0.783 ± 0.011 | 84.3 ± 2.2 | 4.4 ± 0.7 | 7.7 ± 0.9 |
| InHARD cross-subject, factorized head | 83.1 ± 1.0 | 0.786 ± 0.025 | 83.6 ± 0.3 | 5.1 ± 0.7 | 7.7 ± 1.5 |
| IKEA ASM cross-environment, ST-GCN baseline | 50.9 ± 2.4 | 0.225 ± 0.038 | 67.6 ± 1.7 | 19.0 ± 1.9 | 16.0 ± 1.2 |
| IKEA ASM cross-environment, shuffled-RGB control | 52.4 ± 1.9 | 0.245 ± 0.004 | 71.4 ± 1.8 | 21.1 ± 3.0 | 13.7 ± 1.8 |
| IKEA ASM cross-environment, DINOv2 fusion | 63.0 ± 2.0 | 0.373 ± 0.007 | 69.9 ± 2.1 | 7.2 ± 0.6 | 19.5 ± 2.2 |
| IKEA ASM cross-environment, factorized shuffled control | 53.6 ± 2.8 | 0.253 ± 0.006 | 72.4 ± 0.9 | 20.9 ± 2.0 | 13.8 ± 1.3 |
| IKEA ASM cross-environment, factorized head | 66.9 ± 1.4 | 0.394 ± 0.014 | 76.3 ± 0.1 | 8.3 ± 0.8 | 14.8 ± 0.6 |

The IKEA shuffle result is especially relevant to the causal study: misaligned appearance did not reproduce the aligned clip-level reduction in same-verb confusion. The historical evidence therefore supports localized appearance as a plausible mechanism, but it also motivates a stricter test of correspondence. It does not predict that any appearance-conditioned correction will improve a continuous stream.

### 5.2 Localized representation probe

The simpler localized-CLS representation was strongest on the 297 P13/P14 target updates. Its target macro-F1 was 0.5149, compared with 0.4052 for ordered grid-and-position features. The paired ordered-minus-CLS estimate was -0.1096, and its 95% interval remained below zero. Localized CLS was correct on 69 updates for which the ordered representation was wrong, while the ordered representation was uniquely correct on 42 updates.

*Table 4. Four-class causal representation probe on P13/P14. Intervals are 95% percentile intervals from 5,000 class-stratified run-cluster bootstrap resamples.*

| Representation or control | Target macro-F1 | 95% cluster-bootstrap CI | Difference from localized CLS |
|---|---:|---:|---:|
| Localized CLS | 0.5149 | [0.4487, 0.5795] | 0.0000 |
| Ordered grid and position | 0.4052 | [0.3405, 0.4725] | -0.1096 |
| Spatial permutation | 0.3386 | [0.2851, 0.3953] | -0.1762 |
| Within-recording temporal shuffle | 0.2201 | [0.1724, 0.2695] | -0.2948 |
| Wrong-object labels | 0.1158 | [0.0832, 0.1486] | -0.3991 |

The 95% paired interval for ordered minus localized CLS was [-0.1910, -0.0268]. Ordered features retained signal above the temporal and wrong-object controls, but additional spatial structure did not improve over the simpler token summary. The result justifies retaining localized CLS as the lower-complexity appearance representation; it does not by itself establish value beyond skeleton motion.

### 5.3 Primary causal fusion screen

Aligned fusion increased target macro-F1 from 0.541826 to 0.548506, for an absolute change of +0.006680. Global macro-F1 increased from 0.462108 to 0.473663, and edit score increased by 0.409. Those changes satisfy the non-degradation clauses but not the registered +0.05 target improvement.

More importantly, the aligned result did not beat either causal control. Within-recording shuffle reached 0.553070 ± 0.002655 target macro-F1, and wrong-object substitution reached 0.550798. Appearance only reached 0.115022 ± 0.000130, showing that the local descriptor was not a competitive standalone stream. The control ordering prevents the small aligned gain from being attributed to correctly timed object evidence.

*Table 5. Primary causal fusion report on P13/P14. Values are three-seed mean ± population SD after the same causal decoder. The machine-readable report also includes frame accuracy and a transition-latency proxy.*

| Condition | Target macro-F1 | Global macro-F1 | F1@50 | Edit | Background FP rate |
|---|---:|---:|---:|---:|---:|
| Skeleton only | 0.541826 ± 0.000000 | 0.462108 ± 0.000000 | 0.621253 ± 0.000000 | 65.620 ± 0.000 | 0.415054 ± 0.000000 |
| Appearance only | 0.115022 ± 0.000130 | 0.130925 ± 0.000045 | 0.136315 ± 0.000000 | 32.791 ± 0.000 | 0.984946 ± 0.000000 |
| Fused aligned | 0.548506 ± 0.000000 | 0.473663 ± 0.000000 | 0.623626 ± 0.000000 | 66.029 ± 0.000 | 0.410753 ± 0.000000 |
| Within-recording shuffle | 0.553070 ± 0.002655 | 0.474607 ± 0.000694 | 0.621352 ± 0.001061 | 66.365 ± 0.093 | 0.414337 ± 0.001014 |
| Wrong object | 0.550798 ± 0.000000 | 0.474151 ± 0.000000 | 0.620219 ± 0.000000 | 65.739 ± 0.000 | 0.410753 ± 0.000000 |
| Forced missing | 0.541826 ± 0.000000 | 0.462108 ± 0.000000 | 0.621253 ± 0.000000 | 65.620 ± 0.000 | 0.415054 ± 0.000000 |

The subject-level result was also inconsistent. Target macro-F1 changed by -0.007183 on P13 and +0.007821 on P14. Same-family Take confusion remained at three errors, for zero reduction, while Put down had zero errors before and after and therefore could not demonstrate the required relative reduction. The global macro-F1 and edit safeguards passed, but the target-gain, family-confusion, per-subject, temporal-control, and wrong-object checks failed for every seed.

Forced missing appearance reproduced both the skeleton probability vectors and the decoded skeleton sequence exactly. This is a successful systems result but not an accuracy gain: it demonstrates that the rejected appearance candidate can be removed without changing baseline behavior.

### 5.4 Visibility stop

A separate audit tested whether the localized crops could support object-detector evaluation. After context repair, 81 of 100 samples were judged visible, 15 not visible, and 4 uncertain, with no pending decisions. The registered criterion required all 100 samples to be visible. The gate therefore failed and the detector branch stopped before detector inference, threshold fitting, or detector-skeleton fusion. This result concerns the strict visibility prerequisite; it is not a detector benchmark.

![Summary of representation, fusion, and visibility results](fig_publication_results.svg)

*Figure 3. Publication summary. Panel A shows the localized representation probe and the paired ordered-minus-CLS interval. Panel B shows that aligned fusion improved slightly over skeleton only but remained below the shuffled and wrong-object controls. Panel C records the failed 100-of-100 visibility prerequisite. Together, the panels support a negative causal-fusion decision rather than a detector or general multimodal claim.*

## 6. Discussion

The historical and causal findings are compatible once the protocol difference is respected. Trimmed clips provide action boundaries, omit much of the background stream, and allow a descriptor to summarize an already isolated interaction. Under those conditions, DINOv2 appearance reduced same-verb object confusion, especially on IKEA ASM. The causal stream asks the local feature to remain informative at each update, including occluded, transitional, and visually ambiguous moments. A cue that helps aggregate clip classification can fail this stricter requirement.

The negative controls identify the central failure. If aligned appearance encoded the manipulated object at the relevant update, swapping it within the verb family or shuffling it within the recording should reduce target performance. Both controls instead exceeded aligned fusion. The gate may be exploiting recording-specific background, hand configuration, lighting, or general confidence regularization rather than correct object correspondence. A small aggregate gain is therefore insufficient evidence for the proposed mechanism.

The representation probe narrows, but does not solve, the problem. Localized CLS outperformed the ordered grid-and-position representation with a paired interval below zero, so added spatial detail was not automatically useful. At the same time, the compressed 64-dimensional appearance classifier was weak by itself, and the visibility audit found 19 crops that remained negative or uncertain. Together, these findings suggest that feature complexity is secondary to whether the causal crop contains stable object-specific information.

The exact fallback changes the consequence of this negative result. Because unavailable appearance and forced missing appearance reproduce the skeleton stream exactly, a failed multimodal experiment does not require accepting a weaker or less predictable runtime. The fusion path can remain evidence-gated: appearance is admitted only if it improves the primary metric, behaves consistently across subjects, reduces the intended confusion, and beats controls designed to falsify temporal and semantic attribution.

Future work should test a fit-only joint+bone+velocity skeleton encoder under the same unchanged causal controls before allocating a larger confirmation run.

## 7. Limitations

The causal evidence comes from P13/P14 calibration data, not an independent held-out test. It contains 297 target updates grouped into 111 contiguous target runs, and Put down component has only 18 sampled updates and 14 bootstrap runs. Cluster resampling reflects uncertainty inside these observed recordings but cannot estimate population variation across many unseen workers or sites.

The fusion seeds vary only the lightweight appearance classifier and family gates over one fixed skeleton source. Identical decoded outputs across seeds therefore do not measure skeleton-training uncertainty. The 64-dimensional appearance representation also uses a fixed projection of frozen DINOv2 tokens; a different learned compression, crop policy, or visual encoder could behave differently.

The 100-sample visibility audit uses a strict all-visible rule. Its failure shows that this prerequisite was not met, but it does not show that a detector could never help on a visible subset or under a probabilistic missing-data model. No detector result is reported. Likewise, the four selected actions do not support claims about other InHARD classes, other industrial datasets, or broad deployment conditions.

Finally, the historical trimmed-clip and current causal experiments differ in data partitions, temporal units, background treatment, and decoders. Their contrast motivates the paper, but their scores cannot be compared as if they came from one benchmark. The historical positive results remain evidence for clip-level feasibility, while the causal negative result applies only to the tested fixed-skeleton, localized-CLS gate.

## 8. Reproducibility and Data Availability

The primary causal fusion artifact is `docs/paper/appearance_skeleton_screen_report.json`. It records the 25-recording allowlist, eight fit and two evaluation subjects, seeds 0-2, all six conditions, decoder and optimizer settings, per-condition metrics, per-subject deltas, gate checks, and SHA-256 receipts for the six binary inputs. The executable evaluator is `scripts/run_appearance_skeleton_screen.mjs`, which validates input dimensions, probability ranges, recording slices, role membership, receipts, and the exact fallback before writing a report.

The representation-probe estimates and bootstrap intervals are in `docs/target_action_benchmark/benchmark.json`; target labels and segment support are in `docs/phase38_target_contract.json`; the completed visibility decision is in `docs/phase38_visibility_audit/visibility_context_repair_gate.json`; and the historical three-seed values are in `docs/paper/tables.md`. These machine-readable artifacts distinguish reproduced measurements from narrative interpretation.

Raw InHARD and IKEA ASM data should be obtained from their original providers under the applicable dataset terms [4,5]. The repository records derived protocol artifacts, hashes, and evaluation code needed to audit the reported numbers, while raw source video is not redistributed through this manuscript.

## 9. Conclusion

Localized appearance improved historical trimmed-clip recognition, but the same hypothesis did not survive the causal evidence gate tested here. Localized CLS was preferable to a richer ordered representation, yet aligned skeleton-appearance fusion improved target macro-F1 by only 0.006680, regressed on P13, and remained below temporal-shuffle and wrong-object controls. The visibility prerequisite also failed, so no detector claim follows.

The exact missing-appearance invariant did pass. That outcome preserves the fixed skeleton stream and demonstrates a practical principle for multimodal industrial recognition: an auxiliary modality should be credited only when its aligned evidence beats mechanism-specific controls, while failure must leave the unimodal baseline unchanged.

## References

[1] S. Yan, Y. Xiong, and D. Lin, "[Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition](https://ojs.aaai.org/index.php/aaai/article/view/12328)," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 32, no. 1, 2018.

[2] L. Shi, Y. Zhang, J. Cheng, and H. Lu, "[Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition](https://openaccess.thecvf.com/content_CVPR_2019/html/Shi_Two-Stream_Adaptive_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_CVPR_2019_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 12026-12035, 2019.

[3] Z. Liu, H. Zhang, Z. Chen, Z. Wang, and W. Ouyang, "[Disentangling and Unifying Graph Convolutions for Skeleton-Based Action Recognition](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Disentangling_and_Unifying_Graph_Convolutions_for_Skeleton-Based_Action_Recognition_CVPR_2020_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 143-152, 2020.

[4] M. Dallel, V. Havard, D. Baudry, and X. Savatier, "[InHARD - Industrial Human Action Recognition Dataset in the Context of Industrial Collaborative Robotics](https://doi.org/10.1109/ICHMS49158.2020.9209531)," *2020 IEEE International Conference on Human-Machine Systems*, pp. 1-6, 2020.

[5] Y. Ben-Shabat, X. Yu, F. Saleh, D. Campbell, C. Rodriguez-Opazo, H. Li, and S. Gould, "[The IKEA ASM Dataset: Understanding People Assembling Furniture Through Actions, Objects and Pose](https://openaccess.thecvf.com/content/WACV2021/html/Ben-Shabat_The_IKEA_ASM_Dataset_Understanding_People_Assembling_Furniture_Through_Actions_WACV_2021_paper.html)," *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pp. 847-859, 2021.

[6] D. Aganian, M. Köhler, S. Baake, M. Eisenbach, and H.-M. Groß, "[How Object Information Improves Skeleton-Based Human Action Recognition in Assembly Tasks](https://doi.org/10.1109/IJCNN54540.2023.10191686)," *2023 International Joint Conference on Neural Networks*, pp. 1-9, 2023.

[7] M. Oquab et al., "[DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)," arXiv:2304.07193, 2023.

[8] A. Radford et al., "[Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)," *Proceedings of the 38th International Conference on Machine Learning*, vol. 139, pp. 8748-8763, 2021.

[9] C. Lea, M. D. Flynn, R. Vidal, A. Reiter, and G. D. Hager, "[Temporal Convolutional Networks for Action Segmentation and Detection](https://openaccess.thecvf.com/content_cvpr_2017/html/Lea_Temporal_Convolutional_Networks_CVPR_2017_paper.html)," *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 156-165, 2017.

[10] Y. Abu Farha and J. Gall, "[MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation](https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 3575-3584, 2019.

[11] M. Xu, M. Gao, Y.-T. Chen, L. S. Davis, and D. J. Crandall, "[Temporal Recurrent Networks for Online Action Detection](https://openaccess.thecvf.com/content_ICCV_2019/html/Xu_Temporal_Recurrent_Networks_for_Online_Action_Detection_ICCV_2019_paper.html)," *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 5532-5541, 2019.

[12] H. Kang, K. Kim, Y. Ko, and S. J. Kim, "[CAG-QIL: Context-Aware Actionness Grouping via Q Imitation Learning for Online Temporal Action Localization](https://openaccess.thecvf.com/content/ICCV2021/html/Kang_CAG-QIL_Context-Aware_Actionness_Grouping_via_Q_Imitation_Learning_for_Online_ICCV_2021_paper.html)," *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 13729-13738, 2021.

[13] R. Ghoddoosian, I. Dwivedi, N. Agarwal, C. Choi, and B. Dariush, "[Weakly-Supervised Online Action Segmentation in Multi-View Instructional Videos](https://openaccess.thecvf.com/content/CVPR2022/html/Ghoddoosian_Weakly-Supervised_Online_Action_Segmentation_in_Multi-View_Instructional_Videos_CVPR_2022_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 13780-13790, 2022.

[14] Y. Shen and E. Elhamifar, "[Progress-Aware Online Action Segmentation for Egocentric Procedural Task Videos](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 18186-18197, 2024.

[15] F. Sener et al., "[Assembly101: A Large-Scale Multi-View Video Dataset for Understanding Procedural Activities](https://openaccess.thecvf.com/content/CVPR2022/html/Sener_Assembly101_A_Large-Scale_Multi-View_Video_Dataset_for_Understanding_Procedural_Activities_CVPR_2022_paper.html)," *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 21096-21106, 2022.
