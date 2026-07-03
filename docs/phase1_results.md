# Phase 1 — Free wins InHARD fully supports (results)

*2026-07-02. Follows the sequencing in `docs/next_steps_research_plan.html`; evaluation
rules from Phase 0 (`docs/phase0_evaluation.md`): ≥3 seeds, both splits where relevant,
pooled take/put-X object-identity metric, McNemar for any A-vs-B claim.*

Phase 1 banked the three zero-annotation deliverables: (1) the **pre-registered
class-imbalance control**, (2) a **per-frame action-state/progress head**, and (3) a
**continuous-stream evaluation harness**. All runs: ST-GCN, 60 epochs, MPS, seeds 0-2.
Sweep script: `scripts/run_phase1.sh`; outputs under `outputs/phase1/`.

## 1. Class-imbalance control — Gap 1 is NOT imbalance

Pre-registration (from the plan): *if class-balanced training alone substantially lifts
pooled take/put-X object accuracy, a large share of Gap 1 is imbalance, not object
ambiguity, and the RGB investment gets scoped down.* Two controls: inverse-frequency
`--balanced-sampler` and `--logit-adjust 1.0` (Menon et al. 2020).

3 seeds, mean±std (population), pooled over all take/put-X pairs (val n≈530-610):

| config | val acc | macro-F1 | pooled obj-confusion | obj acc given verb |
|---|---|---|---|---|
| official baseline (ph0) | 83.3±0.8 | 74.9±0.4 | **14.0±0.4** | 84.9±0.4 |
| official balanced | 79.7±0.5 | 74.1±0.9 | 14.3±1.2 | 84.1±0.9 |
| official logit-adjust | 80.8±1.1 | 72.6±1.1 | 14.2±0.3 | 84.2±0.6 |
| xsubject baseline (ph0) | 76.6±1.5 | 69.1±1.8 | **13.3±1.3** | 84.6±0.6 |
| xsubject balanced | 68.6±3.1 | 66.2±0.9 | 14.5±1.3 | 82.4±0.6 |
| xsubject logit-adjust | 72.3±0.6 | 66.7±1.4 | 15.7±1.3 | 81.3±1.1 |

> **Metric correction (2026-07-02, `docs/phase3_metric_fix_proposal.md`):** the pooled
> confusion column above counted Take↔Put-down verb swaps as object confusion. Under
> the corrected same-verb definition the verdict is unchanged — no control beats the
> baseline: official 9.0 (baseline) vs 9.7 (balanced) / 9.6 (logit-adjust); xsubject
> 6.7 (baseline) vs 7.4 (balanced) / 8.4 (logit-adjust). Reports/summaries under
> `outputs/phase1/` recomputed from saved predictions.

**Verdict: the pre-registered condition did not fire.** Neither control reduces pooled
object confusion on either split (if anything it worsens slightly), and
object-accuracy-given-verb never improves. The object-identity confusion is genuine
ambiguity in the skeleton modality, not a class-prior artifact. **The Phase 2-3 RGB
object-cue investment stays fully scoped.**

What balancing *does* do (the useful secondary finding): it redistributes accuracy toward
rare classes without fixing object identity. On xsubject, `Take subsystem` (n=9) goes
19±14% → 78±16% and `Put down subsystem` 93→100%, while `Take component` (n=148) drops
75→58% and overall accuracy falls 76.6→68.6. McNemar (seed 0, xsubject, balanced vs
baseline): overall significantly worse (74.9→71.7%, p=0.016), yet accuracy *on* the pooled
take/put classes significantly better (65.7→73.2%, p=1e-4, driven by "Put down"). So the
rare-class *collapse* seen in the Phase-1 gap analysis was largely imbalance — but the
take-vs-put-X *pairwise object disambiguation* is not, which is exactly the distinction
this control was registered to make. (Consistent with this, McNemar on the same-verb
object-confusion metric itself: no significant change, p≥0.36 everywhere except the
xsubject-balanced pooled-group-accuracy improvement above.)

## 2. Action-state / progress head — north-star STATE axis demonstrated

Per-frame progress targets (0→1 across each original segment, sub-ranged under
center-crop, masked under padding; boundary QA passed: 0 inverted segments, 1×0.03 s
overlap in 4,803) + an opt-in head on the ST-GCN (V-pooled features → 1×1 conv → sigmoid →
linear upsample), trained multi-task with masked MSE, weight 0.5 (`--progress-head`).

xsubject, 3 seeds:

| metric | value |
|---|---|
| val accuracy (vs 76.6±1.5 baseline) | **77.1±1.5** — the head is free |
| progress MAE (valid frames) | 0.105-0.111 |
| 4-state accuracy (starting/ongoing/near-complete/done) | 73.2-75.2% |
| per-state: starting / ongoing / near-complete | ~71% / ~88% / ~54% |
| per-state: done | ~1% (see caveat) |

The model tracks action phase well enough for the HRC use case (is the worker starting,
mid-action, or wrapping up) at zero classification cost. **Caveat:** the "done" bucket
([0.95,1.0]) is almost never predicted — the sigmoid output rarely saturates ≥0.95. This is
a calibration/thresholding artifact, not a learning failure (near-complete at 54% shows the
tail is tracked); fix later by calibrating bucket edges on train, or treating "done" as
near-complete∪done for downstream use. Also note 267/4803 segments are <0.5 s, where
per-frame progress targets are inherently coarse.

## 3. Continuous-stream evaluation — early-recognition numbers are now honest

`har.stream_eval`: causal 4 s sliding window (stride 0.5 s) over each **full** val
recording (Online BVH + InHARD.csv timeline, 72% of frames labeled / 28% background),
background predicted when max softmax < τ, onset = first sustained (2-window) correct
prediction. xsubject val = 9 recordings, 1,214 GT segments (175 too short for the sustain
rule; counted, excluded from latency stats).

Baseline (phase0 xsubject seed 0):

| τ | frame acc | frame macro-F1 | detection rate | median onset latency |
|---|---|---|---|---|
| 0.0 | 23.9% | 0.124 | 31.5% | 0.87 s (30% of segment) |
| 0.5 | 27.8% | 0.133 | 28.5% | 1.07 s (31%) |
| 0.7 | 32.1% | 0.133 | 23.8% | 1.33 s (34%) |
| 0.9 | 34.9% | 0.110 | 15.6% | 1.93 s (43%) |

**The headline is the trimmed→continuous gap: 76.6% trimmed-clip accuracy collapses to
~28-35% frame accuracy online.** The model was trained on perfectly segmented 4 s clips and
has no background concept; a fixed 4 s causal window over a stream where the median action
is 1.9 s straddles action boundaries constantly. Detected actions are recognized reasonably
fast (~1 s, ~30% of the segment), but most short segments are never detected at all. This
is the interpretable baseline the plan asked for — and it quantifies how far the clip
metric overstates online HRC readiness. The progress-head model behaves the same in-stream
(within noise; slightly better detection at τ=0.9: 19.4% vs 15.6%).

Obvious levers for later phases (not Phase 1 scope): train with background/boundary-jittered
windows, shorter or multi-scale windows, and an explicit online head (plan Phase 4 OadTR/
TeSTra note).

## Decision for Phase 2

Proceed to the **RGB legibility go/no-go** exactly as planned: the control confirmed Gap 1
is object ambiguity that skeleton cannot resolve, so the calibration-free RGB object cue
(frozen CLIP/DINOv2 hand-crop embedding, plan Phase 3) remains the attack vector, gated on
the human-legibility check of one recording's 3-view mosaic.

Deferred from Phase 1 (optional in plan, not needed for the decision): bone+velocity
input streams, re-adding the 38 finger joints.

## Reproduce

```
./scripts/run_phase1.sh          # regenerates npz (adds prog targets), runs all sweeps
# pieces:
python -m har.train --data data/processed_xsubject --out <run> --progress-head
python -m har.evaluate --data data/processed_xsubject --run <run> --quick
python -m har.stream_eval --data data/processed_xsubject --run <run> --split xsubject
```
