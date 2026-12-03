# Controlled component ablation: first completed study

Completed 4 September 2026. **14 conditions × 3 seeds, 24.50 seconds locally.** Only lightweight appearance classifiers and gates were trained; the skeleton backbone and cached appearance representation stayed fixed. This run is exploratory calibration evidence, not an untouched test or a model promotion.

## Why this experiment

The supplied paper, Tsai et al., *Multi-granular crew activity recognition for construction monitoring*, Automation in Construction 179 (2025), 106428, Section 4.5, Tables 4–6 (pp. 9–11), compares distance encodings, structural/spatial mixing weights, and separate versus joint training. We apply its controlled-comparison approach to this project's primary causal fusion model. There is no crew-recognition head here, so joint individual/crew learning is outside this study.

The matrix was saved in `configs/component_ablation_20260904.json` before executing new conditions. Every declared weight is reported; calibration scores were not used to select a winner. The original manuscript and evidence reports were left intact.

## Main findings

- **Reliability cues help relative to a learned constant gate.** The full gate reaches 0.548506 target macro-F1, versus 0.535399 after retraining with an intercept only: a 1.31 percentage-point difference. This measures freshness, boundary and confidence inputs jointly. The target-F1 difference occurs on P14; P13 is unchanged.
- **The output decoder introduces a tradeoff.** Keeping the fused probabilities fixed and using argmax raises target macro-F1 to 0.605142 (+5.66 points) and improves it on both calibration subjects. However, edit falls from 66.029 to 64.052. This removes only the output decoder, not the skeleton model's temporal backbone. It does not establish the contribution of appearance without decoding; that would also need a matched skeleton-without-decoder condition.
- **More appearance weight generally hurts this cache.** Fixed 0.1 reaches 0.549648, only 0.001142 above full fusion; fixed 0.9 falls to 0.401744. These are sensitivity results, not a newly selected optimum or proof of statistical superiority.
- **Family constraints trade aggregate performance for subject stability.** At the same 0.5 weight, unrestricted averaging reaches 0.543707 target macro-F1 versus 0.535083 for family-constrained mixing. But P13 falls from 0.428324 to 0.321671, while P14 improves. This does not support removing the constraint universally.
- **The original attribution problem remains.** Shuffled and wrong-object appearance still exceed full aligned fusion. This study therefore does not establish that correctly aligned object evidence causes the original small gain. Every fusion variant passed its forced-unavailable fallback check.

## Complete comparison

Values are three-seed means; target SD is population SD across appearance/gate optimization seeds. All conditions use the same input cache and evaluation rows. The unrestricted average varies slightly in some global metrics across seeds even when target macro-F1 is identical.

| Condition | Target macro-F1 ± SD | Δ vs full | Global macro-F1 | F1@50 | Edit |
|---|---:|---:|---:|---:|---:|
| Skeleton only | 0.541826 ± 0.000000 | -0.006680 | 0.462108 | 0.621253 | 65.620 |
| Appearance only¹ | 0.115022 ± 0.000130 | -0.433484 | 0.130925 | 0.136315 | 32.791 |
| Full learned fusion | 0.548506 ± 0.000000 | +0.000000 | 0.473663 | 0.623626 | 66.029 |
| Fixed family weight 0.1 | 0.549648 ± 0.000000 | +0.001142 | 0.474005 | 0.623626 | 66.286 |
| Fixed family weight 0.3 | 0.536278 ± 0.000000 | -0.012228 | 0.469581 | 0.618982 | 65.059 |
| Fixed family weight 0.5 | 0.535083 ± 0.000000 | -0.013423 | 0.468658 | 0.619835 | 65.021 |
| Fixed family weight 0.7 | 0.474625 ± 0.000000 | -0.073881 | 0.454742 | 0.603043 | 62.794 |
| Fixed family weight 0.9 | 0.401744 ± 0.000000 | -0.146762 | 0.434176 | 0.571819 | 60.467 |
| Without reliability cues (retrained) | 0.535399 ± 0.000000 | -0.013107 | 0.469611 | 0.619835 | 65.262 |
| Unrestricted class average (0.5) | 0.543707 ± 0.000000 | -0.004799 | 0.488740 | 0.630286 | 66.447 |
| Without output decoder | 0.605142 ± 0.000000 | +0.056636 | 0.509721 | 0.625641 | 64.052 |
| Shuffled appearance | 0.553070 ± 0.002655 | +0.004564 | 0.474607 | 0.621352 | 66.365 |
| Wrong-object control | 0.550798 ± 0.000000 | +0.002292 | 0.474151 | 0.620219 | 65.739 |
| Forced missing appearance | 0.541826 ± 0.000000 | -0.006680 | 0.462108 | 0.621253 | 65.620 |

¹ Appearance-only uses the shared decoder with skeleton boundary timing; it is not a completely independent visual system. The no-decoder condition's missing fallback is compared with skeleton argmax, preserving that condition's output rule. All other fusion conditions use the original decoder.

## Subject-level target macro-F1

| Condition | P13 | P14 |
|---|---:|---:|
| Skeleton only | 0.442505 | 0.576845 |
| Appearance only¹ | 0.086121 | 0.136297 |
| Full learned fusion | 0.435321 | 0.584666 |
| Fixed family weight 0.1 | 0.450008 | 0.583598 |
| Fixed family weight 0.3 | 0.435321 | 0.569636 |
| Fixed family weight 0.5 | 0.428324 | 0.569888 |
| Fixed family weight 0.7 | 0.440442 | 0.482688 |
| Fixed family weight 0.9 | 0.367033 | 0.411320 |
| Without reliability cues (retrained) | 0.435321 | 0.568280 |
| Unrestricted class average (0.5) | 0.321671 | 0.601531 |
| Without output decoder | 0.496948 | 0.641463 |
| Shuffled appearance | 0.441053 | 0.590558 |
| Wrong-object control | 0.421669 | 0.592708 |
| Forced missing appearance | 0.442505 | 0.576845 |

## Fixed data and training contract

- 25 recordings, 20,246 updates; 18,156 fit updates and 2,090 calibration updates.
- Fit subjects: P01, P03, P04, P08, P09, P10, P11, P12. Calibration: P13 and P14, containing 297 target-labeled updates (class supports 105, 109, 65, 18).
- Same frozen skeleton source, two trailing projected appearance tokens (64 dimensions), fit-only normalization, 240 appearance epochs and 160 gate epochs. Appearance is fitted once for each seed 0, 1, 2, then reused by every condition. The intercept-only gate is separately retrained.
- All 20,246 rows have appearance available. The 274 stale rows (214 fit, 60 calibration) supply freshness variation. Forced missing is an invariant/stress check, not an observed natural-missing performance benefit.
- Calibration subjects were already inspected in previous development. Seeds do not represent independent backbone retraining or population uncertainty. Protected-final subjects remain unopened. The later expert arbiter uses a different protocol and is not pooled into these results.

## Reproduce

From the repository root, with the existing input cache and Node:

```sh
node --test tests/run_appearance_skeleton_screen.test.mjs tests/run_component_ablation.test.mjs
mkdir -p outputs/component_ablation_replay
node scripts/run_component_ablation.mjs --input data/appearance_skeleton_screen_input_v1 --output outputs/component_ablation_replay/report.json
```

The output file must not exist. An optional `--seed 0` runs one seed. No new dependencies are required. Jobs estimated above two hours should run on Dellbox; this cached study took 24.50 seconds and did not require remote execution. Dellbox's Tailscale peer was present, but this Mac's Tailscale backend was stopped.

## Verification and provenance

- Nine focused Node tests passed, including an independent Codex review run. Review found no blocking issues.
- All 18 historical condition/seed metric objects (six original conditions × three seeds) matched the frozen paper report exactly.
- Independent scikit-learn recomputation matched target/global macro-F1, update accuracy, and per-subject target F1 for all 42 condition/seed pairs. Aggregate means and population SD were independently checked.
- Frozen plan, input manifest, six input receipts, and source hashes matched the launch and output records. Exact probability and output fallback checks passed for every fusion variant.
- The full immutable report includes fitted parameters, normalization, held predictions/labels/row indices, source hashes and per-seed timings. It is at `outputs/component_ablation_20260904/report.json`; launch and verification receipts are adjacent. A compact portable summary accompanies this document.

The next useful experiment is a separately declared decoder comparison including skeleton-only argmax, followed by a separate expert-arbiter component table if broader framework coverage is needed. This run does not automatically launch those studies or promote a configuration.
