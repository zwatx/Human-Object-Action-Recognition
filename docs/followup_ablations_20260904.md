# Follow-up ablations for the HAR paper

**All follow-up runs are complete:** matched decoder replay, eight arbiter refits, and a three-backbone sensitivity campaign on Dellbox. These studies use different previously inspected development protocols; their scores must not be pooled or treated as independent final-test results.

## Matched decoder comparison — completed on Dellbox

A 2×2 frozen-prediction replay compares skeleton and fusion, each with the original causal output decoder and raw argmax. No model fitting or hyperparameter selection occurs. The skeleton temporal backbone remains present in every row. Runtime: 0.18 seconds on Dellbox.

| Condition | Target macro-F1 | Global macro-F1 | F1@50 | Edit |
|---|---:|---:|---:|---:|
| skeleton_decoded | 0.541826 | 0.462108 | 0.621253 | 65.620214 |
| skeleton_argmax | 0.596349 | 0.502760 | 0.621827 | 63.267997 |
| fusion_decoded | 0.548506 | 0.473663 | 0.623626 | 66.029335 |
| fusion_argmax | 0.605142 | 0.509721 | 0.625641 | 64.052434 |

These four conditions have identical listed metrics across fusion seeds 0–2. Removing decoding increases target macro-F1 by 5.45 percentage points for skeleton alone and 5.66 points for fusion. Thus most of the apparent gain is a decoder effect common to both models. Appearance's matched gain is 0.668 points with decoding and 0.879 points without; the interaction is only 0.211 points. Both argmax conditions have lower edit scores, so update accuracy and segment structure trade off. No new model was selected from this result.

Target macro-F1 here uses all evaluation rows when counting false positives for the four target classes. All 12 condition/seed scores were independently recomputed with scikit-learn; source hashes and frozen input bindings match. The three decoder tests and nine existing tests passed; independent review found no blocking issue.

## Final arbiter components — completed locally

Eight matched CPU refits (four conditions × two subject directions) took 0.65 seconds. All use the fixed common historical stacker recipe: C=0.1, target weight=4, seed=7. Each removed expert loses both its prediction and reliability features, and the remaining model is retrained. Full-context skeleton is not a strict online model.

| Condition | Target accuracy | Target-supported macro-F1 | Overall accuracy | Overall macro-F1 |
|---|---:|---:|---:|---:|
| fixed_skeleton_average | 77.55% | 80.93% | 82.90% | 68.43% |
| full | 83.27% | 84.29% | 81.08% | 62.36% |
| full_context_skeleton | 81.84% | 84.64% | 85.52% | 75.84% |
| historical_selected_reproduced | 83.06% | 84.03% | 80.97% | 63.01% |
| strict_causal_skeleton | 63.47% | 68.83% | 68.99% | 55.89% |
| without_full_context | 69.39% | 72.02% | 65.50% | 46.51% |
| without_object | 83.67% | 83.90% | 80.79% | 62.69% |
| without_strict | 86.73% | 88.60% | 81.68% | 62.32% |

The full-context expert makes a large contribution under this fixed recipe: removing it lowers target accuracy from 83.27% to 69.39%. Removing strict skeleton instead raises target accuracy to 86.73%, including gains on both evaluation subjects. Removing object features gives a mixed result: target accuracy rises slightly, while target-supported macro-F1 falls. These results do not support claiming that every expert contributes an additive benefit. Full-context skeleton alone still has the strongest overall accuracy, 85.52%.

The forced three-expert full condition differs from the original selected arbiter, which used object features in only one evaluation direction. The original selection is reproduced separately: class predictions and resulting metrics match exactly, but probabilities are not bit-identical (maximum absolute difference about 0.00129). All eight optimizers converged, artifact hashes passed, and pooled metrics were independently recomputed.

Arbiter target-supported macro-F1 is computed only on target-labeled rows. It excludes false positives originating on non-target ground truth, unlike the decoder study's target macro-F1. P15/P16 outcomes and historical upstream full-context selection have already been inspected; this is exploratory sensitivity conditional on frozen experts. Seven new and thirteen existing Python tests passed, and an independent review found no blocking issue.

The new explicit user authorization replaces an absent historical reviewer authorization artifact for this new experiment. Only the two declared authorization-only bindings were excluded in a documented derived verification protocol; numerical, model, row-mapping and scientific-provenance guards remain. This does not claim that the absent files passed the old one-shot protocol.

## Independent backbone sensitivity — completed on Dellbox

All nine stages completed in **745.78 seconds (12 minutes 26 seconds)** using four CPU threads: three reconstructed backbone caches, three component studies and three matched decoder studies. This adds 126 component condition/seed combinations and 36 decoder combinations. Each backbone is an independently trained endpoint + temporal checkpoint pair; three lightweight fusion fits are nested within each backbone. They are not nine independent skeleton models.

| Backbone seed | Skeleton + decoder | Fusion + decoder | Fusion Δ (pp) | Skeleton argmax | Fusion argmax |
|---|---:|---:|---:|---:|---:|
| 0 | 54.18% | 54.85% | +0.67 | 59.63% | 60.51% |
| 1 | 49.06% | 49.60% | +0.54 | 57.15% | 57.31% |
| 2 | 51.42% | 49.23% | -2.19 | 58.56% | 57.28% |

Every row averages the three fusion initializations for that backbone. These percentages are target macro-F1, not accuracy. The target fusion deltas are +0.668, +0.542 and −2.193 percentage points for backbone seeds 0, 1 and 2. Equal-weight means across the three backbones are skeleton 51.55% and fusion 51.23%: an average change of −0.328 percentage points. Thus the small gain from the original backbone does not persist consistently across independent backbone training seeds. Argmax fusion similarly has no consistent advantage over matched argmax skeleton.

The reduced intercept-only gate remains below the full learned gate on each backbone. That supports the combined reliability inputs within this recipe, while the full system still lacks a robust gain over skeleton. Decoder removal improves target F1 for every backbone, but segment edit and other metrics must be read alongside it; it is not evidence that appearance caused the large argmax improvement.

No condition was selected or promoted from these outcomes. Standard deviations in individual component reports describe fusion-seed variation. Between-backbone summaries use the three backbone means, so nested fusion seeds are not treated as additional independent backbones.

## Backbone verification and training decision

The original seed-0 cache was reconstructed within the frozen tolerance: maximum skeleton probability difference 0.00000155 and boundary difference 0.00000197. Only after both full-array checks passed were its original reference arrays retained byte-for-byte and later seeds allowed to run. All 14 original component conditions matched the initial report exactly for every fusion seed under backbone 0.

Independent scikit-learn recomputation matched target and global macro-F1, update accuracy, and per-subject target F1 for all 162 saved condition/seed combinations. Return-archive, campaign, model/checkpoint and input receipts passed. Appearance features, labels, availability and freshness stayed unchanged across backbone seeds. Every fusion fallback check passed. Seven backbone/cache-driver tests passed and an independent code review found no blocking issues.

The three endpoint models and three temporal heads had already been trained independently for 60 epochs. Repeating those same fits would duplicate existing work, so this campaign used those trained checkpoints rather than launch new training solely for duration. The added evaluation supplies the intended backbone sensitivity evidence.

All three historical backbone pairs selected checkpoints using P13/P14 calibration. This remains previously inspected development evidence, not untouched validation. A genuinely training-only checkpoint-selection experiment requires a separate protocol and new training; the already completed negative true-S3 campaign was not repeated. The new runs did not open protected-final data.

## Artifacts

- Decoder: `outputs/decoder_ablation_20260904/report.json`, adjacent verification receipt, and `configs/decoder_ablation_20260904.json`.
- Arbiter: `outputs/arbiter_component_ablation_20260904/report.json`, `cross_subject_predictions.npz`, fitted fold models, frozen config, and manifest.
- Backbone: `configs/backbone_ablation_20260904.json`, `outputs/backbone_ablation_20260904/campaign_manifest.json`, `summary.json`, `verification.json`, per-seed reports and reconstructed input caches.
- Spreadsheet-ready full component matrix: `docs/backbone_ablation_20260904.csv` (126 rows).
- Portable combined summary: `docs/followup_ablations_20260904.json`.

The prior 14-condition experiment and manuscript are preserved. Results are provided as separate paper-supporting tables, with no automatic model promotion.
