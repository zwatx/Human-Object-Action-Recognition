# Frozen HAR candidate on unseen workers

The 90/10 trailing-posterior candidate reached **75.06% update accuracy (1,553/2,069)** across three recordings of P15 and P16. It gained 24 correct updates against the operating reference and 20 against the matched frozen control. Both workers improved. The candidate met all ten measurable rate and worker checks against each control.

The registered FIT gate remains unmet. It is defined for 18,156 updates across eight workers, with at least six improving workers. The observed gains of 24 and 20 also fall below its unscaled floor of 46 correct updates. The protected final set remains sealed. The experiment uses frozen weights and has no promotion.

## Coverage and model

| Worker | Scored recordings | Updates | Coverage |
| --- | --- | ---: | --- |
| P15 | P15_R01, P15_R02 | 1,266 | Both recordings |
| P16 | P16_R02 | 803 | One of two recordings |
| Total | Three recordings | 2,069 | 61.63% of the 3,357 registered selection updates |

The three original endpoint encoders were fit on eight separate workers and checkpointed on P13 and P14. The 12 archived temporal heads and 16 adapted fits have FIT-only gradient and checkpoint receipts. P15 and P16 had no role in these weights, normalizers, or checkpoints. They were used in other project selection experiments, so the evidence is a reused development diagnostic.

The morning FIT screen used one held-pair model bundle per worker. This diagnostic prospectively gives each of the four frozen fold bundles equal probability weight. Each bundle averages the three original head probabilities for the reference. The candidate adds the two selected joint full-backbone heads. The matched control adds the corresponding two frozen-encoder continuation heads. Both five-head readouts apply 90% current and 10% previous raw posterior, with a fresh state and an unsmoothed first update for each recording. The reference uses raw posteriors.

All three scored BVHs match the original archive's size and CRC32, and all four label streams match the Phase 32 manifest's SHA-256. P16_R01 has 1,288 registered labels and lacks its local skeleton. The containing block in the local archive begins with zero-filled data, and the official download redirects to sign-in. The [publisher archive](https://zenodo.org/records/4003541) lists restricted access.

## Results

| Readout | Correct | Update accuracy | Target macro F1 | Segment F1@50 | Background FPR | Target onset within 1 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Operating reference | 1,529 | 73.90% | 72.90% | 59.13% | 40.06% | 45.00% |
| Matched frozen control, 90/10 | 1,533 | 74.09% | 70.61% | 58.88% | 36.45% | 45.00% |
| Joint candidate, 90/10 | **1,553** | **75.06%** | **73.13%** | **60.38%** | **35.09%** | **45.00%** |
| Raw joint diagnostic | 1,555 | 75.16% | 74.31% | 61.25% | 35.04% | 45.83% |
| Raw frozen diagnostic | 1,534 | 74.14% | 72.19% | 59.51% | 37.06% | 45.00% |

| Recording | Candidate | Operating reference | Matched frozen control |
| --- | ---: | ---: | ---: |
| P15_R01 | 538/689 | 536/689 | 538/689 |
| P15_R02 | 446/577 | 444/577 | 442/577 |
| P16_R02 | 569/803 | 549/803 | 553/803 |

All deltas below are percentage points. Accuracy, macro F1, segment F1, and on-time onset favor higher values. Background FPR favors lower values.

| Check | Registered limit | vs operating reference | vs matched frozen control |
| --- | ---: | ---: | ---: |
| Pooled update accuracy | ≥ +0.25 | +1.16 | +0.97 |
| Equal-worker update accuracy | ≥ +0.25 | +1.40 | +1.15 |
| Pooled target macro F1 | ≥ 0.00 | +0.23 | +2.52 |
| Pooled segment F1@50 | ≥ 0.00 | +1.25 | +1.51 |
| Pooled background FPR | ≤ +0.50 | −4.97 | −1.36 |
| Pooled target onset within 1 s | ≥ −1.00 | 0.00 | 0.00 |
| P15 segment F1@50 | ≥ −1.00 | +0.60 | +1.50 |
| P15 background FPR | ≤ +1.00 | −4.06 | +0.59 |
| P16 segment F1@50 | ≥ −1.00 | +2.58 | +1.53 |
| P16 background FPR | ≤ +1.00 | −6.00 | −3.59 |

### Sensitivity

P16_R02 accounts for 20 of 24 additional correct updates against the operating reference and 16 of 20 against the matched control. All four individual fold bundles improved pooled accuracy against their own matched frozen control (+4 to +19 correct). Two of four improved against their own operating reference (−14 to +41 correct). The four bundles share source data and are correlated.

Against the operating reference, the candidate's target F1 gain is concentrated in **Take component** (+6.39 points, 51/83 correct versus 45/83). **Put down component** falls 4.44 F1 points (13/27 correct versus 14/27). There were 120 target segments and 27 without two observations on the registered grid. The candidate and both controls confirmed 54 target starts within one second.

The raw joint diagnostic had two additional correct updates and a higher pooled F1@50 than the candidate on these recordings. The 90/10 rule remains frozen. Using these selection results to choose the raw version would require a new unseen cohort to evaluate that choice.

## Verification

The single-window CPU run and the native batched GPU run produced the same 51,725 categorical decisions across all 25 report lanes and identical safeguard results. The largest CPU/GPU posterior difference was 6.56 × 10⁻⁷. A separate GPU replay reproduced every saved logit and held all 16 prefix updates fixed when the next 16 windows were replaced. An independent scorer recomputed recording, worker, and pooled metrics from the saved predictions. A held FIT replay reproduced all five archival decision streams on P03_R03's 783 updates after exact reconstruction of its canonical windows.

The CPU suffix intervention kept all 24 prefix updates bit-for-bit identical in two same-length inputs. Comparing a shortened run with the original full recording changed member logits by at most 5.72 × 10⁻⁶ and preserved every prefix class decision.

The focused causal benchmark, full-backbone, and segmentation suites completed 59 passing tests and one skipped legacy lineage test that is opt-in. The 48 current registered source hashes and current model receipts were independently audited. The broad historical validator was outside this diagnostic's data scope.

Reproduction commands and evidence paths are in the [experiment index](../experiment_index.json). [CPU scores](../../work/har-unseen-20261201/three/report.json), [CPU/GPU parity](../../work/har-unseen-20261201/backend_parity.json), [independent metric verification](../../work/har-unseen-20261201/three/metric_audit.json), and [source audit](../../work/har-unseen-20261201/source_audit.json) are local to this workspace.
