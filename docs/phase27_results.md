# Phase 27 existing-evidence object-memory screen

Phase 27 stopped at the existing-evidence screen. The ordered RGB object-memory
candidate passed all identity controls, but failed four of the four promotion
gates, so no new RGB extraction or broader object-memory experiment is allowed.

## Registered evidence

- The screen used only the 2,090 Phase 25 calibration updates from P13/P14:
  `P13_R02`, `P14_R01`, and `P14_R02`.
- RGB posteriors came from the frozen Phase 21 seed-0 ordered-CLS checkpoint and
  the existing causal local-RGB calibration artifacts.
- That Phase 21 checkpoint was selected using pooled P13/P14 evidence, and this
  screen evaluates those same subjects. The resulting negative stop is
  conservative, but these numbers cannot support promotion or an unbiased
  generalization claim.
- Phase 25 decoded temporal classes and boundary arrays remained byte-identical.
  RGB could only select an object class inside the skeleton's frozen Take or
  Put-down verb family.
- The control deterministically shuffled the same posterior rows within each
  frozen predicted segment. Missing RGB returned the temporal skeleton exactly.
- Selection arrays, protected-final arrays, and protected-final media were not
  opened, and no extraction was performed.

## Results

Object accuracy is conditioned on a correct predicted verb. The exact values are
recorded in `docs/phase27_results_manifest.json`.

| Slice | Skeleton object accuracy | Ordered memory | Segment shuffle | Ordered vs skeleton | Ordered vs shuffle |
| --- | ---: | ---: | ---: | ---: | ---: |
| P13 | 0.8888888888888888 | 0.9777777777777777 | 0.9777777777777777 | +0.0888888888888889 | 0.0 |
| P14 | 0.8383233532934131 | 0.7365269461077845 | 0.7185628742514970 | -0.10179640718562866 | +0.017964071856287456 |
| Pooled | 0.8490566037735849 | 0.7877358490566038 | 0.7735849056603774 | -0.061320754716981174 | +0.014150943396226356 |

Pooled exact-tuple macro F1 fell from `0.382630663570076` to
`0.3380508132499405`, a delta of `-0.044579850320135506`. The shuffle control
reached `0.33450790545656894`.

## Gate decision

| Gate | Result |
| --- | --- |
| Object accuracy improves by at least 0.05 on both subjects | Fail |
| Same-verb object confusion falls by at least 0.03 on both subjects | Fail |
| Pooled exact-tuple macro F1 improves by at least 0.02 | Fail |
| Ordered memory beats segment shuffle by at least 0.03 on both subjects | Fail |
| Temporal and boundary arrays remain byte-identical | Pass |
| Missing RGB equals the temporal skeleton | Pass |
| Predicted verb family remains immutable | Pass |

Decision: `<!-- har-claim:start phase27-decision -->stop_object_memory_at_existing_evidence_screen<!-- har-claim:end phase27-decision -->` (<!-- har-claim:start phase27-gates-passed -->3<!-- har-claim:end phase27-gates-passed -->/7 gates passed).
