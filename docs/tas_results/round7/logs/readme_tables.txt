| Model | delay (s) | frame acc | macro-F1 | F1@10 | F1@50 | edit | verb acc | object acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flat, crops (baseline) | 0 | 55.4 ± 0.3 | 50.5 ± 0.3 | 54.4 ± 0.7 | 38.9 ± 0.7 | 47.4 ± 0.7 | 61.5 ± 0.3 | 54.1 ± 0.5 |
| Multi, crops | 0 | 55.2 ± 0.1 | 50.5 ± 0.3 | 52.9 ± 0.4 | 38.5 ± 0.2 | 46.6 ± 0.3 | 64.2 ± 0.4 | 55.2 ± 0.5 |
| Multi, 13 crops per step (same frames per step as -W) | 0 | 55.5 ± 0.4 | 50.4 ± 0.4 | 52.9 ± 0.2 | 38.1 ± 0.2 | 46.2 ± 0.2 | 63.2 ± 0.7 | 54.8 ± 0.2 |
| Flat-W | 0 | 57.9 ± 0.0 | 52.5 ± 0.2 | 57.7 ± 0.3 | 42.3 ± 0.4 | 50.3 ± 0.2 | 59.9 ± 0.4 | 54.5 ± 0.3 |
| Multi-W | 0 | 58.0 ± 0.5 | 52.5 ± 0.7 | 55.9 ± 0.2 | 41.6 ± 0.5 | 49.2 ± 0.2 | 63.5 ± 0.3 | 56.4 ± 0.3 |
| Multi-W + change detector | 0 | 57.7 ± 0.5 | 52.0 ± 0.6 | 59.9 ± 0.5 | 44.4 ± 0.4 | 52.8 ± 0.3 | 63.0 ± 0.3 | 55.9 ± 0.3 |
| Multi-W + step-graph filter | 0 | 54.5 ± 0.5 | 47.8 ± 0.6 | 61.3 ± 0.5 | 39.4 ± 0.6 | 55.7 ± 0.6 | 57.9 ± 0.2 | 50.7 ± 0.3 |
| Multi-W + step-graph filter, 8-frame lag | 0.53 | 58.4 ± 0.5 | 52.4 ± 0.6 | 63.9 ± 0.4 | 50.1 ± 0.7 | 56.2 ± 0.5 | 62.5 ± 0.2 | 55.8 ± 0.3 |
| Flat-W + step-graph filter, 8-frame lag | 0.53 | 58.3 ± 0.1 | 52.5 ± 0.3 | 64.8 ± 0.2 | 50.2 ± 0.3 | 56.7 ± 0.3 | 58.9 ± 0.5 | 53.9 ± 0.4 |
| Flat-WD | 0.53 | 60.3 ± 0.4 | 55.4 ± 0.5 | 63.6 ± 0.7 | 49.2 ± 0.6 | 54.9 ± 0.7 | 62.1 ± 0.4 | 56.8 ± 0.3 |
| Multi-WD | 0.53 | 61.0 ± 0.3 | 56.4 ± 0.6 | 62.2 ± 0.7 | 48.1 ± 0.8 | 54.5 ± 0.7 | 66.6 ± 0.2 | 59.4 ± 0.5 |
| Multi-WD + change detector | 0.53 | 60.7 ± 0.3 | 56.1 ± 0.5 | 65.1 ± 1.0 | 50.3 ± 1.0 | 56.6 ± 0.7 | 66.2 ± 0.2 | 59.1 ± 0.4 |
| **Multi-WD + step-graph filter, 8-frame lag (final system)** | 1.07 | 61.1 ± 0.3 | 56.3 ± 0.4 | 67.3 ± 0.9 | 54.4 ± 1.0 | 59.3 ± 0.9 | 65.8 ± 0.2 | 58.8 ± 0.4 |
| same, filter without the operation stream | 1.07 | 61.1 ± 0.3 | 56.4 ± 0.4 | 67.4 ± 0.9 | 54.6 ± 0.9 | 59.4 ± 0.8 | 65.7 ± 0.2 | 58.9 ± 0.4 |
| same, filter without the step order | 1.07 | 60.9 ± 0.3 | 56.0 ± 0.4 | 67.5 ± 0.9 | 54.7 ± 0.9 | 59.1 ± 1.2 | 65.1 ± 0.3 | 58.2 ± 0.4 |
| same, filter without either | 1.07 | 61.0 ± 0.3 | 56.2 ± 0.5 | 67.7 ± 1.0 | 54.9 ± 1.0 | 59.4 ± 1.0 | 65.4 ± 0.2 | 58.5 ± 0.5 |
| Flat-WD + step-graph filter, 8-frame lag | 1.07 | 60.4 ± 0.3 | 55.2 ± 0.5 | 67.7 ± 0.5 | 54.6 ± 0.3 | 58.5 ± 0.5 | 61.1 ± 0.4 | 56.1 ± 0.3 |
| ensemble of the three final networks (one decode) | 1.07 | 62.4 | 57.4 | 69.3 | 57.3 | 60.7 | 65.0 | 58.9 |
| Multi-W, targets delayed 15 frames + filter, 15-frame lag | 2 | 61.2 ± 0.4 | 56.4 ± 0.4 | 68.3 ± 0.5 | 56.1 ± 0.5 | 60.0 ± 0.5 | 66.5 ± 0.1 | 59.2 ± 0.5 |

--- which (action-frame accuracy with the true primitive given, 3 seeds)
| procedure only, step graph | 0.662 |
| procedure only, execution memory | 0.704 |
| pose, 2.9 s of history (Multi-W, 3 layers) | 0.645 |
| pose, 12.5 s of history (Multi-W, 5 layers) | 0.678 |
| pose, whole history (Multi-W) | 0.803 |
| pose, whole history + step graph | 0.795 |
| pose, whole history + execution memory | 0.777 |

--- history
| history (s) | frame acc | verb acc | object acc | object acc, primitive given |
| --- | --- | --- | --- | --- |
| 2.9 (3 layers) | 42.8 | 64.5 | 45.2 | 66.1 |
| 12.5 (5) | 47.6 | 63.3 | 47.2 | 69.7 |
| 51 (7) | 53.3 | 60.5 | 50.7 | 76.9 |
| 204 (9) | 57.4 | 63.0 | 55.8 | 82.2 |
| 819 (11) | 58.0 | 63.5 | 56.4 | 82.6 |

--- delay
| targets delayed by (s) | frame acc | macro-F1 | F1@50 | edit |
| --- | --- | --- | --- | --- |
| 0 | 58.0 | 52.5 | 41.6 | 49.2 |
| 0.27 | 59.9 | 54.7 | 45.5 | 52.5 |
| 0.53 | 61.0 | 56.4 | 48.1 | 54.5 |
| 1 | 61.1 | 56.5 | 49.8 | 55.3 |
| 2 | 60.8 | 55.4 | 50.0 | 55.3 |
| 4 | 60.8 | 54.8 | 49.6 | 55.7 |

--- enrolment
| What is used of the worker's session | delay (s) | frame acc | macro-F1 | F1@50 | edit | object acc |
| --- | --- | --- | --- | --- | --- | --- |
| nothing (Multi-W) | 0 | 58.9 ± 0.5 | 53.2 ± 0.7 | 41.6 ± 0.3 | 48.9 ± 0.6 | 57.7 ± 0.2 |
| motion + step order | 0 | 60.4 ± 0.3 | 55.3 ± 0.2 | 45.0 ± 0.5 | 52.6 ± 0.3 | 58.6 ± 0.6 |
| motion + full annotation | 0 | 63.6 ± 0.2 | 60.5 ± 0.2 | 48.7 ± 0.3 | 54.4 ± 0.2 | 66.2 ± 0.1 |
| nothing (final system) | 1.07 | 62.5 ± 0.2 | 57.9 ± 0.4 | 55.3 ± 1.0 | 59.8 ± 0.7 | 61.0 ± 0.3 |
| motion + full annotation (final system) | 1.07 | 66.9 ± 0.2 | 64.3 ± 0.2 | 61.9 ± 0.3 | 66.7 ± 0.4 | 69.6 ± 0.2 |
| nothing (ensemble, one decode) | 1.07 | 64.0 | 59.0 | 58.1 | 61.6 | 61.1 |
| motion + full annotation (ensemble, one decode) | 1.07 | 68.4 | 66.0 | 63.9 | 67.7 | 70.6 |

--- misc
mhtally_s{s}_argmax 1 seeds frame_accuracy 58.9 frame_macro_f1 53.7 f1_50 41.5 edit_score 48.5
mhabs_s{s}_argmax 1 seeds frame_accuracy 56.6 frame_macro_f1 51.2 f1_50 39.0 edit_score 47.4
mhfulldelay8_s{s}_graph8 3 seeds frame_accuracy 61.1 frame_macro_f1 56.3 f1_50 54.4 edit_score 59.3
mhfulldelay8_s{s}_graph8noop 3 seeds frame_accuracy 61.1 frame_macro_f1 56.4 f1_50 54.6 edit_score 59.4
mhfulldelay8_s{s}_graph8noorder 3 seeds frame_accuracy 60.9 frame_macro_f1 56.0 f1_50 54.7 edit_score 59.1
mhfulldelay8_s{s}_graph8free 3 seeds frame_accuracy 61.0 frame_macro_f1 56.2 f1_50 54.9 edit_score 59.4
flatfull_s{s}_graph8 3 seeds frame_accuracy 58.3 frame_macro_f1 52.5 f1_50 50.2 edit_score 56.7
mhfull_s{s}_graph0 3 seeds frame_accuracy 54.5 frame_macro_f1 47.8 f1_50 39.4 edit_score 55.7
mhfull_s{s}_cusum 3 seeds frame_accuracy 57.7 frame_macro_f1 52.0 f1_50 44.4 edit_score 52.8
