# Round 7: one-shot test on the final workers (written before the test was run)

Date: 2026-12-08. The project owner approved a single test of the Round 7 system on the four final workers
P02, P05, P06 and P07 (9 recordings: P02_R01-R02, P05_R01-R04, P06_R01, P07_R01-R02). The selection workers
P15 and P16 stay unopened: they are neither trained on nor scored.

Nothing below may change after the first held-out number has been seen.

**What was known before.** No object-level model has read these workers. Their meta-action streams were
scored once in Round 5 (final test of the 13-class task). Before any model was run, the annotation strings
of the nine recordings were checked against the development vocabulary: 1214 segments, none outside the 46
classes, all seven operations present.

**Training.** All 25 development recordings (10 workers) train; hyperparameters, epochs (40, no early
stopping, no model selection) and code are those of the cross-validated runs. Seeds 0, 1, 2. Runs
(`run_heldout.sh`, fold `final` of `scripts/tas_fine.py`, each output directory can be claimed once):

| name | arguments |
| --- | --- |
| `r7h_flat` | `--heads fine` (baseline: 2-minute crops, no delay) |
| `r7h_mhfull` | `--heads coarse,fine,op --crop 0 --batch 4` (Multi-W) |
| `r7h_mhfulldelay8` | the same with `--delay 8` (Multi-WD) |
| `r7h_mhfullenroldelay8` | the same with `--delay 8 --enrol` (last recording of P02, P05, P07 joins training) |

**Decoding** (flags identical to `eval_all.sh`): frame-wise decisions for `flat`, `mhfull`, `mhfulldelay8`;
the final system (`mhfulldelay8`, step-graph filter, `--pows fine=1,op=1 --obs-pow 0.3 --lag 8`); the same
filter without step order and operation input (`--pows fine=1 --no-order`); the ensemble of the three
`mhfulldelay8` networks with the filter; exact-class accuracy with the true primitive given (`mhfull`,
`--decoder hier --oracle coarse`); enrolment: final system without and with the annotated session, both
scored on the six recordings the enrolment runs score (P02_R01, P05_R01-R03, P06_R01, P07_R01).

**Reported.** Frame accuracy, macro-F1, F1@10, F1@50, edit score, verb and object accuracy: mean and
standard deviation over the three seeds, and for the comparisons the number of the four workers on which a
method is ahead. Primary comparison: final system (1.07 s late) against the flat baseline (no delay) on
frame accuracy, F1@50 and edit score. All rows are reported whatever they show; the cross-validated tables
stay as they are, and the paper states the held-out numbers next to them.
