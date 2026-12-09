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

## Restart before any held-out number was seen

The first launch was stopped by hand after about 100 minutes. The three baseline trainings (`r7h_flat`,
seeds 0-2) had finished. The three `r7h_mhfull` trainings were at epoch 24 of 40 and had written no
prediction and no score. No prediction had been decoded, and no held-out score had been read: the baseline
training logs end with a score line, which nobody looked at.

**Cause.** With `--crop 0` the speed augmentation gives every batch a different length. The Mac's GPU
backend (MPS) keeps a compiled graph for every input shape, so each of the three parallel trainings grew
to 73 GB and the machine ran out of memory. The cross-validated whole-recording runs were trained on CUDA,
where this does not happen.

**Change.** `scripts/tas_fine.py` now pads a whole-recording batch to a multiple of 512 frames. The network
is causal and has no normalisation layer, and padded frames are masked in the loss, so the loss and its
gradients are the same as before. Check on a development fold, CPU, dropout off: the same loss after two
updates, predictions equal up to float16 rounding. With dropout the masks are drawn for a different shape,
so runs are not bit-identical to unpadded ones. Memory now stays at 9 GB.

**What is kept and what is repeated.** The three finished baseline runs are kept as they are. The claims of
the three unfinished runs were removed, and these runs start again with the same seeds and arguments.
`run_heldout.sh` skips finished trainings and runs one training at a time instead of three. Everything
else in this protocol stands.

## Outcome

The run finished on 2026-12-08 without a further fault: 12 trainings (the three baseline runs from the first
launch, nine from the restart), 25 decodes, memory near 9 GB throughout. Nothing was repeated or changed after
the first score was read. All rows are in `logs/heldout_tables.txt` (printed by `heldout_tables.py` from
`eval_heldout/`) and in the README.

Primary comparison, final system (1.07 s late) against the flat baseline (no delay), mean of three seeds:
frame accuracy 62.9 against 57.0, F1@50 54.3 against 39.5, edit score 58.5 against 47.6; ahead on four of four
workers in each (per-worker differences +5.6, +13.5 and +9.3).

Deviations from the plan above: the restart described in the previous section; trainings ran one at a time
instead of three in parallel. The paper's main table carries six of the rows; the README carries all of them.
