# Post-Phase 6 assessment — are we done, what is left, and do we need a pivot?

> **Status 2026-07-04: superseded.** This is a dated snapshot; its "not done
> yet" items have since landed. Phase 7 ran and resolved Gate A per the
> pre-registered mapping (`docs/phase7_results.md`: fold Phase 6 in, InHARD
> reported as parity), and the paper draft, tables, and method figure are
> synced to the factorized final model (draft v2, `docs/paper/`). Current
> state lives in `docs/phase7_results.md` and `docs/paper/draft.md`.

*2026-07-03. This note compiles the project-status assessment after reading the
Phase 0-6 docs, the current paper draft, the saved run summaries, and the
working tree state.*

*Revised 2026-07-03 after review: the InHARD replication has a real
prerequisite (verb-family definition, see below), the Phase 5/6 commits were
moved ahead of paper edits (done), the advisor touchpoint was moved to the
front of the plan, and the replication now has pre-registered numeric gates in
`docs/phase7_plan.md`.*

## Bottom line

**The science is basically done for the current paper goal. The paper and repo
packaging are not done yet.**

Phase 4 already produced a statistically strong, publishable method result:
frozen hand-region DINOv2 fusion sharply reduced same-verb object confusion on
IKEA ASM while transferring directionally to InHARD. Phase 5 strengthened the
story with reporting fixes, a shuffled-RGB control, and paper assets. Phase 6
did not rescue a failing direction; it **improved an already successful one**
by addressing the main caveat from Phase 4.

The current state is therefore:

- **Science status:** strong enough to write up and submit.
- **Paper status:** not yet caught up to the strongest result.
- **Repo status:** not yet in a clean, committed, submission-ready state.

## What is complete

### 1. The core research direction worked

The project set out to test the claim that:

- skeleton carries the verb
- RGB appearance near the hands carries the noun/object
- a cheap frozen-embedding fusion can improve object-sensitive assembly action recognition

That claim is now well supported.

### 2. The evaluation discipline is in place

Phase 0 fixed the two biggest honesty risks:

- the leaky official InHARD split
- weak single-run, small-n per-class reporting

From there, the project consistently used:

- multi-seed reporting
- pooled object-confusion metrics
- paired McNemar tests
- cross-subject / cross-environment framing where needed

That is a big part of why the current result is believable.

### 3. The main alternative explanations were addressed

Phase 5 closed the obvious reviewer questions:

- the gain is not just added capacity
- the gain is not well explained as scene/background leakage
- the object-cue mechanism is visible in both metrics and qualitative failure analysis

### 4. Phase 6 improved the method rather than breaking the story

Phase 6's factorized / verb-protected fusion:

- improved IKEA top-1 from **63.0 to 66.9**
- improved macro-F1 from **0.373 to 0.394**
- improved pooled verb recall from **67.6 to 76.3**
- reduced pooled cross-verb errors from **19.5 to 14.8**
- still failed the shuffled-control mechanism check in the right way

The honest caveat is that same-verb confusion rose slightly from **7.2 to 8.3**
(mean 8.25), missing the pre-registered `<= 8.0%` gate by `0.25` points.

That is a real miss and should stay reported as such, but it is **not**
evidence that the direction failed or needs to be replaced.

## What is not done yet

### 1. The draft does not reflect the strongest method

The paper draft in `docs/paper/draft.md` is still fundamentally a Phase 4/5
paper:

- the abstract and method describe concat fusion as the final model
- the failure-analysis section still talks about verb protection as future work
- the generated tables in `docs/paper/tables.md` stop before Phase 6
- the paper assets are not yet updated to reflect the factorized head

So the strongest result currently exists in `docs/phase6_results.md`, not in
the paper itself.

### 2. The repo is not packaging-complete

Phase 5/6 code and docs are still uncommitted in the working tree. That means
the scientific story exists, but the repo is not yet cleanly staged as a
reviewable, reproducible milestone.

### 3. One high-value replication is still missing

If Phase 6 becomes the final method claim, the cleanest remaining experiment is:

- **run factorized fusion on InHARD xsubject for 3 seeds**

Why this matters:

- the draft currently leans on "identical recipe on both datasets"
- Phase 6 is only established on IKEA ASM right now
- this is a small, high-leverage experiment compared with starting a new line of work

One correction from review: this run is cheap in compute but **not
prerequisite-free**. The factorized head hard-requires a `verb_groups.json`
in the data directory, and none existed for InHARD. Because the family
definition is a researcher degree of freedom, it was derived mechanically from
the pre-registered Phase 0 evaluation groups (`VERB_GROUPS` in
`src/har/evaluate.py`) and frozen — with numeric gates — in
`docs/phase7_plan.md` *before* any training run.

If it helps on InHARD too, the final paper gets cleaner. If it does not, that
is still reportable and does not invalidate the IKEA result.

## What should we work on next

### Priority 1. Decide the paper framing

The main decision now is not "what model next?" It is:

- **Do we fold Phase 6 into the paper as the final method?**

My recommendation is **yes** — held as a *provisional* decision until the
InHARD factorized check lands, since the proposal's own Gate A makes the final
call depend on that outcome. Framing-invariant paper work can proceed in the
meantime; the abstract/method rewrite locks after Phase 7. The advisor should
see the Phase 6 scorecard note (`docs/advisor_note_phase6.md`) now, not at
handoff time, so the framing is not rewritten twice.

Reason:

- Phase 6 meaningfully improves the method
- it directly addresses the main Phase 4 caveat
- it preserves the same overall thesis
- not including it would leave the draft knowingly behind the repo

### Priority 2. Run the InHARD factorized check

This is the one experiment still worth spending time on before shifting mostly
to writing and packaging. It is now pre-registered as **Phase 7**
(`docs/phase7_plan.md`) with frozen verb families and numeric gates, matching
the discipline of every earlier phase.

Desired output:

- 3-seed InHARD xsubject factorized runs
- aggregation
- McNemar vs baseline and vs Phase 3 DINOv2 fusion
- a short results note (`docs/phase7_results.md`, gate scorecard first)

### Priority 3. Update the paper assets

Once the framing decision is made, the next major work is paper packaging:

- update `docs/paper/draft.md`
- extend `scripts/make_paper_tables.py`
- regenerate `docs/paper/tables.md`
- update figures/captions if needed
- make the method story consistent end to end

### Priority 4. Keep the repo clean as work lands

*(Reordered from the original draft: the Phase 5/6 backlog was committed on
2026-07-03, before paper edits — weeks of verified work should not sit
uncommitted while writing proceeds.)* Going forward:

- commit each milestone (plan docs, run artifacts' docs, paper edits) as its
  own reviewable unit
- keep docs/code/results provenance clean

## Where we can realistically end up

### Near-term realistic outcome

The most realistic strong outcome from the current state is:

- a solid paper centered on the method claim
- frozen hand-region embeddings reduce same-verb object confusion
- the factorized head restores the verb boundary without giving up the gain
- IKEA ASM provides the statistical proof
- InHARD provides the HRC-domain transfer result

That is already a coherent paper.

### Less realistic near-term outcome

What is **not** realistic in the same time window:

- turning this into a full online HRC deployment paper
- building a broad new architecture family
- adding detectors, new datasets, or streaming systems without bloating scope
- making a strong "production-ready robot perception" claim

Phase 1 already showed that trimmed-clip success does **not** automatically
translate to continuous-stream performance. That should remain a future-work
boundary unless the project is intentionally expanded.

## Do we need a big pivot?

**No.**

There is no evidence here that the project chose the wrong research direction.
The opposite is true:

- the main thesis worked
- the controls held up
- the failure mode was diagnosed clearly
- the follow-up architectural fix improved the result

The remaining risk is **execution risk**, not **scientific-direction risk**.
The danger now is not staying on the wrong path. The danger is:

- overbuilding
- delaying the paper while chasing optional improvements
- turning one clean story into three half-finished stories

## Recommended decision

The recommended path is:

1. Treat the project as **science-complete enough to ship**.
2. Commit the Phase 5/6 backlog first *(done 2026-07-03)*.
3. Send the advisor the Phase 6 scorecard note now; hold the fold-in decision
   as provisional-yes until Phase 7 lands.
4. Run the pre-registered Phase 7 InHARD factorized check.
5. Spend the bulk of remaining effort on writing, tables, figures, and repo
   hygiene.

## Explicitly defer

These should stay out of the critical path unless a reviewer or advisor
specifically demands them:

- temporal attention over crops
- new backbones
- detectors / box annotation pipelines
- new datasets
- streaming model development
- more seeds just to try to push the 8.3% gate under 8.0%
- broader refactors unrelated to the paper

## Final assessment

If the question is:

- **"Are we done with the science?"** Almost yes.
- **"Are we done with the paper?"** No.
- **"Do we need a big pivot?"** No.
- **"What should we do next?"** One last focused replication, then package the
  paper and repo cleanly.
