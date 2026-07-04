# Proposal plan — from Phase 6 result to submission-ready paper

*2026-07-03. This is a scoped proposal-style plan for the next stretch of work
after Phase 6. It is intentionally narrow: the goal is to convert the current
research result into a clean, defensible submission without unnecessary new
scope.*

## Goal

Convert the current Phase 0-6 work into a submission-ready paper and clean
repo milestone, using the strongest honest method story available.

## Recommended framing

The paper should be framed as:

- **pose carries the verb**
- **frozen hand-region appearance carries the noun/object**
- **late fusion reduces same-verb object confusion**
- **factorized / verb-protected fusion restores the verb boundary**

This keeps the project's central thesis intact while upgrading the final method
from Phase 4 concat fusion to the stronger Phase 6 factorized head.

## Proposed end state

By the end of this plan, the project should have:

- a consistent paper draft that includes the best current method
- generated tables that include the final reported rows
- one last focused replication on InHARD for the factorized head
- clean commits for the Phase 5/6 code, docs, and paper assets
- a submission-ready argument with honest caveats and no avoidable scope creep

## Workstreams

### Workstream 1 — lock the final paper story

#### Objective

Make an explicit decision on whether Phase 6 is the final method in the paper.

#### Recommendation

Use **Phase 6 factorized fusion as the final method** unless advisor feedback
strongly prefers the simpler Phase 4/5 story for narrative reasons.

#### Deliverable

- one short written decision note
- final paper claim agreed before further edits

#### Why this is first

Without this decision, every later task is unstable:

- draft edits
- table generation
- figure updates
- discussion wording

### Workstream 2 — run the one last high-value experiment

#### Objective

Check whether the Phase 6 factorized head also helps on InHARD xsubject.

#### Scope

Run:

- 3 seeds on InHARD xsubject with factorized fusion
- aggregate results
- paired McNemar vs baseline and Phase 3 DINOv2 fusion

#### Success criteria

At least one of the following happens:

- the factorized head improves or preserves the InHARD Phase 3 result
- the factorized head meaningfully reduces cross-verb behavior
- the result is neutral but cleanly reportable

#### Why this matters

This is the cheapest remaining experiment that materially strengthens the
paper. It closes the loop on the current "same recipe across both datasets"
story and reduces the chance that reviewers ask the first obvious follow-up
question.

### Workstream 3 — update the paper assets

#### Objective

Bring the draft and generated artifacts up to the real project state.

#### Required edits

- update `docs/paper/draft.md`
- update `scripts/make_paper_tables.py`
- regenerate `docs/paper/tables.md`
- update figure captions and method wording where needed

#### Sections likely needing revision

- title, if needed
- abstract
- contributions
- method
- results
- failure analysis
- limitations / future work
- reproducibility

#### Specific content changes

- replace "verb protection is future work" with the actual Phase 6 result
- report the gate-1 miss honestly: `8.2%` vs `<= 8.0%`
- emphasize the trade: slightly higher same-verb confusion than Phase 4 fusion,
  but much lower cross-verb error and higher top-1
- keep IKEA ASM as the statistically powered result
- keep InHARD as the HRC-domain transfer result

### Workstream 4 — clean the repo into a reviewable milestone

#### Objective

Turn the current working tree into a focused, reviewable, reproducible set of
changes.

#### Tasks

- inspect the working tree carefully
- group Phase 5/6 changes into reviewable commits
- keep code, docs, and paper-generation changes logically separated where possible
- preserve provenance between docs and saved artifacts

#### Deliverable

- clean diff
- clear commit history
- no hidden paper-only numbers

### Workstream 5 — final review and advisor handoff

#### Objective

Do one final quality pass before treating the paper branch as submission-ready.

#### Review pass should check

- claim discipline
- table/script consistency
- figure-caption honesty
- consistency between draft and saved results
- scope control
- future-work boundaries

#### Deliverable

- one advisor-ready draft
- one advisor-ready summary of what changed after Phase 4/5

## Priority order

1. Lock the paper framing decision.
2. Run the InHARD factorized replication.
3. Update the paper draft and generated tables.
4. Clean and commit the repo.
5. Do the final review pass.

## Proposed timeline

### Stage 1 — immediate

- confirm Phase 6 fold-in decision
- queue the InHARD factorized runs

### Stage 2 — after the runs finish

- write the InHARD Phase 6 note
- update table-generation logic
- revise the paper draft around the final method

### Stage 3 — packaging

- clean commits
- final review
- advisor handoff / venue decision

## Decision gates

### Gate A — should Phase 6 stay in the paper?

Default answer: **yes**.

Only reconsider if:

- the InHARD factorized result is actively damaging to the cross-dataset story
- advisor feedback strongly prefers the simpler Phase 4/5 version

### Gate B — do we expand scope beyond the current paper?

Default answer: **no**.

Only expand if:

- a reviewer/advisor specifically requires it
- the requested addition is cheap and directly strengthens the current claim

## Non-goals

The following are intentionally out of scope for this plan:

- temporal attention over crops
- new backbone families
- detector training / box annotation pipelines
- new datasets
- streaming-model development
- online deployment claims
- broad refactors
- extra seeds just to chase a cleaner gate pass

## Risks and mitigations

### Risk 1 — the paper story drifts from the repo again

Mitigation:

- update draft, table script, and results notes together
- generate numbers from scripts, not by hand

### Risk 2 — scope creep after Phase 6

Mitigation:

- keep the plan centered on one last replication plus packaging
- reject new architecture work unless it changes the paper decision

### Risk 3 — Phase 6 creates a messier story

Mitigation:

- present it as a two-stage result:
  baseline fusion exposes the cross-verb leak, factorized fusion closes it
- keep the tradeoff explicit instead of pretending all metrics improved at once

## Fallback if the plan has to simplify

If time or coordination gets tight, the minimum strong fallback is:

- keep the project centered on the already-valid Phase 4/5 paper story
- mention Phase 6 as late-breaking follow-up or future work
- submit the simpler paper rather than blocking on extra polish

That said, the recommended path is still to include Phase 6, because the repo
already contains the stronger method and results.

## Final recommendation

Do **not** pivot research direction.

Do **not** start a new systems branch.

Do one more focused replication, then put most effort into:

- paper synchronization
- table/figure generation
- repo cleanup
- final review

That is the highest-probability path from the current state to a strong,
honest submission.
