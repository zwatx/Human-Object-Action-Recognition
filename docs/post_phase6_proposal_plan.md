# Proposal plan — from Phase 6 result to submission-ready paper

> **Status 2026-07-04: Stages 1–2 complete ahead of schedule.** Phase 7 ran
> and missed only gate 2 (`docs/phase7_results.md`); the pre-registered
> decision mapping resolved Gate A to **fold Phase 6 in** (case 2), and the
> draft, tables, and method figure are synced to the factorized final model.
> Remaining work is Stage 3: advisor sign-off (`docs/advisor_note_phase6.md`),
> final review cycles, and polish — no new experiments.

*2026-07-03. This is a scoped proposal-style plan for the next stretch of work
after Phase 6. It is intentionally narrow: the goal is to convert the current
research result into a clean, defensible submission without unnecessary new
scope.*

*Revised 2026-07-03 after review. Four amendments: (1) the InHARD replication
is now pre-registered as Phase 7 with frozen verb families and falsifiable
numeric gates (`docs/phase7_plan.md`) — the original success criteria were
satisfiable by any outcome; (2) the Phase 5/6 commits moved ahead of paper
edits (done); (3) the advisor scorecard note moved from Stage 3 to Stage 1;
(4) the framing decision in Workstream 1 is provisional until Phase 7 lands,
because Gate A depends on its outcome. Calendar backstops added against the
WACV R2 deadline (2026-08-28).*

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

This decision is **provisional until Workstream 2 lands** — Gate A below makes
the final call depend on the InHARD outcome, so it cannot truly be locked
first. In the meantime: send the advisor the scorecard note
(`docs/advisor_note_phase6.md`) immediately, and restrict draft edits to
framing-invariant work (Phase 5 controls, reporting fixes, table plumbing).
The abstract/method rewrite waits for Phase 7.

#### Deliverable

- one short written decision note
- advisor scorecard note sent in Stage 1, not at handoff
- final paper claim locked when Phase 7 results land

#### Why this leads

Without at least the provisional decision, every later task is unstable:

- draft edits
- table generation
- figure updates
- discussion wording

### Workstream 2 — run the one last high-value experiment (Phase 7)

#### Objective

Check whether the Phase 6 factorized head also helps on InHARD xsubject.

#### Scope

Fully specified in `docs/phase7_plan.md` (pre-registered 2026-07-03, before
any training):

- verb families frozen mechanically from the Phase 0 evaluation groups
  (`data/processed_xsubject/verb_groups.json`; metric invariance verified)
- 3 seeds on InHARD xsubject with factorized fusion, identical recipe
- aggregate results
- paired McNemar vs baseline and Phase 3 DINOv2 fusion
- no shuffled control on InHARD (scope decision registered in the plan)

#### Success criteria

The original criteria in this section were satisfiable by any outcome and
were replaced. The binding criteria are the three numeric gates in
`docs/phase7_plan.md` (confusion ≤ 5.5%, cross-verb ≤ 6.6% or significantly
below fusion, top-1 ≥ 82.0% and not significantly below fusion), with a fixed
decision mapping from gate outcomes to the paper framing.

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
- report the gate-1 miss honestly: `8.3%` (mean 8.25) vs `<= 8.0%`
- emphasize the trade: slightly higher same-verb confusion than Phase 4 fusion,
  but much lower cross-verb error and higher top-1
- keep IKEA ASM as the statistically powered result
- keep InHARD as the HRC-domain transfer result

### Workstream 4 — keep the repo a reviewable milestone

#### Objective

Keep the tree focused, reviewable, and reproducible as new work lands.

*(Reordered on review: the Phase 5/6 backlog was committed 2026-07-03,
**before** paper edits — verified work should not sit uncommitted while
writing proceeds. This workstream is now continuous hygiene, not a final
cleanup pass.)*

#### Tasks

- commit each milestone (Phase 7 plan, run docs, paper edits) as its own
  reviewable unit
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

1. Commit the Phase 5/6 backlog *(done 2026-07-03)*.
2. Send the advisor scorecard note; hold provisional-yes on the framing.
3. Run the pre-registered Phase 7 InHARD replication.
4. Lock the framing per the Phase 7 decision mapping; update draft and tables.
5. Final review pass and advisor handoff.

## Proposed timeline (WACV R2 deadline: 2026-08-28)

### Stage 1 — immediate (by 2026-07-10)

- Phase 5/6 commits *(done)*
- advisor scorecard note sent
- verb families frozen + gates registered *(done, `docs/phase7_plan.md`)*
- Phase 7 runs executed and written up

### Stage 2 — writing (by 2026-07-31)

- write `docs/phase7_results.md`
- lock the framing per the decision mapping
- update table-generation logic
- revise the paper draft around the final method

### Stage 3 — packaging (August, buffer before 08-28)

- final review
- advisor review cycles / venue decision
- polish only; no new experiments

## Decision gates

### Gate A — should Phase 6 stay in the paper?

Default answer: **yes**.

Resolution is now mechanical: the Phase 7 decision mapping
(`docs/phase7_plan.md`) fixes what each gate outcome means for the framing.
Only reconsider outside that mapping if advisor feedback strongly prefers the
simpler Phase 4/5 version.

Note there is a middle path between "fold in" and "drop": if Phase 7's gate 3
fails, the paper reports factorized fusion on both datasets with concat fusion
as the cross-dataset recipe and the factorized head as an IKEA-specific
refinement — not a binary keep/drop.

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
