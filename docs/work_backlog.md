# Work Backlog

2026-07-02

This backlog reconstructs the work already completed in the repository into
reviewable, commit-sized slices. Each entry follows the required
`title: Description` format from the `github-commit-format` skill.

## Landed History

1. `feat: Add evaluation reports`
2. `docs: Add phase 1 gap summary`
3. `docs: Add phase 1 recommendations`
4. `chore: Add InHARD download helper`
5. `docs: Add roadmap document shell`
6. `docs: Add skeleton backbone review`
7. `docs: Add RGB fusion review`
8. `docs: Add optical flow critique`
9. `docs: Add object fusion review`
10. `docs: Add action state review`
11. `docs: Add secondary approach notes`
12. `docs: Add roadmap comparison table`
13. `docs: Add phase 0 roadmap plan`
14. `docs: Add roadmap references`
15. `docs: Complete roadmap document`
16. `feat: Add phase 0 run script`
17. `feat: Add run aggregation utility`
18. `feat: Add paired run comparison`
19. `docs: Add phase 0 evaluation summary`
20. `docs: Add phase 0 evaluation rules`
21. `chore: Ignore local agent files`
22. `feat: Add cross subject split`
23. `feat: Add pooled object identity metrics`
24. `feat: Add quick evaluation mode`
25. `docs: Add phase 2 summary to README`

## Current Working Tree Backlog

These entries break the uncommitted Phase 1 work into commit-sized chunks so it
can be staged or reviewed in smaller pieces.

1. `feat: Add progress targets to prepared dataset`
2. `feat: Save progress masks with train and val splits`
3. `feat: Add optional progress head to ST-GCN`
4. `refactor: Reuse shared ST-GCN feature extraction`
5. `feat: Add progress aware dataset loading`
6. `feat: Add masked progress regression loss`
7. `feat: Add class balanced training sampler`
8. `feat: Add logit adjusted classification loss`
9. `feat: Train multi task progress models`
10. `feat: Load progress head settings from run config`
11. `feat: Evaluate per frame progress predictions`
12. `feat: Plot representative progress curves`
13. `feat: Persist progress metrics in evaluation reports`
14. `feat: Add continuous stream evaluation harness`
15. `feat: Score online detection latency by threshold`
16. `feat: Plot stream timelines and threshold curves`
17. `feat: Automate Phase 1 control sweeps`
18. `feat: Automate progress head experiments`
19. `feat: Run stream evaluation from the Phase 1 script`
20. `docs: Add Phase 1 results summary`
21. `docs: Document imbalance control verdict`
22. `docs: Document progress head findings`
23. `docs: Document continuous stream evaluation results`
24. `docs: Add Phase 1 reproduction commands`

## Notes

- The landed-history section mirrors the repository's recent commit history.
- The working-tree section is a proposed commit backlog for the uncommitted
  Phase 1 changes currently in `src/har/`, `scripts/`, and `docs/`.
- Several entries could be squashed if fewer commits are preferred, but this
  split keeps each change easy to review.
