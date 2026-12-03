# Overleaf ablation integration — 5 September 2026

Edited `root.tex` directly in [the existing Overleaf project](https://www.overleaf.com/project/6a6cbd6a7390c04306c67928) at the user's request.

- Added Results subsection V-E, Controlled Component Ablation, with four tables (VII–X): fusion components, matched output-decoder removal, three independently trained backbone pairs, and expert-removal refits.
- Updated the limitations paragraph to distinguish the original single-backbone results from the new three-backbone sensitivity analysis; added reproducibility details and a conclusion paragraph.
- Preserved the existing collaborator revisions and highlighted text. The whole source was checked against the captured original immediately before editing, and the editor contents after insertion matched the intended source exactly.
- Independent read-only Codex review found no blocking numerical or scientific issues against `docs/component_ablation_20260904.md` and `docs/followup_ablations_20260904.md`.
- Overleaf compiled successfully: zero errors, one pre-existing warning (`Command \\showhyphens has changed.`), no added layout warnings. The compiled draft is 11 pages, previously 9. Visually inspected all four added tables on pages 8–9 and the updated conclusion on page 10.

The adjacent `.tex` file contains the inserted subsection. Overleaf is the edited manuscript for this task; the repository's other manuscript versions were not synchronized or overwritten. The results remain exploratory development evidence, with calibration checkpoint selection and different target-F1 definitions explicitly disclosed.

## Layout revision requested after screenshot review

Revisited the supplied Tsai et al. paper, Section 4.5 and Tables 4–6, using its compact component explanations and short ruled-table captions as the layout reference. Shortened repetitive prose and captions, grouped the baseline/fixed-weight/reduced-component rows, removed doubled punctuation in run-in headings, and scoped widow, orphan, and broken-word page-break protection to the ablation section. All numerical table entries and the material evaluation limitations were retained. Clarified that unrestricted averaging is compared with family-constrained mixing at the same weight.

A second independent review checked the shortened scientific interpretation. The revised draft compiles with zero errors and the same pre-existing warning; it is now 10 pages. The previously stranded word is eliminated, and all four ablation tables fit on page 8. The adjacent `.tex` reflects the revised subsection.
