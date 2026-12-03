# Venue-neutral LaTeX manuscript

This directory contains a two-column, letter-paper research preprint for the
evidence-gated HAR study. It deliberately avoids conference branding,
submission identifiers, venue-specific page limits, and proprietary class
files so it can be adapted to a target venue later without changing the
scientific content.

## Build

The manuscript uses standard TeX Live packages and three deterministic vector
figures generated with Matplotlib from the paper's evidence files.

```sh
cd docs/paper/latex
make figures
make
make check
```

The equivalent LaTeX sequence is:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Overleaf can compile this directory with `main.tex` as the root document and
pdfLaTeX as the compiler. Generate the figure PDFs locally before uploading;
Overleaf does not need Matplotlib.

## Validation

`make check` verifies source structure, citation coverage, cross-references,
author and affiliation metadata, figure presence, evidence-backed numerical
claims, embedded fonts, and unresolved build warnings. The checker does not
impose a venue page limit.
