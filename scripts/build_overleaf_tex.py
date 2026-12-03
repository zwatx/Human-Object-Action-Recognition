#!/usr/bin/env python3
"""Flatten the current paper into a paste-ready ieeeconf main.tex."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "docs" / "paper" / "latex"
OUTPUTS = (LATEX / "overleaf_main.tex", LATEX / "root.tex")

SECTIONS = [
    "sec/0_abstract.tex",
    "sec/1_intro_related.tex",
    "sec/2_protocol.tex",
    "sec/3_results.tex",
    "sec/4_discussion.tex",
    "sec/5_reproducibility.tex",
    "sec/6_conclusion.tex",
]

SECTION_TITLES = {
    "Introduction": "INTRODUCTION",
    "Related Work": "RELATED WORK",
    "Evidence Boundary and Evaluation Design": "EVIDENCE BOUNDARY AND EVALUATION DESIGN",
    "Method": "METHOD",
    "Results": "RESULTS",
    "Discussion and Limitations": "DISCUSSION AND LIMITATIONS",
    "Reproducibility and Ethics": "REPRODUCIBILITY AND ETHICS",
    "Conclusion": "CONCLUSION",
}

HEADER = r"""%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Paste-ready main file for the supplied ieeeconf class.
% Required Overleaf files:
%   ieeeconf.cls
%   fig/hrc_objective.pdf
%   fig/protocol_comparison.pdf
%   fig/model_schematic.pdf
%   fig/control_results.pdf

\documentclass[letterpaper,10pt,conference]{ieeeconf}

\IEEEoverridecommandlockouts
\overrideIEEEmargins

\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{microtype}
\usepackage{multirow}
\usepackage{tabularx}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}

\graphicspath{{fig/}}
\urlstyle{same}
\frenchspacing
\raggedbottom
\setlength{\emergencystretch}{1em}

\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\providecommand{\doi}[1]{doi: \href{https://doi.org/#1}{#1}}

\title{\LARGE \bf
Fine-Grained Human--Object--Action Recognition for Human--Robot Collaboration:\\
Controlled Skeleton--Appearance Fusion
}

\author{Zachary Wilson, Ci-Jyun (Polar) Liang, and Fanru Gao}

\hypersetup{
  pdftitle={Fine-Grained Human-Object-Action Recognition for Human-Robot Collaboration: Controlled Skeleton-Appearance Fusion},
  pdfauthor={Zachary Wilson, Ci-Jyun (Polar) Liang, Fanru Gao}
}

\begin{document}

\maketitle
\thispagestyle{empty}
\pagestyle{empty}

"""

FOOTER = r"""

\end{document}
"""


def read_body() -> str:
    body = "\n\n".join((LATEX / section).read_text().strip() for section in SECTIONS)
    for source, replacement in SECTION_TITLES.items():
        body = body.replace(rf"\section{{{source}}}", rf"\section{{{replacement}}}")
    return body


def citation_order(body: str) -> list[str]:
    keys: list[str] = []
    for match in re.finditer(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", body):
        for key in match.group(1).split(","):
            key = key.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def bibliography_entries() -> dict[str, str]:
    bbl = (LATEX / "main.bbl").read_text()
    start = bbl.index(r"\begin{thebibliography}")
    end = bbl.index(r"\end{thebibliography}", start)
    bibliography = bbl[start:end]
    matches = list(
        re.finditer(
            r"\\bibitem(?:\[[^\n]*\])?\{([^}]+)\}",
            bibliography,
        )
    )
    entries: dict[str, str] = {}
    for index, match in enumerate(matches):
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(bibliography)
        block = bibliography[match.start():block_end].strip()
        block = re.sub(r"\\bibitem(?:\[[^\n]*\])?\{([^}]+)\}", r"\\bibitem{\1}", block, count=1)
        entries[match.group(1)] = block
    return entries


def inline_bibliography(body: str) -> str:
    order = citation_order(body)
    entries = bibliography_entries()
    missing = [key for key in order if key not in entries]
    unused = [key for key in entries if key not in order]
    if missing:
        raise RuntimeError(f"citations missing from main.bbl: {missing}")
    if unused:
        raise RuntimeError(f"uncited entries remain in main.bbl: {unused}")
    ordered_blocks: list[str] = []
    for key in order:
        ordered_blocks.append(entries[key])
    blocks = "\n\n".join(ordered_blocks)
    return "\\begin{thebibliography}{99}\n\n" + blocks + "\n\n\\end{thebibliography}"


def main() -> None:
    body = read_body()
    bibliography = inline_bibliography(body)
    output = HEADER + body + "\n\n" + bibliography + FOOTER
    output.encode("ascii")
    for output_path in OUTPUTS:
        output_path.write_text(output)
        print(f"Wrote {output_path.relative_to(ROOT)} ({len(output.splitlines())} lines)")


if __name__ == "__main__":
    main()
