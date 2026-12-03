#!/usr/bin/env python3
"""Validate the venue-neutral LaTeX manuscript, evidence, and PDF."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "docs" / "paper" / "latex"
MAIN = LATEX / "main.tex"
BIB = LATEX / "main.bib"

SECTIONS = [
    "sec/0_abstract.tex",
    "sec/1_intro_related.tex",
    "sec/2_protocol.tex",
    "sec/3_results.tex",
    "sec/4_discussion.tex",
    "sec/5_reproducibility.tex",
    "sec/6_conclusion.tex",
]

FIGURE_PDFS = [
    "fig/hrc_objective.pdf",
    "fig/protocol_comparison.pdf",
    "fig/model_schematic.pdf",
    "fig/control_results.pdf",
]

EVIDENCE_FILES = {
    "historical": ROOT / "docs" / "paper" / "results_manifest.json",
    "representation": ROOT / "docs" / "phase38_results_manifest.json",
    "fusion": ROOT / "docs" / "paper" / "appearance_skeleton_screen_report.json",
    "visibility": ROOT
    / "docs"
    / "phase38_visibility_audit"
    / "visibility_context_repair_gate.json",
    "recovery": ROOT / "docs" / "model_recovery" / "evidence_ledger.json",
    "window_purity": ROOT
    / "docs"
    / "model_recovery"
    / "window30_vs45_label_purity.json",
    "learned_stacker": ROOT
    / "outputs"
    / "learned_merger_single_reviewer_20260731"
    / "report.json",
    "full_merger": ROOT
    / "outputs"
    / "full_class_merger_single_reviewer_20260731"
    / "report.json",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def strip_tex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        for index, character in enumerate(line):
            if character != "%":
                continue
            slash_count = 0
            cursor = index - 1
            while cursor >= 0 and line[cursor] == "\\":
                slash_count += 1
                cursor -= 1
            if slash_count % 2 == 0:
                line = line[:index]
                break
        lines.append(line)
    return "\n".join(lines)


def contains_number(text: str, value: float, decimals: int) -> bool:
    rendered = f"{value:.{decimals}f}"
    return rendered in text or (rendered.startswith("0.") and rendered[1:] in text)


def citation_keys(text: str) -> set[str]:
    found: set[str] = set()
    pattern = re.compile(r"\\cite(?:t|p|alp|author|year)?\*?(?:\[[^]]*\]){0,2}\{([^}]+)\}")
    for match in pattern.finditer(text):
        found.update(key.strip() for key in match.group(1).split(",") if key.strip())
    return found


def validate_source() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    required = [
        MAIN,
        LATEX / "preamble.tex",
        BIB,
        *[LATEX / item for item in SECTIONS],
        *[LATEX / item for item in FIGURE_PDFS],
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing LaTeX source: {path.relative_to(ROOT)}")
    if errors:
        return errors, warnings

    main_text = MAIN.read_text()
    section_text = "\n".join((LATEX / item).read_text() for item in SECTIONS)
    source_text = strip_tex_comments(main_text + "\n" + (LATEX / "preamble.tex").read_text() + "\n" + section_text)

    required_main_fragments = [
        r"\documentclass[10pt,twocolumn,letterpaper]{article}",
        "Zachary Wilson",
        "Ci-Jyun (Polar) Liang",
        "Fanru Gao",
        r"\bibliographystyle{plainnat}",
        r"\bibliography{main}",
    ]
    for fragment in required_main_fragments:
        if fragment not in main_text:
            errors.append(f"main.tex missing required preprint fragment: {fragment}")
    for forbidden in ("wacv", "OpenReview", "paper ID", "Applications Track"):
        if forbidden.lower() in main_text.lower():
            errors.append(f"main.tex retains venue-specific text: {forbidden}")
    for section in SECTIONS:
        if rf"\input{{{section[:-4]}}}" not in main_text:
            errors.append(f"main.tex does not input {section}")

    text_sources = [MAIN, LATEX / "preamble.tex", BIB, *[LATEX / item for item in SECTIONS]]
    for path in text_sources:
        try:
            path.read_text().encode("ascii")
        except UnicodeEncodeError:
            errors.append(f"non-ASCII source text: {path.relative_to(ROOT)}")

    brace_text = re.sub(r"\\[{}]", "", source_text)
    if brace_text.count("{") != brace_text.count("}"):
        errors.append(
            "unbalanced LaTeX braces: "
            f"{brace_text.count('{')} opening, {brace_text.count('}')} closing"
        )

    labels = set(re.findall(r"\\label\{([^}]+)\}", source_text))
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", source_text))
    missing_labels = sorted(refs - labels)
    if missing_labels:
        errors.append("references to missing labels: " + ", ".join(missing_labels))
    duplicates = sorted(label for label in labels if source_text.count(rf"\label{{{label}}}") > 1)
    if duplicates:
        errors.append("duplicate LaTeX labels: " + ", ".join(duplicates))

    bib_text = BIB.read_text()
    bib_keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)
    if len(bib_keys) < 17:
        errors.append(f"expected at least 17 bibliography entries, found {len(bib_keys)}")
    duplicate_bib = sorted({key for key in bib_keys if bib_keys.count(key) > 1})
    if duplicate_bib:
        errors.append("duplicate BibTeX keys: " + ", ".join(duplicate_bib))
    used_keys = citation_keys(section_text)
    missing_bib = sorted(used_keys - set(bib_keys))
    unused_bib = sorted(set(bib_keys) - used_keys)
    if missing_bib:
        errors.append("citations missing from main.bib: " + ", ".join(missing_bib))
    if unused_bib:
        warnings.append("uncited bibliography entries: " + ", ".join(unused_bib))

    for match in re.finditer(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", section_text):
        figure = (LATEX / match.group(1)).resolve()
        if not figure.is_file() or figure.stat().st_size == 0:
            errors.append(f"missing figure referenced by LaTeX: {match.group(1)}")

    lower_sections = section_text.lower()
    if "github.com/" in lower_sections:
        errors.append("manuscript exposes a repository URL")
    for internal_path in ("docs/", "scripts/", "outputs/", ".plans/"):
        if internal_path in section_text:
            errors.append(f"manuscript exposes an internal repository path: {internal_path}")
    if r"\paperTODO{" in section_text or re.search(r"\bTODO\b", section_text):
        errors.append("manuscript contains an unresolved TODO")

    # Check structural anchors here. Numerical claims and evidence scope are
    # validated separately, independent of editorial revisions to the prose.
    for label in ("fig:protocol-comparison", "eq:fallback", "tab:historical-results", "tab:controls"):
        if label not in labels:
            errors.append(f"missing manuscript label: {label}")

    return errors, warnings


def validate_evidence() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    missing = [path for path in EVIDENCE_FILES.values() if not path.is_file()]
    if missing:
        return [f"missing evidence source: {path.relative_to(ROOT)}" for path in missing], warnings

    section_text = "\n".join((LATEX / item).read_text() for item in SECTIONS)

    representation = load_json(EVIDENCE_FILES["representation"])
    probe = representation["benchmarks"]["b2_frozen_feature_probe"]
    if representation["protocol"]["protected_final_arrays_opened"] is not False:
        errors.append("representation manifest reports protected-final access")
    for value, decimals in (
        (probe["strongest_control_target_macro_f1"], 4),
        (probe["ordered_target_macro_f1"], 4),
        (probe["ordered_minus_strongest_control"], 4),
    ):
        if not contains_number(section_text, value, decimals):
            errors.append(f"representation metric missing from LaTeX: {value:.{decimals}f}")

    visibility = load_json(EVIDENCE_FILES["visibility"])
    visibility_gate = visibility["visibility_gate"]
    counts = visibility_gate["final_decision_counts"]
    if visibility_gate["passed"] is not False or visibility["object_lane"]["status"] != "stopped":
        errors.append("visibility evidence no longer records the object-lane stop")
    total = counts["yes"] + counts["no"] + counts["uncertain"]
    uncertain = r"(?:4|four)" if counts["uncertain"] == 4 else str(counts["uncertain"])
    visibility_sentence = (
        rf"{counts['yes']} of {total} online crops; {counts['no']} were not identifiable "
        rf"and {uncertain} remained uncertain"
    )
    if re.search(visibility_sentence, " ".join(section_text.split())) is None:
        errors.append("visibility counts in LaTeX disagree with the visibility receipt")

    fusion = load_json(EVIDENCE_FILES["fusion"])
    seeds = fusion["seeds"]
    if len(seeds) != 3 or fusion["acceptance_passed_all_seeds"] is not False:
        errors.append("fusion report does not contain the expected three-seed rejection")
    conditions = {
        "skeleton_only": "Skeleton only",
        "appearance_only": "Appearance only",
        "fused": "Aligned fusion",
        "within_recording_appearance_shuffle": "Within-recording shuffle",
        "wrong_object": "Wrong object",
        "forced_missing": "Forced missing",
    }
    means = {key: fmean(seed["reports"][key]["target_macro_f1"] for seed in seeds) for key in conditions}
    table = section_text.partition(r"\label{tab:primary-fusion}")[2].partition(r"\end{table}")[0]
    for condition, label in conditions.items():
        number = re.escape(f"{means[condition]:.4f}")
        if re.search(rf"(?m)^\s*{re.escape(label)}\s*&\s*\${number}(?=\$|\\pm)", table) is None:
            errors.append(f"fusion row {label!r} disagrees with the evidence")
    for seed in seeds:
        if seed["acceptance"]["passed"] is not False:
            errors.append(f"fusion seed {seed['seed']} is unexpectedly accepted")
        if seed["acceptance"]["checks"]["exact_missing_fallback"] is not True:
            errors.append(f"fusion seed {seed['seed']} failed exact fallback")
        if seed["reports"]["forced_missing"] != seed["reports"]["skeleton_only"]:
            errors.append(f"fusion seed {seed['seed']} forced-missing report drifted")

    recovery = load_json(EVIDENCE_FILES["recovery"])
    if recovery["protected_final_opened"] is not False:
        errors.append("recovery ledger reports protected-final access")
    if recovery["g1_window30_seed0"]["passed"] is not False:
        errors.append("window-30 recovery is no longer a negative result")
    if recovery["g1_window30_seed0"]["seeds_1_2_remain_locked"] is not True:
        errors.append("window-30 recovery no longer keeps seeds 1-2 locked")
    p14_deltas = [item["deltas"]["P14_target_macro_f1"] for item in recovery["true_s3"]["seed_results"]]
    window_deltas = recovery["g1_window30_seed0"]["deltas"]
    if len(p14_deltas) != 3 or any(delta >= 0 for delta in p14_deltas):
        errors.append("the joint–bone–velocity robustness claim drifted")
    if not window_deltas["P14_target_macro_f1"] < 0 < window_deltas["P13_target_macro_f1"]:
        errors.append("the shorter-window subject trade-off drifted")

    purity = load_json(EVIDENCE_FILES["window_purity"])["decision_fit"]["windows"]
    relative_reduction = (purity["45"]["mixed_action_rate"] - purity["30"]["mixed_action_rate"]) / purity["45"]["mixed_action_rate"]
    if not contains_number(section_text, 100 * relative_reduction, 1):
        errors.append("window-purity relative reduction missing from LaTeX")

    learned = load_json(EVIDENCE_FILES["learned_stacker"])
    learned_pooled = learned["pooled"]
    if learned["promotion_decision"]["promotion"] is not False:
        errors.append("learned stacker is unexpectedly promoted")
    if learned["protected_final_accessed"] is not False:
        errors.append("learned stacker reports protected-final access")
    if learned_pooled["learned"]["target_accuracy"] != learned_pooled["skeleton"]["target_accuracy"]:
        errors.append("the matched stacker target accuracy claim drifted")

    full_merger = load_json(EVIDENCE_FILES["full_merger"])
    decision = full_merger["promotion_decision"]
    if decision["promotion"] is not False or full_merger["protected_final_accessed"] is not False:
        errors.append("full-class merger evidence boundary changed")
    merger_metrics = full_merger["pooled"]
    target_gain = (merger_metrics["learned_full_class_merger"]["target_accuracy"]
                   - merger_metrics["original_skeleton_probabilities"]["target_accuracy"])
    if not 0 < target_gain < -decision["overall_accuracy_tradeoff_vs_skeleton"]:
        errors.append("full-class merger no longer records the claimed target/overall trade-off")

    try:
        from check_paper_results import check_generated_outputs

        historical_errors, _ = check_generated_outputs()
        errors.extend(f"historical evidence: {error}" for error in historical_errors)
    except (ImportError, OSError, ValueError) as exc:
        errors.append(f"could not validate historical paper evidence: {exc}")

    return errors, warnings


def find_bundled_tool(name: str) -> str | None:
    direct = shutil.which(name)
    if direct:
        return direct
    runtime = Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime" / "dependencies"
    candidates = {
        "pdfinfo": runtime / "native" / "poppler" / "poppler" / "bin" / "pdfinfo",
        "pdffonts": runtime / "native" / "poppler" / "poppler" / "bin" / "pdffonts",
        "pdftotext": runtime / "native" / "poppler" / "poppler" / "bin" / "pdftotext",
    }
    candidate = candidates.get(name)
    return str(candidate) if candidate and candidate.is_file() else None


def validate_build() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    pdf = LATEX / "main.pdf"
    bbl = LATEX / "main.bbl"
    log = LATEX / "main.log"

    missing_build = [path for path in (pdf, bbl, log) if not path.is_file()]
    if missing_build:
        message = "build artifacts not present: " + ", ".join(path.name for path in missing_build)
        warnings.append(message)
        return errors, warnings

    if pdf.stat().st_size > 50 * 1024 * 1024:
        errors.append(f"manuscript PDF exceeds 50 MB: {pdf.stat().st_size} bytes")

    log_text = log.read_text(errors="replace")
    for pattern, message in (
        (r"LaTeX Warning: There were undefined references", "LaTeX has undefined references"),
        (r"Citation `[^']+' .* undefined", "LaTeX has undefined citations"),
        (r"There were multiply-defined labels", "LaTeX has multiply defined labels"),
    ):
        if re.search(pattern, log_text):
            errors.append(message)
    overfull = [float(value) for value in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)]
    if overfull and max(overfull) > 3.0:
        errors.append(f"LaTeX has an overfull box of {max(overfull):.2f} pt")

    pdfinfo = find_bundled_tool("pdfinfo")
    if pdfinfo:
        result = subprocess.run([pdfinfo, str(pdf)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            errors.append(f"pdfinfo failed: {result.stderr.strip()}")
        else:
            author_line = next(
                (line for line in result.stdout.splitlines() if line.lower().startswith("author:")),
                "",
            ).lower()
            for author in ("zachary wilson", "ci-jyun (polar) liang", "fanru gao"):
                if author not in author_line:
                    errors.append(f"PDF metadata is missing author: {author}")
    else:
        warnings.append("pdfinfo unavailable; metadata was not checked")

    pdffonts = find_bundled_tool("pdffonts")
    if pdffonts:
        result = subprocess.run([pdffonts, str(pdf)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            errors.append(f"pdffonts failed: {result.stderr.strip()}")
        else:
            font_rows = result.stdout.splitlines()[2:]
            if not font_rows:
                errors.append("manuscript PDF contains no inspectable fonts")
            if any("Type 3" in row for row in font_rows):
                errors.append("manuscript PDF contains Type 3 fonts")
            if any(len(row.split()) >= 5 and row.split()[-5] != "yes" for row in font_rows):
                errors.append("manuscript PDF contains an unembedded font")
    else:
        warnings.append("pdffonts unavailable; font embedding was not checked")

    pdftotext = find_bundled_tool("pdftotext")
    if pdftotext:
        result = subprocess.run(
            [pdftotext, "-layout", str(pdf), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            errors.append(f"pdftotext failed: {result.stderr.strip()}")
        else:
            for author in ("zachary wilson", "ci-jyun (polar) liang", "fanru gao"):
                if author not in result.stdout.lower():
                    errors.append(f"manuscript PDF body is missing author: {author}")
        if "??" in result.stdout:
            errors.append("manuscript PDF contains unresolved cross-reference markers")
    else:
        warnings.append("pdftotext unavailable; rendered text was not checked")

    return errors, warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="skip evidence and PDF/build checks",
    )
    args = parser.parse_args()

    errors, warnings = validate_source()
    if not args.source_only:
        evidence_errors, evidence_warnings = validate_evidence()
        build_errors, build_warnings = validate_build()
        errors.extend(evidence_errors)
        errors.extend(build_errors)
        warnings.extend(evidence_warnings)
        warnings.extend(build_warnings)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        for error in errors:
            print("FAIL:", error)
        raise SystemExit(1)
    print(
        "PASS: venue-neutral source, citations, cross-references, figures, scientific boundaries"
        + ("" if args.source_only else ", and evidence")
    )


if __name__ == "__main__":
    main()
