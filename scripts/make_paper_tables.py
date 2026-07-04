"""Generate the paper's results tables from run reports (Phase 5 C1).

Reads per-seed report.json files and McNemar comparison JSONs; writes
markdown tables to docs/paper/tables.md. Numbers are never hand-typed:
rerunning this script after any report regeneration refreshes the tables.

Usage: PYTHONPATH=src .venv/bin/python scripts/make_paper_tables.py
"""

import json
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
# (dataset, model label, run dir pattern)
MAIN_ROWS = [
    ("InHARD (cross-subject)", "ST-GCN baseline", "outputs/phase0/xsubject_s{seed}"),
    ("InHARD (cross-subject)", "+ DINOv2 fusion", "outputs/phase3/xsubject_dinov2_s{seed}"),
    ("InHARD (cross-subject)", "+ factorized head (final)", "outputs/phase7/factorized_dinov2_s{seed}"),
    ("IKEA ASM (cross-env)", "ST-GCN baseline", "outputs/phase4/baseline_s{seed}"),
    ("IKEA ASM (cross-env)", "+ shuffled-RGB control", "outputs/phase5/shuffled_dinov2_s{seed}"),
    ("IKEA ASM (cross-env)", "+ DINOv2 fusion", "outputs/phase4/fusion_dinov2_s{seed}"),
    ("IKEA ASM (cross-env)", "+ factorized, shuffled ctrl", "outputs/phase6/factorized_shuffled_s{seed}"),
    ("IKEA ASM (cross-env)", "+ factorized head (final)", "outputs/phase6/factorized_dinov2_s{seed}"),
]
FAMILY_TRIPLES = [
    ("InHARD (cross-subject)", "outputs/phase0/xsubject_s{seed}", "outputs/phase3/xsubject_dinov2_s{seed}", "outputs/phase7/factorized_dinov2_s{seed}"),
    ("IKEA ASM (cross-env)", "outputs/phase4/baseline_s{seed}", "outputs/phase4/fusion_dinov2_s{seed}", "outputs/phase6/factorized_dinov2_s{seed}"),
]
MCNEMAR_FILES = [
    ("InHARD (cross-subject)", "outputs/phase3/mcnemar_xsubject_dinov2_vs_baseline.json"),
    ("InHARD factorized vs baseline", "outputs/phase7/mcnemar_factorized_vs_baseline.json"),
    ("InHARD factorized vs fusion", "outputs/phase7/mcnemar_factorized_vs_fusion.json"),
    ("IKEA ASM (cross-env)", "outputs/phase4/mcnemar_fusion_vs_baseline.json"),
    ("IKEA ASM shuffled ctrl vs baseline", "outputs/phase5/mcnemar_shuffled_vs_baseline.json"),
    ("IKEA ASM fusion vs shuffled ctrl", "outputs/phase5/mcnemar_fusion_vs_shuffled.json"),
    ("IKEA ASM factorized vs baseline", "outputs/phase6/mcnemar_factorized_vs_baseline.json"),
    ("IKEA ASM factorized vs fusion", "outputs/phase6/mcnemar_factorized_vs_fusion.json"),
    ("IKEA ASM factorized-shuffled vs baseline", "outputs/phase6/mcnemar_factorized_shuffled_vs_baseline.json"),
]


def load_reports(pattern):
    return [json.load(open(Path(pattern.format(seed=s)) / "report.json")) for s in SEEDS]


def ms(vals, scale=100.0, digits=1):
    vals = np.array(vals, dtype=float) * scale
    return f"{vals.mean():.{digits}f} ± {vals.std():.{digits}f}"


def macc(report):
    return float(np.mean([row["accuracy"] for row in report["per_class"]]))


def main_table(out):
    out.append("## Table 1 — Main results (3 seeds, mean ± population std)\n")
    out.append("| dataset | model | top-1 | mAcc | macro-F1 | verb recall | obj-acc \\| verb | same-verb conf. | cross-verb |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for dataset, model, pattern in MAIN_ROWS:
        reps = load_reports(pattern)
        pooled = [r["object_identity"]["pooled"] for r in reps]
        out.append(
            f"| {dataset} | {model} "
            f"| {ms([r['val_accuracy'] for r in reps])} "
            f"| {ms([macc(r) for r in reps])} "
            f"| {ms([r['macro_f1'] for r in reps], scale=1, digits=3)} "
            f"| {ms([p['verb_recall'] for p in pooled])} "
            f"| {ms([p['object_acc_given_verb'] for p in pooled])} "
            f"| {ms([p['object_confusion_rate'] for p in pooled])} "
            f"| {ms([p['cross_verb_rate'] for p in pooled])} |"
        )
    out.append("")


def family_table(out):
    out.append("## Table 2 — Per verb-family same-verb object confusion (3 seeds, mean ± population std)\n")
    out.append("| dataset | family | n | baseline conf. | concat conf. | factorized conf. | baseline obj-acc \\| verb | concat obj-acc \\| verb | factorized obj-acc \\| verb |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for dataset, base_pat, fus_pat, fac_pat in FAMILY_TRIPLES:
        base, fus, fac = load_reports(base_pat), load_reports(fus_pat), load_reports(fac_pat)
        families = [k for k in base[0]["object_identity"] if k != "pooled"]
        for fam in families:
            n = base[0]["object_identity"][fam]["n"]
            b = [r["object_identity"][fam] for r in base]
            f = [r["object_identity"][fam] for r in fus]
            c = [r["object_identity"][fam] for r in fac]
            out.append(
                f"| {dataset} | {fam} | {n} "
                f"| {ms([x['object_confusion_rate'] for x in b])} "
                f"| {ms([x['object_confusion_rate'] for x in f])} "
                f"| {ms([x['object_confusion_rate'] for x in c])} "
                f"| {ms([x['object_acc_given_verb'] for x in b])} "
                f"| {ms([x['object_acc_given_verb'] for x in f])} "
                f"| {ms([x['object_acc_given_verb'] for x in c])} |"
            )
    out.append("")


def mcnemar_table(out):
    out.append("## Table 3 — Paired McNemar tests (seed-0 pairs, exact binomial)\n")
    out.append("| comparison | test | n | rate A | rate B | b | c | p |")
    out.append("|---|---|---|---|---|---|---|---|")
    for label, path in MCNEMAR_FILES:
        rows = {r["name"]: r for r in json.load(open(path))["rows"]}
        for name, test in (("pooled", "exact label (pooled clips)"),
                           ("pooled_confusion_event", "same-verb confusion event"),
                           ("pooled_cross_verb_event", "cross-verb event")):
            if name not in rows:  # cross-verb event exists only in Phase 6+ comparisons
                continue
            r = rows[name]
            a_, b_ = (r["acc_a"], r["acc_b"])
            if name in ("pooled_confusion_event", "pooled_cross_verb_event"):
                a_, b_ = 1 - a_, 1 - b_  # report event rate, not its complement
            out.append(
                f"| {label} | {test} | {r['n']} | {100*a_:.1f} | {100*b_:.1f} "
                f"| {r['b']} | {r['c']} | {r['p_value']:.2g} |"
            )
    out.append("")


def main():
    out = [
        "# Results tables (generated)",
        "",
        "*Generated by `scripts/make_paper_tables.py` from run reports — do not edit numbers by hand.*",
        "*Rates in %. `b`/`c` are discordant-pair counts; for the confusion-event test they are*",
        "*clips entering / leaving same-verb confusion.*",
        "",
    ]
    main_table(out)
    family_table(out)
    mcnemar_table(out)
    dest = Path("docs/paper/tables.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
