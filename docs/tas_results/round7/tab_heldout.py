"""Writes the held-out block of the paper's main table from round7/logs/heldout_tables.txt."""
import sys
names = {"Flat, crops (baseline)": r"\textsc{Flat} (baseline), crops",
         "Multi-W": r"\textsc{Multi-W}", "Multi-WD": r"\textsc{Multi-WD}",
         "Multi-WD + step-graph filter, 8-frame lag (final system)": r"\textbf{\textsc{Multi-WD} + filter, 8-frame lag (ours)}",
         "same, filter without step order or operation input": r"\quad filter without step order or operation input",
         "ensemble of the three final networks (one decode)": r"\quad ensemble of the three networks$^\ast$"}
def cell(v):
    if "±" in v:
        m, s = [t.strip() for t in v.split("±")]
        return rf"{m}\,{{\scriptsize$\pm${s}}}"
    return v
rows = []
for line in open(sys.argv[1], encoding="utf-8"):
    c = [t.strip() for t in line.strip().strip("|").split("|")]
    if len(c) == 10 and c[2] == "final (4)":
        rows.append(" & ".join([names[c[0]], c[1]] + [cell(v) for v in c[3:]]) + r" \\")
assert len(rows) == 6
print("\n".join(rows))
