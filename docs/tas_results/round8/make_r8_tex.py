"""Generate Round 8 LaTeX tables and exact verified log from outputs/tas/r8_* and outputs/tas/r7/eval.

Usage: python3 make_r8_tex.py OUT_TEX_DIR OUT_LOG
Matches Round 7's make_tex.py conventions exactly: np.std(..., ddof=0) over 3 seeds and
by_subject averaging per-recording metrics within each worker (rec[:3]).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TAS = Path("outputs/tas")
R7_EV = TAS / "r7/eval"
OUT = Path(sys.argv[1])
OUT_LOG = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
OUT_LOG.parent.mkdir(parents=True, exist_ok=True)

KEYS = [
    ("fine", "frame_accuracy", 100),
    ("fine", "frame_macro_f1", 100),
    ("fine", "f1_50", 100),
    ("fine", "edit_score", 1),
    ("factor", "object_accuracy", 100),
]


def load_r8(prefix, mode):
    return [json.loads((TAS / f"{prefix}_s{s}" / f"dec_{mode}.json").read_text()) for s in range(3)]


def load_r7(pattern):
    return [json.loads((R7_EV / f"{pattern.format(s=s)}.json").read_text()) for s in range(3)]


def fmt(vals):
    m = float(np.mean(vals))
    if len(vals) == 1:
        return f"{m:.1f}"
    return f"{m:.1f}\\,{{\\scriptsize$\\pm${float(np.std(vals)):.1f}}}"


def fmt_plain(vals):
    m = float(np.mean(vals))
    if len(vals) == 1:
        return f"{m:.2f}"
    return f"{m:.2f} ± {float(np.std(vals)):.2f}"


def by_subject_dec(runs, key):
    acc = defaultdict(list)
    for r in runs:
        per = defaultdict(list)
        for rec, m in r["fine"]["by_recording"].items():
            per[rec[:3]].append(m[key])
        for s, v in per.items():
            acc[s].append(float(np.mean(v)))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def wins_dec(a_runs, b_runs, key):
    a = by_subject_dec(a_runs, key)
    b = by_subject_dec(b_runs, key)
    ws = sorted(a)
    n_win = sum(a[w] > b[w] for w in ws)
    diff = float(np.mean([a[w] - b[w] for w in ws]))
    return n_win, len(ws), diff


def row_cells(runs, keys=KEYS):
    return [fmt([r[g][k] * f for r in runs]) for g, k, f in keys]


log = []
def emit(s=""):
    print(s)
    log.append(s)


# --- Load benchmarks ---
bench_cpu = json.loads((TAS / "r8_bench/bench_cpu.json").read_text())["models"]
bench_gpu = json.loads((TAS / "r8_bench/bench_cuda.json").read_text())["models"]

emit("=== 1. STREAMING LATENCY BENCHMARK (T=4500 frames = 5 min at 15 Hz; GPU = RTX 4090) ===")
for arch in ("gru", "transformer", "mstcn", "mstcn_active"):
    c, g = bench_cpu[arch], bench_gpu[arch]
    step_c = f"{c['step_ms_per_frame']:.2f} ms/f" if "step_ms_per_frame" in c else "-"
    step_g = f"{g['step_ms_per_frame']:.2f} ms/f" if "step_ms_per_frame" in g else "-"
    diff_c = f" max_diff={c['step_max_diff']:.2e}" if "step_max_diff" in c else ""
    diff_g = f" max_diff={g['step_max_diff']:.2e}" if "step_max_diff" in g else ""
    emit(f"  {arch:14s}: params={c['params']:,}  CPU 5min={c['full_5min_ms']:.1f}ms (amort {c['ms_per_frame_batch']:.3f}ms/f, step {step_c}{diff_c})  GPU 5min={g['full_5min_ms']:.2f}ms (step {step_g}{diff_g})")

# --- Table: External Sequence Backbones (skeleton-only, 10 unseen workers, 3 seeds) ---
gru_raw, gru_g = load_r8("r8_gru", "raw"), load_r8("r8_gru", "graph")
tr_raw, tr_g = load_r8("r8_trans", "raw"), load_r8("r8_trans", "graph")
ms_raw, ms_g = load_r7("mhfulldelay8_s{s}_argmax"), load_r7("mhfulldelay8_s{s}_graph8")

emit("\n=== 2. EXTERNAL BACKBONE COMPARISON (3 SEEDS, SKELETON-ONLY) ===")
for name, r_raw, r_g in [
    ("Causal GRU", gru_raw, gru_g),
    ("Causal Transformer", tr_raw, tr_g),
    ("Causal MS-TCN (Multi-WD)", ms_raw, ms_g),
]:
    emit(f"  {name:26s} raw  : acc={fmt_plain([r['fine']['frame_accuracy']*100 for r in r_raw])} mF1={fmt_plain([r['fine']['frame_macro_f1']*100 for r in r_raw])} F50={fmt_plain([r['fine']['f1_50']*100 for r in r_raw])} ed={fmt_plain([r['fine']['edit_score'] for r in r_raw])} obj={fmt_plain([r['factor']['object_accuracy']*100 for r in r_raw])} op={fmt_plain([r['op']['frame_accuracy']*100 for r in r_raw])}")
    emit(f"  {name:26s} filt : acc={fmt_plain([r['fine']['frame_accuracy']*100 for r in r_g])} mF1={fmt_plain([r['fine']['frame_macro_f1']*100 for r in r_g])} F50={fmt_plain([r['fine']['f1_50']*100 for r in r_g])} ed={fmt_plain([r['fine']['edit_score'] for r in r_g])} obj={fmt_plain([r['factor']['object_accuracy']*100 for r in r_g])} op={fmt_plain([r['op']['frame_accuracy']*100 for r in r_g])}")

for other_name, other_g in [("Causal GRU", gru_g), ("Causal Transformer", tr_g)]:
    wa = wins_dec(ms_g, other_g, "frame_accuracy")
    wf = wins_dec(ms_g, other_g, "f1_50")
    we = wins_dec(ms_g, other_g, "edit_score")
    emit(f"  MS-TCN vs {other_name} (filt): acc {wa[0]}/{wa[1]} ({wa[2]*100:+.2f}), F1@50 {wf[0]}/{wf[1]} ({wf[2]*100:+.2f}), edit {we[0]}/{we[1]} ({we[2]:+.2f})")

tab_bb_lines = [
    r"Causal GRU (0.53\,s, raw) & 0.92M & 2.7 / 0.4 & " + " & ".join(row_cells(gru_raw)) + r" \\",
    r"\quad + filter (1.07\,s) & 0.92M & 2.7 / 0.4 & " + " & ".join(row_cells(gru_g)) + r" \\",
    r"Causal Transformer (0.53\,s, raw) & 0.66M & 510$^\dagger$ / 3.6$^\dagger$ & " + " & ".join(row_cells(tr_raw)) + r" \\",
    r"\quad + filter (1.07\,s) & 0.66M & 510$^\dagger$ / 3.6$^\dagger$ & " + " & ".join(row_cells(tr_g)) + r" \\",
    r"\midrule",
    r"Causal MS-TCN (0.53\,s, raw) & 1.29M & 30.6 / 6.9$^\dagger$ & " + " & ".join(row_cells(ms_raw)) + r" \\",
    r"\textbf{Causal MS-TCN + filter (1.07\,s)} & 1.29M & 30.6 / 6.9$^\dagger$ & " + " & ".join(row_cells(ms_g)) + r" \\",
]
(OUT / "tab_backbones.tex").write_text("\n".join(tab_bb_lines) + "\n")

# --- Table: Active Vision / Sparse Visual Glimpses (10 unseen workers, 3 seeds, 1.07s filtered) ---
def load_ev(prefix, shuf=False):
    suf = "eval_active_shuffle.json" if shuf else "eval_active.json"
    return [json.loads((TAS / f"{prefix}_s{s}" / suf).read_text())["rows"] for s in range(3)]


def get_ev_rows(ev_list, policy, tgt):
    out = []
    for rows in ev_list:
        hit = [r for r in rows if r["policy"] == policy and abs(r["target_budget"] - tgt) < 1e-6]
        assert len(hit) == 1, f"expected 1 row for {policy} {tgt}, got {len(hit)}"
        out.append(hit[0])
    return out


def ev_cells(rows, sec="filtered"):
    vals = [
        [r[sec]["frame_accuracy"] * 100 for r in rows],
        [r[sec]["frame_macro_f1"] * 100 for r in rows],
        [r[sec]["f1_50"] * 100 for r in rows],
        [r[sec]["edit_score"] for r in rows],
        [r[sec]["object_accuracy"] * 100 for r in rows],
    ]
    return [fmt(v) for v in vals]


def ev_wins(rows_a, rows_b, key="acc", sec="filtered"):
    ws = sorted(rows_a[0][sec]["by_worker"].keys())
    a = {w: float(np.mean([r[sec]["by_worker"][w][key] for r in rows_a])) for w in ws}
    b = {w: float(np.mean([r[sec]["by_worker"][w][key] for r in rows_b])) for w in ws}
    n_win = sum(a[w] > b[w] for w in ws)
    diff = float(np.mean([a[w] - b[w] for w in ws]))
    return n_win, len(ws), diff


pulse_ev = load_ev("r8_act_pulse", False)
pulse_sh = load_ev("r8_act_pulse", True)
decay_ev = load_ev("r8_act_decay", False)
decay_sh = load_ev("r8_act_decay", True)
trnorm_ev = load_ev("r8_act_trainnorm", False)

p0 = get_ev_rows(pulse_ev, "pi_entropy", 0.0)
p10_pi = get_ev_rows(pulse_ev, "pi_entropy", 0.10)
p15_pi = get_ev_rows(pulse_ev, "pi_act_entropy", 0.15)
p20_pi = get_ev_rows(pulse_ev, "pi_act_entropy", 0.20)
p20_ent = get_ev_rows(pulse_ev, "pi_entropy", 0.20)
p20_uni = get_ev_rows(pulse_ev, "uniform", 0.20)
p20_rnd = get_ev_rows(pulse_ev, "random", 0.20)
p50_pi = get_ev_rows(pulse_ev, "pi_act_entropy", 0.50)
p100 = get_ev_rows(pulse_ev, "pi_entropy", 1.0)
p10_sh = get_ev_rows(pulse_sh, "pi_entropy", 0.10)
p20_sh = get_ev_rows(pulse_sh, "pi_entropy", 0.20)
p50_sh = get_ev_rows(pulse_sh, "pi_entropy", 0.50)
p100_sh = get_ev_rows(pulse_sh, "pi_entropy", 1.0)
p05_fixed = get_ev_rows(pulse_ev, "entropy", 0.05)
p10_fixed = get_ev_rows(pulse_ev, "entropy", 0.10)
p20_fixed = get_ev_rows(pulse_ev, "entropy", 0.20)

d0 = get_ev_rows(decay_ev, "pi_entropy", 0.0)
d20_pi = get_ev_rows(decay_ev, "pi_act_entropy", 0.20)
d20_uni = get_ev_rows(decay_ev, "uniform", 0.20)
d100 = get_ev_rows(decay_ev, "pi_entropy", 1.0)
d100_sh = get_ev_rows(decay_sh, "pi_entropy", 1.0)

tn100 = get_ev_rows(trnorm_ev, "pi_entropy", 1.0)

always_g = load_r8("r8_act_always", "graph")
shuftr_g = load_r8("r8_act_shuftrain", "graph")
pulse_g = load_r8("r8_act_pulse", "graph")
pulse_noord = load_r8("r8_act_pulse", "noord")
pulse_ens = [json.loads((TAS / "r8_summary/pulse_ens_graph.json").read_text())]

emit("\n=== 3. ACTIVE VISION & VISUAL ATTRIBUTION CONTROLS (3 SEEDS, FILTERED 1.07s) ===")
for tag, rows in [
    ("Pulse 0% (camera off)", p0),
    ("Pulse 10% pi_entropy", p10_pi),
    ("Pulse 15% pi_act_entropy", p15_pi),
    ("Pulse 20% pi_act_entropy", p20_pi),
    ("Pulse 20% pi_entropy", p20_ent),
    ("Pulse 20% uniform", p20_uni),
    ("Pulse 20% random", p20_rnd),
    ("Pulse 50% pi_act_entropy", p50_pi),
    ("Pulse 100% aligned", p100),
    ("Pulse 10% test-shuffled RGB", p10_sh),
    ("Pulse 20% test-shuffled RGB", p20_sh),
    ("Pulse 50% test-shuffled RGB", p50_sh),
    ("Pulse 100% test-shuffled RGB", p100_sh),
    ("Pulse fixed-tau tgt=5%", p05_fixed),
    ("Pulse fixed-tau tgt=10%", p10_fixed),
    ("Pulse fixed-tau tgt=20%", p20_fixed),
    ("Decay 0% (camera off)", d0),
    ("Decay 20% pi_act_entropy", d20_pi),
    ("Decay 20% uniform", d20_uni),
    ("Decay 100% aligned", d100),
    ("Decay 100% test-shuffled RGB", d100_sh),
    ("TrainNorm-Decay 100% aligned", tn100),
]:
    act = float(np.mean([r["actual_budget"] for r in rows])) * 100
    emit(f"  {tag:30s} cam={act:5.1f}% | "
         f"acc {fmt_plain([r['filtered']['frame_accuracy']*100 for r in rows])} | "
         f"mF1 {fmt_plain([r['filtered']['frame_macro_f1']*100 for r in rows])} | "
         f"F50 {fmt_plain([r['filtered']['f1_50']*100 for r in rows])} | "
         f"ed {fmt_plain([r['filtered']['edit_score'] for r in rows])} | "
         f"obj {fmt_plain([r['filtered']['object_accuracy']*100 for r in rows])}")

emit("\n=== 4. PER-WORKER WIN COUNTS (ACTIVE VISION, 3 SEEDS, 10 WORKERS) ===")
for label, a, b in [
    ("Pulse 100% vs Pulse 0%", p100, p0),
    ("Pulse 20% pi_act_entropy vs Pulse 0%", p20_pi, p0),
    ("Pulse 20% pi_act_entropy vs Pulse 20% uniform", p20_pi, p20_uni),
    ("Pulse 20% pi_entropy vs Pulse 20% uniform", p20_ent, p20_uni),
    ("Pulse 20% pi_act_entropy vs Pulse 20% random", p20_pi, p20_rnd),
    ("Pulse 100% vs Pulse 100% test-shuffled", p100, p100_sh),
    ("Decay 20% pi_act_entropy vs Decay 0%", d20_pi, d0),
    ("Decay 20% pi_act_entropy vs Decay 20% uniform", d20_pi, d20_uni),
    ("Decay 100% vs Decay 0%", d100, d0),
]:
    wa = ev_wins(a, b, "acc")
    wm = ev_wins(a, b, "mF1")
    wf = ev_wins(a, b, "f1_50")
    emit(f"  {label:48s}: acc {wa[0]}/{wa[1]} ({wa[2]*100:+.2f}), mF1 {wm[0]}/{wm[1]} ({wm[2]*100:+.2f}), F50 {wf[0]}/{wf[1]} ({wf[2]*100:+.2f})")

wa_pg = wins_dec(pulse_g, ms_g, "frame_accuracy")
wm_pg = wins_dec(pulse_g, ms_g, "frame_macro_f1")
wf_pg = wins_dec(pulse_g, ms_g, "f1_50")
emit(f"  {'Pulse 100% (graph) vs Round 7 Multi-WD (graph)':48s}: acc {wa_pg[0]}/{wa_pg[1]} ({wa_pg[2]*100:+.2f}), mF1 {wm_pg[0]}/{wm_pg[1]} ({wm_pg[2]*100:+.2f}), F50 {wf_pg[0]}/{wf_pg[1]} ({wf_pg[2]*100:+.2f})")

ms_noord = load_r7("mhfulldelay8_s{s}_graph8free")
wa_pn = wins_dec(pulse_noord, ms_noord, "frame_accuracy")
wm_pn = wins_dec(pulse_noord, ms_noord, "frame_macro_f1")
wf_pn = wins_dec(pulse_noord, ms_noord, "f1_50")
emit(f"  {'Pulse 100% (noord) vs Round 7 Multi-WD (noord)':48s}: acc {wa_pn[0]}/{wa_pn[1]} ({wa_pn[2]*100:+.2f}), mF1 {wm_pn[0]}/{wm_pn[1]} ({wm_pn[2]*100:+.2f}), F50 {wf_pn[0]}/{wf_pn[1]} ({wf_pn[2]*100:+.2f})")
wa_sh0 = ev_wins(p100_sh, p0, "acc")
emit(f"  {'Pulse 100% test-shuffled vs Pulse 0%':48s}: acc {wa_sh0[0]}/{wa_sh0[1]} ({wa_sh0[2]*100:+.2f})")

emit("\n=== 4b. STEP-GRAPH ACTIVE-PULSE & ENSEMBLES (3 SEEDS, POOLED) ===")
for tag, ds in [
    ("Active-Pulse 100% (step-graph)", pulse_g),
    ("Active-Pulse 100% (order-free)", pulse_noord),
    ("Active-Pulse 3-seed ens (step-graph)", pulse_ens),
    ("Active-Pulse 3-seed ens (order-free)", [json.loads((TAS / "r8_summary/pulse_ens_noord.json").read_text())]),
    ("Shuffled-RGB Train 100% (step-graph)", shuftr_g),
    ("Always-On RGB 100% (step-graph)", always_g),
]:
    emit(f"  {tag:38s}: acc {fmt_plain([r['fine']['frame_accuracy']*100 for r in ds])} | mF1 {fmt_plain([r['fine']['frame_macro_f1']*100 for r in ds])} | F50 {fmt_plain([r['fine']['f1_50']*100 for r in ds])} | ed {fmt_plain([r['fine']['edit_score'] for r in ds])} | obj {fmt_plain([r['factor']['object_accuracy']*100 for r in ds])}")

emit("\n=== 4c. PER-CLASS F1 GAINS (PULSE 100% vs SHUFFLED-RGB TRAIN, STEP-GRAPH, 3 SEEDS) ===")
fine_names = pulse_g[0]["fine_classes"]
diffs = []
for i, cname in enumerate(fine_names):
    k = str(i)
    pf = float(np.mean([d["fine"]["per_class_f1"].get(k, 0.0) for d in pulse_g])) * 100.0
    sf = float(np.mean([d["fine"]["per_class_f1"].get(k, 0.0) for d in shuftr_g])) * 100.0
    diffs.append((pf - sf, pf, sf, cname))
diffs.sort(reverse=True)
for d, pf, sf, cname in diffs[:8]:
    emit(f"  {d:+6.1f}  (pulse {pf:5.1f} vs shuf {sf:5.1f})  {cname}")
for d, pf, sf, cname in diffs:
    if "Consult" in cname:
        emit(f"  {d:+6.1f}  (pulse {pf:5.1f} vs shuf {sf:5.1f})  {cname}")

emit("\n=== 5. CAMERA-OFF COLLAPSE (5-FOLD MEAN, RAW 0.53s, 3 SEEDS) ===")
for pref in ("r8_act_always", "r8_act_decay", "r8_act_pulse"):
    on_a, on_m, off_a, off_m = [], [], [], []
    for s in range(3):
        folds = json.loads((TAS / f"{pref}_s{s}/results.json").read_text())["folds"]
        on_a.append(float(np.mean([v["cam_on"]["fine"]["frame_accuracy"] * 100 for v in folds.values()])))
        on_m.append(float(np.mean([v["cam_on"]["fine"]["frame_macro_f1"] * 100 for v in folds.values()])))
        off_a.append(float(np.mean([v["cam_off"]["fine"]["frame_accuracy"] * 100 for v in folds.values()])))
        off_m.append(float(np.mean([v["cam_off"]["fine"]["frame_macro_f1"] * 100 for v in folds.values()])))
    emit(f"  {pref:16s} | ON acc {fmt_plain(on_a)} ({np.mean(on_a):.3f}), mF1 {fmt_plain(on_m)} ({np.mean(on_m):.3f}) | OFF acc {fmt_plain(off_a)} ({np.mean(off_a):.3f}), mF1 {fmt_plain(off_m)} ({np.mean(off_m):.3f}) | DROP acc {np.mean(off_a)-np.mean(on_a):+.2f}, mF1 {np.mean(off_m)-np.mean(on_m):+.2f}")

# Build tab_active.tex (1.07s filtered, 10 unseen workers, 3 seeds)
always_noord = load_r8("r8_act_always", "noord")
shuftr_noord = load_r8("r8_act_shuftrain", "noord")
pulse_ens_noord = [json.loads((TAS / "r8_summary/pulse_ens_noord.json").read_text())]

def row_cells_compact(runs, keys=KEYS):
    return [f"{float(np.mean([r[g][k] * f for r in runs])):.1f}" for g, k, f in keys]


def ev_cells_compact(rows, sec="filtered"):
    vals = [
        [r[sec]["frame_accuracy"] * 100 for r in rows],
        [r[sec]["frame_macro_f1"] * 100 for r in rows],
        [r[sec]["f1_50"] * 100 for r in rows],
        [r[sec]["edit_score"] for r in rows],
        [r[sec]["object_accuracy"] * 100 for r in rows],
    ]
    return [f"{float(np.mean(v)):.1f}" for v in vals]


tab_act_lines = [
    r"Skeleton only (\textsc{Multi-WD}) & 0 & " + " & ".join(row_cells_compact(ms_noord)) + r" \\",
    r"Shuffled-RGB train (ctrl) & 100 & " + " & ".join(row_cells_compact(shuftr_noord)) + r" \\",
    r"Always-on RGB (no dropout) & 100 & " + " & ".join(row_cells_compact(always_noord)) + r" \\",
    r"\midrule",
    r"\textsc{Active-Decay}, cam off & 0 & " + " & ".join(ev_cells_compact(d0)) + r" \\",
    r"\quad uniform (0.4\,Hz) & 20 & " + " & ".join(ev_cells_compact(d20_uni)) + r" \\",
    r"\quad uncertainty (\textsc{pi}, 0.4\,Hz) & 20 & " + " & ".join(ev_cells_compact(d20_pi)) + r" \\",
    r"\quad all live frames (2\,Hz) & 100 & " + " & ".join(ev_cells_compact(d100)) + r" \\",
    r"\midrule",
    r"\textsc{Active-Pulse}, cam off & 0 & " + " & ".join(ev_cells_compact(p0)) + r" \\",
    r"\quad uniform (0.4\,Hz) & 20 & " + " & ".join(ev_cells_compact(p20_uni)) + r" \\",
    r"\quad uncertainty (\textsc{pi}, 0.4\,Hz) & 20 & " + " & ".join(ev_cells_compact(p20_pi)) + r" \\",
    r"\quad \textbf{all live frames (2\,Hz)} & \textbf{100} & " + " & ".join(ev_cells_compact(p100)) + r" \\",
    r"\quad test shuffled RGB (ctrl) & 100 & " + " & ".join(ev_cells_compact(p100_sh)) + r" \\",
    r"\quad 3-seed ensemble$^\ast$ & 100 & " + " & ".join(row_cells_compact(pulse_ens_noord)) + r" \\",
]
(OUT / "tab_active.tex").write_text("\n".join(tab_act_lines) + "\n")

emit("\n=== 6. GENERATED LATEX TABLES ===")
emit("--- tab_backbones.tex ---")
emit("\n".join(tab_bb_lines))
emit("--- tab_active.tex ---")
emit("\n".join(tab_act_lines))

OUT_LOG.write_text("\n".join(log) + "\n")
print(f"\nWrote {OUT/'tab_backbones.tex'}, {OUT/'tab_active.tex'}, {OUT_LOG}")
