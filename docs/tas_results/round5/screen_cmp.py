"""Round 5 screen: paired comparison of a variant with the control on the 10 dev subjects.

Control: f1-f4 from s2d_ctrl_hold_s* (P13/P14 held out of training), calib from s2_smooth03* (trained on
the fit subjects); the variant runs used the same folds, seeds and flags. Reports per-seed raw means, the
3-seed ensemble (raw and frozen CUSUM(0.5, 0.5, 0)) and per-subject paired deltas.

Usage (repo root): PYTHONPATH=src python outputs/tas/r5/screen_cmp.py r5_anchor [r5_recnorm ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from tas_decode import decode, load  # noqa: E402
from tas_causal import stream_metrics  # noqa: E402

KEYS = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1",
        "background_false_positive_rate")
SEL = ("f1", "f2", "f3", "f4")
DECODERS = {"raw": ("argmax", ()), "cusum": ("cusum", (0.5, 0.5, 0.0))}


def streams(sel_run, cal_run):
    """rec -> (gt, prob15): f1-f4 from sel_run, calib from cal_run."""
    a, b = load(sel_run), load(cal_run)
    out = {r: v[:2] for f in SEL for r, v in a[f].items()}
    out.update({r: v[:2] for r, v in b["calib"].items()})
    # R5_SUBSET=bvh / nobvh: only recordings with / without a raw-BVH (hand) cache entry.
    bvh = {p.stem for p in Path("data/tas_cache_bvh").glob("*.npz")}
    subset = os.environ.get("R5_SUBSET")
    if subset:
        out = {r: v for r, v in out.items() if (r in bvh) == (subset == "bvh")}
    return out, a["_decim"]


def scored(data, decim, dec):
    g = {r: v[0] for r, v in data.items()}
    p = {r: decode(v[1], np.zeros(len(v[1])), len(v[0]), *DECODERS[dec], decim) for r, v in data.items()}
    return g, p


def summary(g, p):
    m = stream_metrics(g, p)
    subj = sorted({r[:3] for r in g})
    per = {s: stream_metrics({r: g[r] for r in g if r[:3] == s}, {r: p[r] for r in g if r[:3] == s}) for s in subj}
    return {k: m[k] for k in KEYS}, {s: {k: per[s][k] for k in KEYS} for s in subj}


def main():
    ctrl_sel = [f"outputs/tas/s2d_ctrl_hold_s{s}" for s in range(3)]
    ctrl_cal = ["outputs/tas/s2_smooth03", "outputs/tas/s2_smooth03_s1", "outputs/tas/s2_smooth03_s2"]
    arms = {"control": (ctrl_sel, ctrl_cal)}
    for v in sys.argv[1:]:
        runs = [f"outputs/tas/{v}_s{s}" for s in range(3)]
        arms[v] = (runs, runs)
    report = {}
    for name, (sel, cal) in arms.items():
        seeds = [streams(a, b) for a, b in zip(sel, cal)]
        per_seed = [summary(*scored(d, decim, "raw"))[0] for d, decim in seeds]
        ens, decim = streams("+".join(sel), "+".join(cal))
        report[name] = {"seed_raw_mean": {k: float(np.mean([m[k] for m in per_seed])) for k in KEYS}}
        for dec in DECODERS:
            pooled, per = summary(*scored(ens, decim, dec))
            report[name][f"ens_{dec}"] = {"pooled": pooled, "per_subject": per}
    print(f"{'arm':12s} {'view':10s} " + " ".join(f"{k[:10]:>10s}" for k in KEYS))
    for name, r in report.items():
        print(f"{name:12s} {'seed mean':10s} " + " ".join(f"{r['seed_raw_mean'][k]:10.4f}" for k in KEYS))
        for dec in DECODERS:
            print(f"{name:12s} {'ens ' + dec:10s} " + " ".join(f"{r[f'ens_{dec}']['pooled'][k]:10.4f}" for k in KEYS))
    for name in list(report)[1:]:
        for dec in DECODERS:
            a, b = report[name][f"ens_{dec}"]["per_subject"], report["control"][f"ens_{dec}"]["per_subject"]
            line = []
            for k in KEYS:
                d = [a[s][k] - b[s][k] for s in a]
                better = sum((x < 0) if "false" in k else (x > 0) for x in d)
                line.append(f"{k[:10]} {np.mean(d):+.4f} ({better}/{len(d)})")
            print(f"paired {name} - control, ens {dec}: " + "; ".join(line))
    with open(f"outputs/tas/r5/screen_cmp{'_' + os.environ['R5_SUBSET'] if os.environ.get('R5_SUBSET') else ''}.json", "w") as h:
        json.dump(report, h, indent=1)


if __name__ == "__main__":
    main()
