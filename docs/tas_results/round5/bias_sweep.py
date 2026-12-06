"""Operating points: CUSUM(0.5, 0.5, bias) for the control, running normalisation and the combined model,
pooled over the 25 dev recordings (3-seed ensembles, same folds). Descriptive: compares models at matched
background false-positive rate; no setting is selected for a claim."""
import json, sys
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "outputs/tas/r5")
from screen_cmp import streams
from tas_decode import decode
from tas_causal import stream_metrics
K = ("frame_accuracy", "frame_macro_f1", "f1_50", "edit_score", "target_macro_f1", "background_false_positive_rate", "onset_latency_median_s")
arms = {"control": ("+".join(f"outputs/tas/s2d_ctrl_hold_s{s}" for s in range(3)),
                    "outputs/tas/s2_smooth03+outputs/tas/s2_smooth03_s1+outputs/tas/s2_smooth03_s2")}
for v in ("r5_rncausal", "r5_combo"):
    r = "+".join(f"outputs/tas/{v}_s{s}" for s in range(3)); arms[v] = (r, r)
out = {}
for name, (a, b) in arms.items():
    data, decim = streams(a, b)
    g = {r: v[0] for r, v in data.items()}
    for bias in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        p = {r: decode(v[1], np.zeros(len(v[1])), len(v[0]), "cusum", (0.5, 0.5, bias), decim) for r, v in data.items()}
        m = stream_metrics(g, p); out[f"{name} bias {bias}"] = {k: m[k] for k in K}
        print(f"{name:12s} bias {bias:4.2f} " + " ".join(f"{k[:10]}={m[k]:.4f}" for k in K), flush=True)
json.dump(out, open("outputs/tas/r5/bias_sweep.json", "w"), indent=1)
