"""Round 5 test B: how much hand state can be inferred from the 21 body joints?

On the 15 raw-BVH recordings (8 subjects), leave-one-subject-out:
  targets per hand: palm orientation (palm frame from Hand, InHandIndex, InHandPinky; 9 dims, world
  axes like the body features), finger articulation (15 finger joints in the palm frame; 45 dims),
  and two speeds (palm angular speed, articulation speed);
  inputs: the model's causal per-frame body features plus causal EMAs over ~1 s and ~4 s.
Reports variance-weighted out-of-subject R^2 for ridge and an MLP, and a linear classification probe
(frame macro-F1 / target-class F1) with body features vs body + true hand targets vs body + MLP-predicted
hand targets.

Run from the repo root: PYTHONPATH=src python outputs/tas/r5/hand_probe.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
from tas_causal import BG, NUM_CLASSES, TARGET_CLASS_IDS, frame_features  # noqa: E402
from har.prepare_data import BODY_JOINTS  # noqa: E402

DECIM = 2
CACHE = Path("data/tas_cache_bvh")
OUT = Path("outputs/tas/r5/hand_probe.json")
FINGER = ("Thumb1", "Thumb2", "Thumb3", "Index1", "Index2", "Index3", "Middle1", "Middle2", "Middle3",
          "Ring1", "Ring2", "Ring3", "Pinky1", "Pinky2", "Pinky3")


def ema(x, a):
    out = np.empty_like(x)
    acc = x[0]
    for t in range(len(x)):
        acc = a * x[t] + (1 - a) * acc
        out[t] = acc
    return out


def recording(path):
    z = np.load(path)
    names, parents, pos = [str(n) for n in z["names"]], list(z["parents"]), z["pos"].astype(np.float32)
    keep = [names.index(n) for n in BODY_JOINTS]
    kept_parent = []
    for j in keep:
        p = parents[j]
        while p >= 0 and p not in keep:
            p = parents[p]
        kept_parent.append(keep.index(p) if p >= 0 else keep.index(j))
    x = frame_features(pos[:, keep], 1, keep.index(names.index("Hips")), kept_parent, DECIM)
    x = np.concatenate([x, ema(x, 1 / 15), ema(x, 1 / 60)], 1)
    p = pos[::DECIM]
    tgt = {"orient": [], "artic": [], "speed": []}
    for side in ("Right", "Left"):
        H = p[:, names.index(f"{side}Hand")]
        u = p[:, names.index(f"{side}InHandIndex")] - H
        v = p[:, names.index(f"{side}InHandPinky")] - H
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
        n = np.cross(u, v)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        w = np.cross(n, u)
        R = np.stack([u, w, n], 2)  # (T, 3, 3), columns = palm axes in world coordinates
        F = p[:, [names.index(f"{side}Hand{f}") for f in FINGER]] - H[:, None]
        art = np.einsum("tji,tkj->tki", R, F).reshape(len(p), -1)  # R^T (finger - hand)
        tgt["orient"].append(R.reshape(len(p), 9))
        tgt["artic"].append(art)
        rs = np.linalg.norm(np.diff(R.reshape(len(p), 9), axis=0, prepend=R[:1].reshape(1, 9)), axis=1)
        asp = np.linalg.norm(np.diff(art, axis=0, prepend=art[:1]), axis=1)
        tgt["speed"].append(np.stack([rs, asp], 1))
    y = z["gt"][::DECIM]
    y = np.where(y < 0, BG, y)
    return x, {k: np.concatenate(v, 1) for k, v in tgt.items()}, y


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def main():
    t0 = time.time()
    recs = sorted(p.stem for p in CACHE.glob("*.npz"))
    data = {r: recording(CACHE / f"{r}.npz") for r in recs}
    subj = sorted({r[:3] for r in recs})
    print(len(recs), "recordings,", subj, flush=True)
    keys = ("orient", "artic", "speed")
    preds = {m: {k: {} for k in keys} for m in ("ridge", "mlp")}
    for s in subj:
        tr = [r for r in recs if r[:3] != s]
        te = [r for r in recs if r[:3] == s]
        X = np.concatenate([data[r][0] for r in tr])
        sx = StandardScaler().fit(X)
        Xs = sx.transform(X)
        for k in keys:
            Y = np.concatenate([data[r][1][k] for r in tr])
            sy = StandardScaler().fit(Y)
            Ys = sy.transform(Y)
            ridge = Ridge(alpha=10.0).fit(Xs, Ys)
            sub = np.random.default_rng(0).choice(len(Xs), min(len(Xs), 40000), replace=False)
            mlp = MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, early_stopping=True, max_iter=60, random_state=0).fit(Xs[sub], Ys[sub])
            for r in te:
                xs = sx.transform(data[r][0])
                preds["ridge"][k][r] = sy.inverse_transform(ridge.predict(xs))
                preds["mlp"][k][r] = sy.inverse_transform(mlp.predict(xs))
        print(s, "regression done", round(time.time() - t0), "s", flush=True)
    out = {"recordings": recs, "r2": {}}
    for m in preds:
        for k in keys:
            Y = np.concatenate([data[r][1][k] for r in recs])
            P = np.concatenate([preds[m][k][r] for r in recs])
            # Per-dimension standardised R^2, averaged (scale-free across joints).
            sd = Y.std(0) + 1e-9
            out["r2"][f"{m} {k}"] = r2(Y / sd, P / sd)
            print(f"R2 {m:5s} {k:6s} {out['r2'][f'{m} {k}']:.3f}", flush=True)
    # Linear classification probe: does (true / predicted) hand state add information?
    out["cls"] = {}
    for name in ("body", "body+true_hand", "body+mlp_hand"):
        yt_all, yp_all = [], []
        for s in subj:
            def feat(r):
                x = data[r][0]
                if name == "body+true_hand":
                    x = np.concatenate([x] + [data[r][1][k] for k in keys], 1)
                elif name == "body+mlp_hand":
                    x = np.concatenate([x] + [preds["mlp"][k][r] for k in keys], 1)
                return x
            tr = [r for r in recs if r[:3] != s]
            te = [r for r in recs if r[:3] == s]
            # body+mlp_hand: every recording's hand features are its own out-of-subject predictions.
            X = np.concatenate([feat(r) for r in tr])
            y = np.concatenate([data[r][2] for r in tr])
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(max_iter=300, C=0.1, class_weight="balanced").fit(sc.transform(X), y)
            for r in te:
                yt_all.append(data[r][2])
                yp_all.append(clf.predict(sc.transform(feat(r))))
        yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
        pc = f1_score(yt, yp, labels=np.arange(NUM_CLASSES + 1), average=None, zero_division=0)
        out["cls"][name] = {"macro_f1": float(pc.mean()), "target_f1": float(np.mean([pc[c] for c in TARGET_CLASS_IDS])),
                            "per_class": pc.tolist()}
        print(f"cls {name:16s} macroF1={pc.mean():.3f} target={np.mean([pc[c] for c in TARGET_CLASS_IDS]):.3f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
