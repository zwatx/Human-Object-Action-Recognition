"""Labels only: online alignment of the TRUE meta-action event sequence to whole training executions (templates).
State = (training recording, position). Moves: advance, skip, insert (stay), switch to another execution at an
occurrence of the same step, leak. Compared with the first-order step model of order_diag.py."""
import sys
import numpy as np
sys.path.insert(0, "scripts")
import tas_causal as tc
import tas_fine as tf

recs = tc.dev_recordings()
labels, names = tf.load_labels("data/InHARD", "data/tas_cache", recs)
F = len(names)
named = np.array([n.startswith("Catch ") and n != "Catch component" for n in names])

def events(y):
    y = y[::2]
    key = np.where(y[:, 1] < 0, -1, y[:, 2] * F + y[:, 1])
    return [(k, int(y[a, 0])) for k, a, b in tf.runs_of(key) if k >= 0]

def run(p_skip=0.05, p_ins=0.05, p_sw=0.1, p_leak=0.005, own_weight=0.0, miss=1e-3, folds=tuple(tc.FOLDS)):
    hit = {k: [0, 0] for k in ("causal", "causal_pick", "op_causal")}
    for fold in folds:
        train, test = tf.fold_split(fold, recs, True)
        for rec in test:
            tmpl = [(events(labels[r]), 1.0) for r in train]
            tmpl += [(events(labels[r]), own_weight) for r in recs if r[:3] == rec[:3] and r != rec and own_weight]
            step = np.concatenate([[k for k, _ in s] for s, _ in tmpl])
            coarse = np.concatenate([[c for _, c in s] for s, _ in tmpl])
            w = np.concatenate([[wt] * len(s) for s, wt in tmpl])
            first = np.concatenate([[i == 0 for i in range(len(s))] for s, _ in tmpl])
            n = len(step)
            fine, op = step % F, step // F
            # index of the previous position inside the same template (-1 at a template start)
            prev1 = np.where(first, -1, np.arange(n) - 1)
            prev2 = np.where(first | np.r_[False, first[:-1]], -1, np.arange(n) - 2)
            uniq, inv = np.unique(step, return_inverse=True)
            # switch target weights: state j receives mass of all states whose step equals step[j-1]
            prev_step_idx = np.where(prev1 >= 0, inv[np.maximum(prev1, 0)], -1)
            ev = events(labels[rec])
            alpha = np.where(first, w, 0.0); alpha /= alpha.sum()
            pc, po = [], []
            for i, (k, c) in enumerate(ev):
                if i:
                    adv = np.where(prev1 >= 0, alpha[np.maximum(prev1, 0)], 0)
                    skp = np.where(prev2 >= 0, alpha[np.maximum(prev2, 0)], 0)
                    mass = np.bincount(inv, weights=alpha, minlength=len(uniq))
                    tgt = (prev_step_idx >= 0) * w
                    norm = np.bincount(prev_step_idx[prev_step_idx >= 0], weights=tgt[prev_step_idx >= 0], minlength=len(uniq))
                    sw = np.where(prev_step_idx >= 0, mass[np.maximum(prev_step_idx, 0)] * tgt / np.maximum(norm[np.maximum(prev_step_idx, 0)], 1e-12), 0)
                    opm = np.bincount(op, weights=alpha, minlength=7)
                    reach = opm[op] + np.where(op > 0, opm[np.maximum(op - 1, 0)], 0)
                    lk = reach * w; lk /= max(lk.sum(), 1e-12)
                    alpha = (1 - p_skip - p_ins - p_sw - p_leak) * adv + p_skip * skp + p_ins * alpha + p_sw * sw + p_leak * lk
                alpha = alpha * np.where(coarse == c, 1.0, miss)
                alpha /= alpha.sum()
                fm = np.bincount(fine, weights=alpha, minlength=F); om = np.bincount(op, weights=alpha, minlength=7)
                pc.append(fm.argmax()); po.append(om.argmax())
            g_f = np.array([k % F for k, _ in ev]); g_o = np.array([k // F for k, _ in ev])
            pc, po = np.array(pc), np.array(po); pk = named[g_f]
            hit["causal"][0] += (pc == g_f).sum(); hit["causal"][1] += len(ev)
            hit["causal_pick"][0] += (pc == g_f)[pk].sum(); hit["causal_pick"][1] += pk.sum()
            hit["op_causal"][0] += (po == g_o).sum(); hit["op_causal"][1] += len(ev)
    return {k: round(float(a / b), 4) for k, (a, b) in hit.items()}

for kw in (dict(), dict(p_sw=0.3), dict(p_sw=0.02), dict(p_skip=0.1, p_ins=0.1, p_sw=0.1), dict(p_sw=0.3, p_skip=0.1, p_ins=0.1),
           dict(p_sw=0.5, p_skip=0.05, p_ins=0.05), dict(own_weight=1.0), dict(own_weight=5.0), dict(p_sw=0.3, own_weight=5.0)):
    print(kw, run(**kw), flush=True)
