"""How much object identity does the procedure alone carry? Labels only: given the TRUE sequence of meta-action
segments of a held-out recording, filter over steps ((op, fine) pairs) with an n-gram step model from the
training recordings. Event-level accuracy of the causal (filtered) and offline (smoothed) step estimate."""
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

def run(own_weight=0.0, eps=1.0, leak=0.05, order=2):
    hit = {k: [0, 0] for k in ("causal", "offline", "causal_pick", "offline_pick", "op_causal", "majority")}
    for fold in tc.FOLDS:
        train, test = tf.fold_split(fold, recs, True)
        for rec in test:
            seqs = [(events(labels[r]), 1.0) for r in train]
            seqs += [(events(labels[r]), own_weight) for r in recs if r[:3] == rec[:3] and r != rec and own_weight]
            steps = sorted({k for s, _ in seqs for k, _ in s})
            sid = {k: i for i, k in enumerate(steps)}
            S = len(steps)
            op, fine = np.array([k // F for k in steps]), np.array([k % F for k in steps])
            votes = np.zeros((S, 14))
            N, start = np.zeros((S, S)), np.zeros(S)
            for s, w in seqs:
                for i, (k, c) in enumerate(s):
                    votes[sid[k], c] += w
                    if i == 0: start[sid[k]] += w
                    else: N[sid[s[i - 1][0]], sid[k]] += w
            coarse = votes.argmax(1)
            near = ((op[None] == op[:, None]) | (op[None] == op[:, None] + 1)).astype(float)
            far = 1 - near
            A = N + eps * near / near.sum(1, keepdims=True) + leak * far / np.maximum(far.sum(1, keepdims=True), 1)
            A /= A.sum(1, keepdims=True)
            a0 = start + eps * (op == 0) / (op == 0).sum(); a0 /= a0.sum()
            ev = events(labels[rec])
            E = np.array([(coarse == c).astype(float) + 1e-6 for _, c in ev])
            al = np.zeros((len(ev), S)); a = a0
            for i in range(len(ev)):
                a = (a if i == 0 else a @ A) * E[i]; a /= a.sum(); al[i] = a
            be = np.ones((len(ev), S))
            for i in range(len(ev) - 2, -1, -1):
                be[i] = A @ (E[i + 1] * be[i + 1]); be[i] /= be[i].max()
            g_f = np.array([k % F for k, _ in ev]); g_o = np.array([k // F for k, _ in ev])
            # fine marginal
            def fine_arg(post):
                m = np.zeros((len(ev), F)); np.add.at(m.T, fine, post.T); return m.argmax(1)
            pc, po = fine_arg(al), fine_arg(al * be)
            pk = named[g_f]
            hit["causal"][0] += (pc == g_f).sum(); hit["causal"][1] += len(ev)
            hit["offline"][0] += (po == g_f).sum(); hit["offline"][1] += len(ev)
            hit["causal_pick"][0] += (pc == g_f)[pk].sum(); hit["causal_pick"][1] += pk.sum()
            hit["offline_pick"][0] += (po == g_f)[pk].sum(); hit["offline_pick"][1] += pk.sum()
            om = np.zeros((len(ev), 7)); np.add.at(om.T, op, al.T)
            hit["op_causal"][0] += (om.argmax(1) == g_o).sum(); hit["op_causal"][1] += len(ev)
            # baseline: most frequent fine class of that meta-action in training
            tab = np.zeros((14, F))
            for s, w in seqs:
                for k, c in s: tab[c, k % F] += 1
            hit["majority"][0] += (tab.argmax(1)[[c for _, c in ev]] == g_f).sum(); hit["majority"][1] += len(ev)
    return {k: round(a / b, 4) for k, (a, b) in hit.items()}

print("bigram, other workers only      ", run())
print("bigram, + own other sessions x1 ", run(own_weight=1.0))
print("bigram, + own other sessions x5 ", run(own_weight=5.0))
print("bigram eps 0.1                  ", run(eps=0.1, leak=0.01))
