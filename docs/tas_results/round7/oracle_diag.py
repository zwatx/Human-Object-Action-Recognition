"""Where is the headroom for object-level labels? Oracle variants on saved probabilities (development folds)."""
import sys
import numpy as np
sys.path.insert(0, "scripts")
import tas_causal as tc
import tas_fine as tf

runs, folds = sys.argv[1].split(","), sys.argv[2].split(",")
recs = tc.dev_recordings()
labels, names = tf.load_labels("data/InHARD", "data/tas_cache", recs)
F = len(names)

def align(prob, actions, bg):
    logp = np.log(np.maximum(prob, 1e-9))
    states = np.full(2 * len(actions) + 1, bg); states[1::2] = actions
    S, T = len(states), len(logp)
    skip = np.zeros(S, bool); skip[3::2] = states[3::2] != states[1:-2:2]
    score = np.full(S, -np.inf); score[:2] = logp[0, states[:2]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        cand = np.stack([score, np.r_[-np.inf, score[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = cand.argmax(0); score = cand.max(0) + logp[t, states]
    s = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= int(back[t, s])
    return states[path]

G = {k: {} for k in ("argmax", "oracle_order", "oracle_coarse", "oracle_op", "oracle_op+coarse")}
gt = {}
for fold in folds:
    train, test = tf.fold_split(fold, recs, True)
    graph = tf.StepGraph([labels[r] for r in train], F, 2)
    f2c = np.full(F + 1, tc.NUM_CLASSES); f2c[graph.fine] = graph.coarse
    opvocab = np.zeros((7, F + 1), bool); opvocab[graph.op, graph.fine] = True; opvocab[:, F] = True
    for rec in test:
        p = tf.load_probs(runs, fold, rec, "fine").astype(np.float64)
        y = labels[rec]; y15 = y[::2]; T30 = len(y)
        fin = lambda a: np.where((h := tf.hold30(a, T30, 2)) == F, -1, h)
        gt[rec] = y[:, 1]
        G["argmax"][rec] = fin(p.argmax(1))
        order = [int(c) for i, c in enumerate(y15[:, 1]) if c >= 0 and (i == 0 or y15[i - 1, 1] != c)]
        G["oracle_order"][rec] = fin(align(p, order, F))
        c15 = np.where(y15[:, 0] < 0, tc.NUM_CLASSES, y15[:, 0])
        mc = f2c[None, :] == c15[:len(p), None]
        G["oracle_coarse"][rec] = fin(np.where(mc, p, 0).argmax(1))
        mo = opvocab[y15[:len(p), 2]]
        G["oracle_op"][rec] = fin(np.where(mo, p, 0).argmax(1))
        G["oracle_op+coarse"][rec] = fin(np.where(mo & mc, p, 0).argmax(1))
for k, pr in G.items():
    m = tf.seg_metrics(gt, pr, F)
    print(f"{k:18s} acc {m['frame_accuracy']:.4f} mF1 {m['frame_macro_f1']:.4f} act-acc {m['action_frame_accuracy']:.4f} F1@50 {m['f1_50']:.4f} edit {m['edit_score']:.1f}")
