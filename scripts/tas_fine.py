"""Object-level (fine-grained) causal action segmentation on InHARD.

InHARD.csv gives every annotated segment two names: the meta-action (the 13 classes of tas_causal.py, e.g.
"Picking left") and the action with its parts and operation (e.g. "[OP010] Catch Bolt B820"). This script
works on the second track:

  cv      train the causal MS-TCN of tas_causal.py on several label sets side by side (meta-action, object-
          level action, operation) and save out-of-fold probabilities. Development folds only.
  decode  online decoders on saved probabilities: per-frame argmax, hierarchy product, and a causal forward
          filter over the assembly's step graph (estimated from the training recordings' step order).

Label sets
  coarse  13 meta-actions + background (identical to the tas_causal.py stream)
  fine    object-level actions: Action_label without the "[OPxxx]" tag and the "(x2)" repeat marker
  op      the operation (OP010..OP070) of the most recently started segment
  step    (op, fine) pairs; used by the step graph, not predicted by the network

Run with PYTHONPATH=src.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import tas_causal as tc

OPS = [f"OP0{i}0" for i in range(1, 8)]
HEAD_COLUMN = {"coarse": 0, "fine": 1, "op": 2}


def canon(label):
    """Object-level class name: drop the operation tag and the instruction sheet's repeat marker."""
    label = re.sub(r"^\[OP\d+\]\s*", "", label)
    label = re.sub(r"\s*\(x2\)", "", label).replace("Profile P360-1", "P360-1")
    return re.sub(r"\s+", " ", label).strip()


def parse(name):
    """Object-level class name -> (verb, object, second part or None, sentence) for scores and the event log."""
    if m := re.match(r"Catch (.+)$", name):
        obj = m[1]
        text = "a component" if obj == "component" else obj if obj[1:2].isdigit() else obj[0].lower() + obj[1:]
        return "pick", obj, None, "picks " + text
    if m := re.match(r"Place (.+?) on (.+?)(?: at (\d+)mm)?$", name):
        return "place", m[1], m[2], f"places {m[1]} on {m[2]}" + (f" at {m[3]} mm" if m[3] else "")
    if m := re.match(r"Screw (.+) with (.+)$", name):
        return "screw", m[1], m[2], f"screws {m[1]} with bolt {m[2]}"
    if m := re.match(r"(Take|Put down) (.+)$", name):
        obj = "a component" if m[2] == "component" else m[2] if m[2][1:2].isdigit() else "the " + m[2].lower()
        return m[1].lower(), m[2], None, ("takes " if m[1] == "Take" else "puts down ") + obj
    if name == "Consult sheets":
        return "consult", "sheets", None, "reads the instruction sheet"
    if name == "Turn sheets":
        return "turn", "sheets", None, "turns the instruction sheet"
    raise ValueError(name)


def cache_of(rec, cache):
    """Directory holding a recording's stream: held-out workers live in the write-once caches of tas_causal.py."""
    return (tc.FINAL_CACHE if rec[:3] in tc.FINAL_SUBJECTS else tc.SELECTION_CACHE if rec[:3] in tc.SELECTION_SUBJECTS
            else Path(cache))


def load_labels(data_root, cache, recs):
    """rec -> (T, 3) int array at 30 Hz: coarse (-1 background), fine (-1 background), op."""
    import pandas as pd

    df = pd.read_csv(next(Path(data_root).glob("**/InHARD.csv")))
    classes = json.loads(tc.CLASSES_JSON.read_text())
    class_map = {c["meta_num"]: c["id"] for c in classes if c["meta_num"] >= 0}
    # The vocabulary comes from the development subjects only.
    fine_names = sorted({canon(a) for a in df[df["Subject"].isin(tc.DEV_SUBJECTS)]["Action_label"]})
    fine_id = {n: i for i, n in enumerate(fine_names)}
    labels = {}
    for rec in recs:
        z = np.load(cache_of(rec, cache) / f"{rec}.npz")
        length, step = len(z["gt"]), int(z["step"])
        y = np.full((length, 3), -1, np.int64)
        rows = df[df["File"] == rec].sort_values("Action_start_bvh_frame", kind="stable")
        y[:, 2] = OPS.index(rows.iloc[0]["Operation"])
        for _, row in rows.iterrows():  # same frame arithmetic as har.stream_eval.inhard_timeline
            start = int(np.floor(int(row["Action_start_bvh_frame"]) / step))
            end = int(np.ceil(int(row["Action_end_bvh_frame"]) / step)) - 1
            start = min(max(start, 0), length - 1)
            end = min(max(end, start), length - 1)
            y[start : end + 1, 0] = class_map[int(row["Meta_action_class_number"])]
            y[start : end + 1, 1] = fine_id[canon(row["Action_label"])]
            y[start:, 2] = OPS.index(row["Operation"])
        labels[rec] = y
    return labels, fine_names


# One-shot folds: "final" scores P02/P05/P06/P07 and leaves P15/P16 unopened; "heldout" scores both groups.
HELD_FOLDS = {"final": tc.FINAL_SUBJECTS, "heldout": tc.FINAL_SUBJECTS | tc.SELECTION_SUBJECTS}


def held_recordings(fold):
    return [r for r in tc.final_recordings() + tc.selection_recordings() if r[:3] in HELD_FOLDS[fold]]


def fold_split(fold, recs, holdout_calib, enrol=False):
    """Training and test recordings of a fold. With `enrol` (worker enrolment, as in tas_causal.py --enrol
    gt:all) the last recording of every test subject that has several joins training with its labels and the
    subject is scored on the other recordings only."""
    if fold in HELD_FOLDS:  # one-shot test: all development recordings train, the protected workers are scored
        test_subj = tuple(sorted(HELD_FOLDS[fold]))
        holdout_calib = False
    else:
        test_subj = tc.FOLDS[fold]
    train = [r for r in recs if r[:3] not in test_subj]
    if holdout_calib and fold != "calib":
        train = [r for r in train if r[:3] not in tc.CALIBRATION_SUBJECTS]
    test = [r for r in recs if r[:3] in test_subj]
    if enrol:
        sessions = [own[-1] for s in test_subj if len(own := [r for r in test if r[:3] == s]) > 1]
        train, test = train + sessions, [r for r in test if r not in sessions]
    return train, test


def hold30(p15, length, decim):
    """15 Hz predictions held to the 30 Hz label rate (latest available value)."""
    return p15[np.minimum(np.arange(length) // decim, len(p15) - 1)]


def seg_metrics(gts, preds, n_cls):
    """gts/preds: rec -> 30 Hz label arrays with background = -1. Same definitions as tas_causal.py."""
    from sklearn.metrics import f1_score

    from har.stream_eval import edit_score, f1_overlap_counts, timeline_to_segments

    g = np.concatenate(list(gts.values()))
    p = np.concatenate(list(preds.values()))
    yt, yp = np.where(g < 0, n_cls, g), np.where(p < 0, n_cls, p)
    present = np.unique(yt)
    per_class = f1_score(yt, yp, labels=np.arange(n_cls + 1), average=None, zero_division=0)
    out = {
        "frame_accuracy": float((yt == yp).mean()),
        "frame_macro_f1": float(per_class[present].mean()),
        "action_frame_accuracy": float((yt == yp)[g >= 0].mean()),
        "background_false_positive_rate": float((p[g < 0] >= 0).mean()) if (g < 0).any() else 0.0,
        "per_class_f1": {str(c): float(per_class[c]) for c in present if c < n_cls},
    }
    counts = {k: [0, 0, 0] for k in (10, 25, 50)}
    edits = []
    for rec in gts:
        gs, ps = timeline_to_segments(gts[rec]), timeline_to_segments(preds[rec])
        edits.append(edit_score(gs, ps))
        for k in counts:
            tp, fp, fn = f1_overlap_counts(gs, ps, k / 100)
            counts[k][0] += tp; counts[k][1] += fp; counts[k][2] += fn
    for k, (tp, fp, fn) in counts.items():
        prec, rec_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"f1_{k}"] = 2 * prec * rec_ / max(prec + rec_, 1e-12)
    out["edit_score"] = float(np.mean(edits))
    return out


def forced_align(prob, actions, bg):
    """Viterbi alignment of a (T, classes) probability stream to an ordered list of classes, with optional
    background before, between and after them. Returns, per frame, the index of the step being performed
    (-1 on background) and the index of the latest step that has started (0 before the first)."""
    logp = np.log(np.maximum(prob.astype(np.float64), 1e-9))
    states = np.full(2 * len(actions) + 1, bg)
    states[1::2] = actions
    S, T = len(states), len(logp)
    skip = np.zeros(S, bool)  # an action may follow the previous one directly if it is a different class
    skip[3::2] = states[3::2] != states[1:-2:2]
    score = np.full(S, -np.inf)
    score[:2] = logp[0, states[:2]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        cand = np.stack([score, np.r_[-np.inf, score[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t, states]
    s = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return np.where(path % 2 == 1, path // 2, -1), np.maximum((path - 1) // 2, 0)


# ---------------------------------------------------------------------------
# cv
# ---------------------------------------------------------------------------

def cmd_cv(args):
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
    recs = tc.dev_recordings()
    data = tc.load_cache(args.cache, recs)
    if held_fold := next((f for f in args.folds.split(",") if f in HELD_FOLDS), None):
        # One-shot test on protected workers, which no object-level model has seen. Each output directory may
        # be claimed once; the claim is written before any data is read.
        if args.folds != held_fold or not args.open_heldout:
            raise SystemExit(f"fold '{held_fold}' runs alone and needs --open-heldout")
        claims = tc.ROOT / "outputs/tas/fine_heldout_claims"
        claims.mkdir(parents=True, exist_ok=True)
        with open(claims / f"{Path(args.out).name}.json", "x") as handle:
            json.dump({"args": vars(args), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, handle, indent=2)
        held = held_recordings(held_fold)
        data.update(tc.load_cache(tc.FINAL_CACHE, tc.final_recordings(), allow_final=True))
        if held_fold == "heldout":
            data.update(tc.load_cache(tc.SELECTION_CACHE, tc.selection_recordings()))
        if missing := [r for r in held if r not in data]:
            raise SystemExit(f"held-out streams missing: {missing}")
        recs = recs + held
    labels, fine_names = load_labels(args.data_root, args.cache, recs)
    for rec in recs:
        if not np.array_equal(labels[rec][:, 0], data[rec]["gt"]):
            raise SystemExit(f"{rec}: meta-action timeline differs from the cached stream")
    true_labels = labels
    sizes = {"coarse": tc.NUM_CLASSES + 1, "fine": len(fine_names) + 1, "op": len(OPS)}
    heads = args.heads.split(",")
    if args.tally and args.crop:
        raise SystemExit("--tally counts from the start of the stream: train on whole recordings (--crop 0)")
    head_sizes = [sizes[h] for h in heads]
    cols = [HEAD_COLUMN[h] for h in heads]
    head_w = [float(w) for w in args.head_weights.split(",")] if args.head_weights else [1.0] * len(heads)
    names = list(data[recs[0]]["names"])
    parents = list(data[recs[0]]["parents"])
    keep = tc.joint_indices(names, False)
    keep_of = {rec: [list(v["names"]).index(names[j]) for j in keep] for rec, v in data.items()}
    kept_parent = []
    for j in keep:
        p = parents[j]
        while p >= 0 and p not in keep:
            p = parents[p]
        kept_parent.append(keep.index(p) if p >= 0 else keep.index(j))
    up = 1
    hips_k = keep.index(names.index("Hips"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"args": vars(args), "device": str(device), "fine_classes": fine_names, "folds": {}}

    for fold in args.folds.split(","):
        train_recs, test_recs = fold_split(fold, recs, args.holdout_calib, args.enrol)
        if args.pseudo:
            # Label-free enrolment: the enrolled sessions keep their motion but their labels are the
            # predictions of earlier runs whose training set did not contain the worker.
            if not args.enrol or fold in HELD_FOLDS:
                raise SystemExit("--pseudo replaces the labels of the sessions that --enrol adds")
            base_train, _ = fold_split(fold, recs, args.holdout_calib, False)
            labels = dict(true_labels)
            for rec in [r for r in train_recs if r not in base_train]:
                y = np.full_like(true_labels[rec], -100)
                if args.pseudo_transcript:
                    # Transcript enrolment: the ORDER of the session's steps is given, their timing is not.
                    # The earlier runs' probabilities are aligned to the order.
                    steps = [(k, a) for k, a, _ in runs_of(true_labels[rec][:, 1]) if k >= 0]
                    prob = load_probs(args.pseudo, fold, rec, "fine")
                    doing, latest = forced_align(prob, [k for k, _ in steps], sizes["fine"] - 1)
                    step_lab = np.array([true_labels[rec][a] for _, a in steps])  # (steps, 3): coarse, fine, op
                    y15 = np.where(doing[:, None] >= 0, step_lab[np.maximum(doing, 0)], -1)
                    y15[:, 2] = step_lab[latest, 2]
                    labels[rec] = hold30(y15, len(y), args.decim)
                    continue
                for h in heads:
                    prob = load_probs(args.pseudo, fold, rec, h)
                    lab = prob.argmax(1)
                    if h != "op":
                        lab = np.where(lab == sizes[h] - 1, -1, lab)
                    lab = np.where(prob.max(1) >= args.pseudo_conf, lab, -100)
                    y[:, HEAD_COLUMN[h]] = hold30(lab, len(y), args.decim)
                labels[rec] = y
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        rn_prior = {}

        def feats(rec, aug):
            pos = data[rec]["pos"][:, keep_of[rec]]
            y = labels[rec]
            if aug:
                center = pos[:, hips_k].mean(0, keepdims=True)[:, None]
                rot = tc.rotation_about(up, rng.uniform(-args.yaw_aug, args.yaw_aug))
                pos = (pos - center) @ rot.T * rng.uniform(0.9, 1.1) + center
                pos = pos + rng.normal(0, args.jitter, size=(1, 1, 3)).astype(np.float32)
                pos = pos + rng.normal(0, args.jitter * 0.1, size=pos.shape).astype(np.float32)
                speed = rng.uniform(0.85, 1.15)
                idx = np.clip(np.round(np.arange(0, len(pos) - 1, speed)).astype(int), 0, len(pos) - 1)
                pos, y = pos[idx], y[idx]
            x = tc.frame_features(pos.astype(np.float32), up, hips_k, kept_parent, args.decim, args.abs_root)
            if rn_prior:
                x = tc.causal_standardise(x, rn_prior["mu"], rn_prior["sd"])
            y = y[:: args.decim][:, cols].copy()
            if args.delay:  # the output at frame t describes frame t - delay (decided `delay` frames late)
                y = np.r_[np.full((args.delay, len(cols)), -100), y[: -args.delay]]
            for i, h in enumerate(heads):
                if h != "op":
                    y[:, i] = np.where(y[:, i] == -1, sizes[h] - 1, y[:, i])  # background = last index
            return x, y

        raw = np.concatenate([feats(r, False)[0] for r in train_recs])
        rn_prior.update(mu=raw.mean(0), sd=raw.std(0) + 1e-4)
        stack = np.concatenate([feats(r, False)[0] for r in train_recs])
        mu, sd = stack.mean(0), stack.std(0) + 1e-4
        ys = np.concatenate([feats(r, False)[1] for r in train_recs])
        weights = []
        for i, n in enumerate(head_sizes):
            counts = np.bincount(ys[:, i][ys[:, i] >= 0], minlength=n)
            w = (counts.sum() / np.maximum(counts, 1)) ** args.class_weight_power
            w[counts == 0] = 0.0  # classes that no training recording contains
            weights.append(torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32, device=device))
        model = tc.build_model(stack.shape[1], args.hidden, args.stages, args.layers, args.dropout,
                               heads=tuple(head_sizes), tally=args.tally).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_steps = args.epochs * args.steps_per_epoch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
        t0 = time.time()
        for epoch in range(args.epochs):
            model.train()
            losses = []
            for _ in range(args.steps_per_epoch):
                batch = [feats(train_recs[rng.integers(len(train_recs))], True) for _ in range(args.batch)]
                # --crop 0: whole recordings from their start. The length is padded to a multiple of 512 frames:
                # MPS keeps a compiled graph per input shape, and the padding is masked, so the loss is unchanged.
                crop = args.crop or -(-max(len(x) for x, _ in batch) // 512) * 512
                xs, yb_ = [], []
                for x, y in batch:
                    L = min(crop, len(x))
                    s = rng.integers(0, len(x) - L + 1)
                    xs.append(np.pad((x[s : s + L] - mu) / sd, ((0, crop - L), (0, 0))))
                    yb_.append(np.pad(y[s : s + L], ((0, crop - L), (0, 0)), constant_values=-100))
                xb = torch.tensor(np.stack(xs), device=device).transpose(1, 2)
                yb = torch.tensor(np.stack(yb_), device=device, dtype=torch.long)
                outs, _ = model(xb)
                mask = (yb[:, :, 0] != -100).float()
                pair = mask[:, 1:] * mask[:, :-1]
                loss = 0.0
                for o in outs:
                    for i, part in enumerate(torch.split(o, head_sizes, dim=1)):
                        ce = F.cross_entropy(part, yb[:, :, i], weight=weights[i], ignore_index=-100)
                        lp = F.log_softmax(part, dim=1)
                        tmse = torch.clamp((lp[:, :, 1:] - lp.detach()[:, :, :-1]) ** 2, max=16).mean(1)
                        loss = loss + head_w[i] * (ce + args.smooth * (tmse * pair).sum() / pair.sum().clamp(min=1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            if (epoch + 1) % max(1, args.epochs // 10) == 0:
                print(f"[{fold}] epoch {epoch + 1}/{args.epochs} loss {np.mean(losses):.4f} ({time.time() - t0:.0f}s)", flush=True)

        model.eval()
        save, m = {}, {}
        gts = {h: {} for h in heads}
        preds = {h: {} for h in heads}
        with torch.no_grad():
            for rec in test_recs:
                x, _ = feats(rec, False)
                out = model(torch.tensor((x - mu) / sd, device=device).T[None])[0][-1][0]
                for h, part in zip(heads, torch.split(out, head_sizes, dim=0)):
                    prob = torch.softmax(part, 0).T.cpu().numpy()
                    if args.delay:  # move every decision back to the frame it describes
                        prob = np.r_[prob[args.delay :], np.repeat(prob[-1:], args.delay, 0)]
                    save[f"p_{h}_{rec}"] = prob.astype(np.float16)
                    p30 = hold30(prob.argmax(1), len(true_labels[rec]), args.decim)
                    gts[h][rec] = true_labels[rec][:, HEAD_COLUMN[h]]
                    preds[h][rec] = p30 if h == "op" else np.where(p30 == sizes[h] - 1, -1, p30)
        for h in heads:
            m[h] = seg_metrics(gts[h], preds[h], sizes[h] - (h != "op"))
        m["train_recordings"], m["test_recordings"], m["train_seconds"] = train_recs, test_recs, time.time() - t0
        results["folds"][fold] = m
        np.savez_compressed(out_dir / f"pred_{fold}.npz", **save)
        if args.save_model:
            torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "rn_prior": dict(rn_prior),
                        "heads": heads, "head_sizes": head_sizes, "args": vars(args)}, out_dir / f"model_{fold}.pt")
        print(f"[{fold}] " + "  ".join(
            f"{h}: acc {m[h]['frame_accuracy']:.4f} mF1 {m[h]['frame_macro_f1']:.4f} F1@50 {m[h]['f1_50']:.4f} "
            f"edit {m[h]['edit_score']:.1f}" for h in heads), flush=True)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# step graph + online filter
# ---------------------------------------------------------------------------

def runs_of(y):
    """Maximal runs of a label array: list of (label, start, end)."""
    cut = np.flatnonzero(np.diff(y)) + 1
    return [(int(y[a]), int(a), int(b) - 1) for a, b in zip(np.r_[0, cut], np.r_[cut, len(y)])]


class StepGraph:
    """First-order model of the assembly procedure, estimated from training recordings.

    A step is an (operation, object-level action) pair. From the order of steps in the training recordings we
    count which step follows which; from their timing we take one mean duration per step and the gaps between
    steps. `eps` pseudo-counts allow any step of the same or the next operation to follow, so an unseen order
    stays possible, and `leak` keeps every other step reachable so the filter can recover after losing track.
    Both are total pseudo-counts per step, not per target.
    """

    def __init__(self, train_labels, n_fine, decim, eps=1.0, leak=0.05, order=True):
        self.n_fine = n_fine
        seqs = []
        for y in train_labels:  # (T, 3) at 30 Hz -> step runs at the model rate
            y = y[::decim]
            key = np.where(y[:, 1] < 0, -1, y[:, 2] * n_fine + y[:, 1])
            seqs.append((runs_of(key), y))
        steps = sorted({k for runs, _ in seqs for k, _, _ in runs if k >= 0})
        self.steps = steps
        S = len(steps)
        sid = {k: i for i, k in enumerate(steps)}
        self.op = np.array([k // n_fine for k in steps])
        self.fine = np.array([k % n_fine for k in steps])
        coarse_votes = np.zeros((S, tc.NUM_CLASSES), np.int64)
        N, start = np.zeros((S, S)), np.zeros(S)
        dur, gap_n, gap_pos, gap_len = [[] for _ in range(S)], np.zeros(S), np.zeros(S), np.zeros(S)
        first_gap = []
        for runs, y in seqs:
            prev, gap = None, 0
            for k, a, b in runs:
                if k < 0:
                    gap = b - a + 1
                    continue
                s = sid[k]
                dur[s].append(b - a + 1)
                np.add.at(coarse_votes[s], y[a : b + 1, 0][y[a : b + 1, 0] >= 0], 1)
                if prev is None:
                    start[s] += 1
                    first_gap.append(gap)
                else:
                    N[prev, s] += 1
                    gap_n[prev] += 1
                    gap_pos[prev] += gap > 0
                    gap_len[prev] += gap
                prev, gap = s, 0
        self.coarse = coarse_votes.argmax(1)
        near = ((self.op[None] == self.op[:, None]) | (self.op[None] == self.op[:, None] + 1)).astype(float)
        if not order:  # ablation: no step order, only the vocabulary
            N, start = np.zeros((S, S)), np.zeros(S)
            near = np.ones((S, S))
        # `eps` pseudo-counts per step are spread over the steps of the same and the next operation, and
        # `leak` pseudo-counts over all the others.
        def smooth(counts, near_mask):
            far = 1.0 - near_mask
            return (counts + eps * near_mask / near_mask.sum(-1, keepdims=True)
                    + leak * far / np.maximum(far.sum(-1, keepdims=True), 1))
        A = smooth(N, near)
        A /= A.sum(1, keepdims=True)
        a0 = smooth(start, (self.op == 0).astype(float)) if order else np.ones(S)
        a0 /= a0.sum()
        k = 5.0  # shrink per-step statistics towards the pooled ones
        rho = (gap_pos + k * gap_pos.sum() / gap_n.sum()) / (gap_n + k)
        G = np.maximum((gap_len + k * gap_len.sum() / max(gap_pos.sum(), 1)) / (gap_pos + k), 1.0)
        D = np.array([np.mean(d) for d in dur])
        n = 2 * S + 1  # action states, gap-after-step states, start gap
        Tm = np.zeros((n, n))
        ia, ig = np.arange(S), S + np.arange(S)
        Tm[ia, ia] = 1 - 1 / D
        Tm[ia, ig] = rho / D
        Tm[:S, :S] += ((1 - rho) / D)[:, None] * A
        Tm[ig, ig] = 1 - 1 / G
        Tm[S : 2 * S, :S] = (1 / G)[:, None] * A
        g0 = max(float(np.mean(first_gap)), 1.0)
        Tm[2 * S, 2 * S] = 1 - 1 / g0
        Tm[2 * S, :S] = a0 / g0
        self.T = Tm
        # label of every state in each label set (background = last index of coarse and fine)
        self.state_fine = np.r_[self.fine, np.full(S + 1, n_fine)]
        self.state_coarse = np.r_[self.coarse, np.full(S + 1, tc.NUM_CLASSES)]
        self.state_op = np.r_[self.op, self.op, 0]

    def filter(self, probs, pows, lag=0, floor=1e-4):
        """Causal forward pass. probs: head -> (T, C) probabilities; pows: head -> exponent.
        Returns per-frame marginals over fine classes (+background) and operations. With `lag` > 0 the label
        of frame t is decided at frame t + lag (fixed-lag smoothing: the next `lag` frames are also used)."""
        index = {"fine": self.state_fine, "coarse": self.state_coarse, "op": self.state_op}
        loge = sum(pows[h] * np.log(np.maximum(probs[h].astype(np.float64), floor))[:, index[h]]
                   for h in probs if pows.get(h))
        E = np.exp(loge - loge.max(1, keepdims=True))
        n, S = self.T.shape[0], len(self.steps)
        alpha = np.zeros(n)
        alpha[2 * S] = 1.0
        Fm = np.zeros((n, self.n_fine + 1))
        Fm[np.arange(n), self.state_fine] = 1
        Om = np.zeros((n, len(OPS)))
        Om[np.arange(n), self.state_op] = 1
        alphas = np.zeros((len(E), n))
        for t in range(len(E)):
            alpha = (alpha @ self.T) * E[t]
            alpha /= alpha.sum()
            alphas[t] = alpha
        if lag:
            beta = np.ones_like(alphas)
            idx = np.arange(len(E))
            for j in range(lag, 0, -1):  # beta[t] <- T (E[t+j] * beta[t]) for every t that has a frame t+j
                ok = idx + j < len(E)
                beta[ok] = (E[idx[ok] + j] * beta[ok]) @ self.T.T
                beta[ok] /= beta[ok].max(1, keepdims=True)
            alphas = alphas * beta
            alphas /= alphas.sum(1, keepdims=True)
        return alphas @ Fm, alphas @ Om


class ProcedureMemory:
    """Procedure model with memory: the stream is aligned online to whole executions seen before.

    A state is a position in one stored execution (the step order of a training recording), either inside that
    step or in the pause after it. When a step ends, the next one is usually the stored execution's next step.
    With small probabilities one stored step is skipped (`p_skip`), the same step is repeated (`p_rep`), the
    track switches to another stored execution at an occurrence of the current step (`p_sw`), or it jumps to
    any position of the same or the next operation (`p_leak`). Switching alone is the first-order step graph;
    advancing alone follows a single stored execution. Durations and pauses come from `timing` recordings
    only, so an execution can be stored from its step order alone (`extra`, e.g. the same worker's earlier
    session) without using its timing.
    """

    def __init__(self, timing, n_fine, decim, extra=(), extra_weight=1.0, p_skip=0.1, p_rep=0.05, p_sw=0.2,
                 p_leak=0.005):
        self.n_fine = n_fine
        step, coarse, first, last, w = [], [], [], [], []
        dur, gap_pos, gap_n, gap_len = np.zeros(n_fine), np.zeros(n_fine), np.zeros(n_fine), np.zeros(n_fine)
        dur_n, first_gap = np.zeros(n_fine), []
        for y, weight, timed in [(y, 1.0, True) for y in timing] + [(y, extra_weight, False) for y in extra]:
            y = y[::decim]
            key = np.where(y[:, 1] < 0, -1, y[:, 2] * n_fine + y[:, 1])
            ev, prev, gap = [], None, 0
            for k, a, b in runs_of(key):
                if k < 0:
                    gap = b - a + 1
                    continue
                c = y[a : b + 1, 0]
                ev.append((k, np.bincount(c[c >= 0], minlength=tc.NUM_CLASSES).argmax()))
                if timed:
                    f = k % n_fine
                    dur[f] += b - a + 1
                    dur_n[f] += 1
                    if prev is None:
                        first_gap.append(gap)
                    else:
                        gap_n[prev] += 1
                        gap_pos[prev] += gap > 0
                        gap_len[prev] += gap
                prev, gap = k % n_fine, 0
            step += [k for k, _ in ev]
            coarse += [c for _, c in ev]
            first += [i == 0 for i in range(len(ev))]
            last += [i == len(ev) - 1 for i in range(len(ev))]
            w += [weight] * len(ev)
        step, first, last, w = np.array(step), np.array(first), np.array(last), np.array(w)
        n = len(step)
        self.n = n
        fine, op = step % n_fine, step // n_fine
        k = 5.0  # shrink per-class statistics towards the pooled ones
        D = np.maximum((dur + k * dur.sum() / dur_n.sum()) / (dur_n + k), 1.0)[fine]
        rho = ((gap_pos + k * gap_pos.sum() / gap_n.sum()) / (gap_n + k))[fine]
        G = np.maximum((gap_len + k * gap_len.sum() / gap_pos.sum()) / (gap_pos + k), 1.0)[fine]
        g0 = max(float(np.mean(first_gap)), 1.0)
        # Event-level moves out of position s. Local moves go into a sparse matrix; switch and leak are low rank.
        has1 = ~last
        has2 = has1 & ~np.r_[last[1:], True]
        uniq, inv = np.unique(step, return_inverse=True)
        U = len(uniq)
        sw_tgt = np.zeros((U, n))  # label u -> positions that follow an occurrence of u
        src = np.flatnonzero(has1)
        sw_tgt[inv[src], src + 1] = w[src + 1]
        can_sw = sw_tgt.sum(1) > 0
        sw_tgt /= np.maximum(sw_tgt.sum(1, keepdims=True), 1e-12)
        lk_tgt = ((op[None] == np.arange(len(OPS))[:, None]) | (op[None] == np.arange(len(OPS))[:, None] + 1)) * w[None]
        lk_tgt = lk_tgt / np.maximum(lk_tgt.sum(1, keepdims=True), 1e-12)
        m_adv = np.where(has1, 1 - p_skip - p_rep - p_sw - p_leak, 0.0)
        m_skip = np.where(has2, p_skip, 0.0)
        m_rep = np.full(n, p_rep)
        m_sw = np.where(can_sw[inv], p_sw, 0.0)
        m_lk = np.full(n, p_leak)
        tot = m_adv + m_skip + m_rep + m_sw + m_lk
        m_adv, m_skip, m_rep, m_sw, m_lk = (m / tot for m in (m_adv, m_skip, m_rep, m_sw, m_lk))
        # States: action 0..n-1, pause n..2n-1, start 2n. `leave` = probability of starting a new step now.
        import scipy.sparse as sp

        N = 2 * n + 1
        ia, ig = np.arange(n), n + np.arange(n)
        leave = np.r_[(1 - rho) / D, 1 / G]  # per action state, per pause state
        rows = [ia, ig, ia, 2 * n]
        cols = [ia, ig, ig, 2 * n]
        vals = [1 - 1 / D, 1 - 1 / G, rho / D, 1 - 1 / g0]
        for base in (ia, ig):  # local moves from an action state and from its pause state
            lv = leave[base]
            rows += [base[has1], base[has2], base]
            cols += [ia[has1] + 1, ia[has2] + 2, ia]
            vals += [(lv * m_adv)[has1], (lv * m_skip)[has2], lv * m_rep]
        a0 = np.where(first, w, 0.0)
        a0 /= a0.sum()
        rows += [np.full(n, 2 * n)]
        cols += [ia]
        vals += [a0 / g0]
        local = sp.csr_matrix((np.concatenate([np.atleast_1d(v) for v in vals]),
                               (np.concatenate([np.atleast_1d(r) for r in rows]),
                                np.concatenate([np.atleast_1d(c) for c in cols]))), shape=(N, N))
        self.local_t = local.T.tocsr()
        self.local = local
        # low-rank part: state -> (switch label | leak operation) -> action state
        Src = np.zeros((N, U + len(OPS)))
        for base in (ia, ig):
            Src[base, inv] = leave[base] * m_sw
            Src[base, U + op] = leave[base] * m_lk
        Tgt = np.zeros((U + len(OPS), N))
        Tgt[:U, :n], Tgt[U:, :n] = sw_tgt, lk_tgt
        self.Src, self.Tgt = Src, Tgt
        self.state_fine = np.r_[fine, np.full(n + 1, n_fine)]
        self.state_coarse = np.r_[coarse, np.full(n + 1, tc.NUM_CLASSES)]
        self.state_op = np.r_[op, op, 0]

    def filter(self, probs, pows, lag=0, floor=1e-4):
        """Same interface as StepGraph.filter."""
        N = 2 * self.n + 1
        index = {"fine": self.state_fine, "coarse": self.state_coarse, "op": self.state_op}
        combo, cinv = np.unique(np.stack([self.state_fine, self.state_coarse, self.state_op], 1), axis=0, return_inverse=True)
        col = {"fine": 0, "coarse": 1, "op": 2}
        loge = sum(pows[h] * np.log(np.maximum(probs[h].astype(np.float64), floor))[:, combo[:, col[h]]]
                   for h in probs if pows.get(h))
        Eu = np.exp(loge - loge.max(1, keepdims=True))  # (T, distinct label combinations)
        T = len(Eu)
        alpha = np.zeros(N)
        alpha[2 * self.n] = 1.0
        alphas = np.zeros((T, N), np.float32 if lag else np.float64) if lag else None
        fine_m, op_m = np.zeros((T, self.n_fine + 1)), np.zeros((T, len(OPS)))
        for t in range(T):
            alpha = (self.local_t @ alpha + (alpha @ self.Src) @ self.Tgt) * Eu[t, cinv]
            alpha /= alpha.sum()
            if lag:
                alphas[t] = alpha
            else:
                fine_m[t] = np.bincount(self.state_fine, weights=alpha, minlength=self.n_fine + 1)
                op_m[t] = np.bincount(self.state_op, weights=alpha, minlength=len(OPS))
        if not lag:
            return fine_m, op_m
        beta = np.ones((T, N), np.float32)
        idx = np.arange(T)
        Src32, Tgt32 = self.Src.astype(np.float32), self.Tgt.astype(np.float32)
        local32 = self.local.astype(np.float32)
        for j in range(lag, 0, -1):
            ok = idx + j < T
            v = Eu[idx[ok] + j][:, cinv].astype(np.float32) * beta[ok]
            v = (local32 @ v.T).T + (v @ Tgt32.T) @ Src32.T
            beta[ok] = v / v.max(1, keepdims=True)
        post = alphas * beta
        post /= post.sum(1, keepdims=True)
        Fm = np.zeros((N, self.n_fine + 1), np.float32)
        Fm[np.arange(N), self.state_fine] = 1
        Om = np.zeros((N, len(OPS)), np.float32)
        Om[np.arange(N), self.state_op] = 1
        return post @ Fm, post @ Om


def load_probs(runs, fold, rec, head):
    """Mean probability stream of a head over runs; tas_causal.py runs provide the coarse head."""
    ps = []
    for run in runs:
        z = np.load(Path(run) / f"pred_{fold}.npz")
        key = f"p_{head}_{rec}" if f"p_{head}_{rec}" in z.files else f"prob15_{rec}" if head == "coarse" else None
        if key is None or key not in z.files:
            return None
        ps.append(z[key].astype(np.float32))
    return np.mean(ps, 0)


def cmd_decode(args):
    recs = tc.dev_recordings()
    if args.folds in HELD_FOLDS:  # predictions exist only if a claimed cv run wrote them
        recs = recs + held_recordings(args.folds)
    labels, fine_names = load_labels(args.data_root, args.cache, recs)
    n_fine = len(fine_names)
    pows = {h: float(v) * args.obs_pow for h, v in (kv.split("=") for kv in args.pows.split(","))}
    gts = {k: {} for k in ("fine", "coarse", "op")}
    preds = {k: {} for k in ("fine", "coarse", "op")}
    for fold in args.folds.split(","):
        train_recs, test_recs = fold_split(fold, recs, args.holdout_calib, args.enrol)
        if args.enrolled_only:  # score a run without enrolment on the recordings an enrolment run scores
            train_recs, _ = fold_split(fold, recs, args.holdout_calib)
        graph = StepGraph([labels[r] for r in train_recs], n_fine, args.decim, args.eps, args.leak,
                          order=not args.no_order)
        fine_to_coarse = np.full(n_fine + 1, -1)
        for f, c in zip(graph.fine, graph.coarse):
            fine_to_coarse[f] = c
        for rec in test_recs:
            if args.decoder == "memory":
                # --own-weight: the step ORDER of the worker's enrolled session is stored too (no timing).
                own = [labels[r] for r in train_recs if r[:3] == rec[:3]] if args.own_weight else []
                graph = ProcedureMemory([labels[r] for r in train_recs], n_fine, args.decim, own, args.own_weight,
                                        args.p_skip, args.p_rep, args.p_sw, args.leak)
            runs = {"fine": args.runs, "coarse": args.coarse_runs or args.runs, "op": args.runs}
            probs = {h: p for h in pows if (p := load_probs(runs[h], fold, rec, h)) is not None}
            T30 = len(labels[rec])
            for h in (args.oracle.split(",") if args.oracle else []):
                # Diagnostic: this label set is given (true labels at the model rate), the others are inferred.
                y = labels[rec][:: args.decim, HEAD_COLUMN[h]]
                size = len(OPS) if h == "op" else tc.NUM_CLASSES + 1
                probs[h] = np.full((len(y), size), 1e-4, np.float32)
                probs[h][np.arange(len(y)), np.where(y < 0, size - 1, y)] = 1.0
            if args.decoder == "argmax":
                fine15, op15 = probs["fine"].argmax(1), probs["op"].argmax(1) if "op" in probs else None
            elif args.decoder == "cusum":  # the causal change detector of tas_decode.py on the fine stream
                from tas_decode import cusum

                fine15, op15 = cusum(np.log(np.maximum(probs["fine"].astype(np.float64), 1e-9)), 0.5, 0.5), None
            elif args.decoder == "hier":  # fine class weighted by its meta-action's probability
                pc = np.c_[probs["coarse"][:, fine_to_coarse[:n_fine]], probs["coarse"][:, -1]]
                fine15, op15 = (probs["fine"] * pc ** pows["coarse"]).argmax(1), None
            else:
                fine_m, op_m = graph.filter(probs, pows, args.lag)
                fine15, op15 = fine_m.argmax(1), op_m.argmax(1)
            f30 = hold30(fine15, T30, args.decim)
            f30 = np.where(f30 == n_fine, -1, f30)
            gts["fine"][rec], preds["fine"][rec] = labels[rec][:, 1], f30
            gts["coarse"][rec], preds["coarse"][rec] = labels[rec][:, 0], fine_to_coarse[f30]
            if op15 is not None:
                gts["op"][rec], preds["op"][rec] = labels[rec][:, 2], hold30(op15, T30, args.decim)
    out = {"args": vars(args), "fine_classes": fine_names}
    for k, n in (("fine", n_fine), ("coarse", tc.NUM_CLASSES), ("op", len(OPS))):
        if gts[k]:
            out[k] = seg_metrics(gts[k], preds[k], n)
            out[k]["by_recording"] = {r: {m: v for m, v in seg_metrics({r: gts[k][r]}, {r: preds[k][r]}, n).items()
                                          if not isinstance(v, dict)} for r in gts[k]}
            print(f"{args.tag} {k:6s} acc {out[k]['frame_accuracy']:.4f} mF1 {out[k]['frame_macro_f1']:.4f} "
                  f"act-acc {out[k]['action_frame_accuracy']:.4f} F1@10 {out[k]['f1_10']:.4f} F1@50 {out[k]['f1_50']:.4f} "
                  f"edit {out[k]['edit_score']:.1f} bgFP {out[k]['background_false_positive_rate']:.3f}", flush=True)
    # Factorised scores on annotated action frames: is the verb right, is the object right?
    parsed = [parse(n) for n in fine_names]
    verbs, objs = sorted({v for v, *_ in parsed}), sorted({o for _, o, *_ in parsed})
    verb_of = np.r_[[verbs.index(v) for v, *_ in parsed], -1]
    obj_of = np.r_[[objs.index(o) for _, o, *_ in parsed], -2]
    named_pick = np.r_[[v == "pick" and o != "component" for v, o, *_ in parsed], False]
    g, p = np.concatenate(list(gts["fine"].values())), np.concatenate(list(preds["fine"].values()))
    act = g >= 0
    out["factor"] = {"verb_accuracy": float((verb_of[g] == verb_of[p])[act].mean()),
                     "object_accuracy": float((obj_of[g] == obj_of[p])[act].mean()),
                     "named_pick_frames_accuracy": float((g == p)[named_pick[g] & act].mean()),
                     "named_pick_object_given_pick": float((g == p)[named_pick[g] & act & named_pick[p]].mean())}
    print(f"{args.tag} factor " + " ".join(f"{k} {v:.4f}" for k, v in out["factor"].items()), flush=True)
    # Exact-class accuracy on the action frames of each verb, and the most frequent confusions between classes.
    out["factor"]["class_accuracy_by_verb"] = {v: float((g == p)[act & (verb_of[g] == i)].mean()) for i, v in enumerate(verbs)}
    pairs, counts = np.unique(np.stack([g[act & (p >= 0) & (g != p)], p[act & (p >= 0) & (g != p)]], 1), axis=0, return_counts=True)
    out["factor"]["top_confusions"] = [[fine_names[a], fine_names[b], int(c)] for (a, b), c in
                                       sorted(zip(pairs.tolist(), counts.tolist()), key=lambda x: -x[1])[:25]]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        if args.save_pred:
            np.savez_compressed(Path(args.out).with_suffix(".npz"), **{f"fine_{r}": v for r, v in preds["fine"].items()})


def cmd_describe(args):
    """Print the timed event log of one recording from saved object-level predictions, next to the labels."""
    labels, fine_names = load_labels(args.data_root, args.cache, [args.rec])
    pred = np.load(args.pred)[f"fine_{args.rec}"]
    text = [parse(n)[3] for n in fine_names]

    def log(y, op=None):
        rows = []
        for k, a, b in runs_of(y):
            if k >= 0 and (b - a + 1) / 30 >= args.min_seconds:
                tag = f" [{OPS[np.bincount(op[a : b + 1]).argmax()]}]" if op is not None else ""
                rows.append((a / 30, f"{a / 30:6.1f}-{(b + 1) / 30:6.1f} s  {text[k]}{tag}"))
        return rows

    truth, ours = log(labels[args.rec][:, 1], labels[args.rec][:, 2]), log(pred)
    lo, hi = args.start, args.start + args.seconds
    print(f"{args.rec}: annotated")
    print("\n".join(r for t, r in truth if lo <= t < hi))
    print(f"{args.rec}: predicted online")
    print("\n".join(r for t, r in ours if lo <= t < hi))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cv")
    c.add_argument("--data-root", default="data/InHARD")
    c.add_argument("--cache", default="data/tas_cache")
    c.add_argument("--out", required=True)
    c.add_argument("--folds", default="f1,f2,f3,f4,calib")
    c.add_argument("--holdout-calib", action="store_true")
    c.add_argument("--enrol", action="store_true", help="each test worker's last session joins training")
    c.add_argument("--pseudo", nargs="+", default=None,
                   help="with --enrol: label the enrolled sessions with the predictions of these runs (no annotation)")
    c.add_argument("--pseudo-transcript", action="store_true",
                   help="with --pseudo: the order of the enrolled session's steps is known and the predictions are aligned to it")
    c.add_argument("--pseudo-conf", type=float, default=0.0, help="ignore pseudo-labels below this probability")
    c.add_argument("--open-heldout", action="store_true", help="allow a one-shot fold ('final' or 'heldout')")
    c.add_argument("--heads", default="coarse,fine,op")
    c.add_argument("--head-weights", default=None, help="comma-separated loss weights, one per head")
    c.add_argument("--decim", type=int, default=2)
    c.add_argument("--hidden", type=int, default=96)
    c.add_argument("--stages", type=int, default=3)
    c.add_argument("--layers", type=int, default=11)
    c.add_argument("--dropout", type=float, default=0.3)
    c.add_argument("--epochs", type=int, default=40)
    c.add_argument("--steps-per-epoch", type=int, default=25)
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--crop", type=int, default=1800)
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--weight-decay", type=float, default=1e-2)
    c.add_argument("--smooth", type=float, default=0.3)
    c.add_argument("--class-weight-power", type=float, default=0.5)
    c.add_argument("--yaw-aug", type=float, default=25.0)
    c.add_argument("--jitter", type=float, default=2.0)
    c.add_argument("--abs-root", action="store_true", help="add the hip position (anchored by the running standardisation)")
    c.add_argument("--tally", action="store_true", help="refinement stages see cumulative class evidence (needs --crop 0)")
    c.add_argument("--delay", type=int, default=0, help="decide every frame this many model frames late")
    c.add_argument("--save-model", action="store_true")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="auto")
    d = sub.add_parser("decode")
    d.add_argument("--data-root", default="data/InHARD")
    d.add_argument("--cache", default="data/tas_cache")
    d.add_argument("--runs", nargs="+", required=True, help="tas_fine.py cv runs (probabilities are averaged)")
    d.add_argument("--coarse-runs", nargs="+", default=None, help="take the coarse head from these runs instead")
    d.add_argument("--folds", default="f1,f2,f3,f4,calib")
    d.add_argument("--holdout-calib", action="store_true")
    d.add_argument("--enrol", action="store_true", help="runs were trained with --enrol")
    d.add_argument("--enrolled-only", action="store_true",
                   help="with --enrol: runs were trained WITHOUT enrolment; score the same recordings")
    d.add_argument("--decim", type=int, default=2)
    d.add_argument("--decoder", choices=["argmax", "cusum", "hier", "graph", "memory"], default="graph")
    d.add_argument("--p-skip", type=float, default=0.1)
    d.add_argument("--p-rep", type=float, default=0.05)
    d.add_argument("--p-sw", type=float, default=0.2)
    d.add_argument("--own-weight", type=float, default=0.0, help="weight of the step order of the worker's enrolled session (with --enrol)")
    d.add_argument("--pows", default="fine=1,coarse=1,op=1", help="head=exponent of each probability stream")
    d.add_argument("--obs-pow", type=float, default=1.0, help="common factor on all exponents")
    d.add_argument("--eps", type=float, default=1.0)
    d.add_argument("--leak", type=float, default=0.05)
    d.add_argument("--no-order", action="store_true", help="ablation: uniform step transitions")
    d.add_argument("--lag", type=int, default=0, help="decide each frame this many model frames later")
    d.add_argument("--oracle", default=None, help="diagnostic: label sets replaced by the truth (coarse, op)")
    d.add_argument("--tag", default="")
    d.add_argument("--out", default=None)
    d.add_argument("--save-pred", action="store_true")
    e = sub.add_parser("describe")
    e.add_argument("--data-root", default="data/InHARD")
    e.add_argument("--cache", default="data/tas_cache")
    e.add_argument("--pred", required=True, help=".npz written by decode --save-pred")
    e.add_argument("--rec", required=True)
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--seconds", type=float, default=60.0)
    e.add_argument("--min-seconds", type=float, default=0.3, help="shorter predicted events are not printed")
    args = ap.parse_args()
    {"cv": cmd_cv, "decode": cmd_decode, "describe": cmd_describe}[args.cmd](args)


if __name__ == "__main__":
    main()
