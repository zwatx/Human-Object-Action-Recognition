"""Active-vision multimodal fusion & external architecture baselines for 46-class online InHARD TAS.

Builds directly on scripts/tas_causal.py and scripts/tas_fine.py (exact same 46 canonical
object-level classes, 5-fold cross-validation on the 10 dev workers, 15 Hz features, whole-recording
training, and 0.53 s target delay), adding:

  1. External causal sequence backbones (skeleton-only):
       - gru         : 2-layer unidirectional GRU (MiniROAD-style, O(1) streaming state)
       - transformer : 4-layer causal FlashAttention Transformer (whole-recording causal self-attention)
       - mstcn       : reference causal MS-TCN (matches tas_fine.py Multi-WD)

  2. Event-triggered Active Vision (mstcn_active):
       - Injects strictly causal live 768-d DINOv2-base features (data/rgb_stream_features/inhard_s1)
         aligned strictly via ends <= frame_30hz, with decaying sample-and-hold (or pulse) memory
         and an EXACT camera-off residual invariant: when camera is off (a(t)=0), h_fused == h_skel
         bit-for-bit.
       - Trained with multi-budget modality dropout (0% camera, sparse 5-35% glimpses, 100% camera)
         so ONE frozen model operates across every camera-on budget without retraining.
       - Includes within-recording temporal RGB shuffle control for strict visual attribution.

  3. Subcommands:
       cv           Train 5-fold CV on dev workers (or --folds calib for fast falsifier).
       eval-active  Evaluate trained mstcn_active models across camera-on budgets (0..100%) using
                    strictly causal skeleton-only triggers (entropy, margin, onset, combined) vs.
                    uniform, random, and within-recording shuffled-RGB controls, with thresholds
                    calibrated strictly on training folds (no test-distribution leakage).
       bench        Measure per-frame streaming latency (ms/frame) for each backbone.
"""

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

import tas_causal as tc
import tas_fine as tf


# ---------------------------------------------------------------------------
# Strictly causal RGB alignment (inhard_s1: 2 Hz live DINOv2-base, contract v3)
# ---------------------------------------------------------------------------

def load_rgb_cache(rgb_dir, recs, lengths_30hz, shuffle_seed=None):
    """Load contract-v3 live causal DINOv2 features and align strictly to 30 Hz frames.

    Returns dict rec -> {
        'feats': (U, 768) float32,
        'ends': (U,) int64 (30 Hz frame index of each 2 Hz RGB tick),
        'valid': (U,) bool (~zero_feature & ~eof & ~decode_unavailable),
        'uid30': (T30,) int32 (index of latest RGB tick with ends[u] <= f30, or -1 before first tick),
    }
    If shuffle_seed is not None, permutes feature rows strictly WITHIN each recording
    (attribution control: preserves recording/subject/lighting context while breaking timing).
    """
    rgb_dir = Path(rgb_dir)
    out = {}
    for rec in recs:
        p = rgb_dir / f"{rec}.npz"
        if not p.exists():
            raise FileNotFoundError(f"missing causal RGB cache: {p}")
        with np.load(p, allow_pickle=False) as z:
            ver = int(np.asarray(z["artifact_version"]).item())
            kind = str(np.asarray(z["source_kind"]).item())
            if ver != 3 or kind != "live":
                raise ValueError(f"{rec}: expected contract-v3 live RGB, got v{ver} {kind!r}")
            ends = np.asarray(z["ends"], dtype=np.int64)
            feats = np.asarray(z["feats"], dtype=np.float32)
            valid = ~(
                np.asarray(z["zero_feature"], dtype=bool)
                | np.asarray(z["eof"], dtype=bool)
                | np.asarray(z["decode_unavailable"], dtype=bool)
            )
        if shuffle_seed is not None:
            seed_u = zlib.crc32(f"{shuffle_seed}:{rec}".encode()) & 0xFFFFFFFF
            rng = np.random.default_rng(seed_u)
            perm = rng.permutation(len(feats))
            feats = feats[perm]
            valid = valid[perm]
        T30 = int(lengths_30hz[rec])
        f30 = np.arange(T30, dtype=np.int64)
        # Strictly causal: uid30[t] is the largest u with ends[u] <= t (or -1 if t < ends[0]).
        uid30 = (np.searchsorted(ends, f30, side="right") - 1).astype(np.int32)
        if np.any(uid30 >= 0):
            assert np.all(ends[uid30[uid30 >= 0]] <= f30[uid30 >= 0]), f"{rec}: causality violation"
        out[rec] = {"feats": feats, "ends": ends, "valid": valid, "uid30": uid30}
    return out


def build_causal_rgb_sequence(uid15, rgb_entry, active_u, rgb_mu, rgb_sd, mode="decay", tau_s=5.0, fps=15.0,
                              rgb_norm="causal", rgb_prior=30.0, rgb_cap=300.0):
    """Map sparse/full 2 Hz glimpses onto a 15 Hz causal feature + gate sequence.

    Args:
        uid15: (T15,) int32, latest causal 2 Hz tick index at each 15 Hz frame (-1 before first tick).
        rgb_entry: dict from load_rgb_cache.
        active_u: (U,) bool, whether the camera fired at 2 Hz tick u.
        rgb_mu, rgb_sd: (768,) training-fold normalization stats.
        mode:
          'decay': latch most recent fired glimpse and decay freshness exp(-dt / tau_s).
          'pulse': emit RGB only during the active tick slot itself, zero afterward.
        rgb_norm:
          'train': standardize with training-fold (rgb_mu, rgb_sd).
          'causal': causal running standardization over fired glimpses only (strips stationary
                    worker shirt/lighting shift without future leakage).

    Returns:
        rgb_seq: (T15, 768) float32 normalized features (zero whenever gate == 0)
        meta:    (T15, 3) float32 [has_glimpse, is_fresh_tick, decay_weight]
        gate:    (T15,) float32 binary hard gate (0.0 when no glimpse is active -> exact fallback)
    """
    T = len(uid15)
    feats = rgb_entry["feats"]
    valid = rgb_entry["valid"] & active_u
    rgb_seq = np.zeros((T, feats.shape[1]), dtype=np.float32)
    meta = np.zeros((T, 3), dtype=np.float32)
    gate = np.zeros(T, dtype=np.float32)

    if not valid.any():
        return rgb_seq, meta, gate

    if rgb_norm == "causal":
        # Update running mean/var strictly along the observed (fired) glimpses only!
        obs_idx = np.flatnonzero(valid)
        obs = feats[obs_idx]
        obs_norm = tc.causal_standardise(obs, rgb_mu, rgb_sd, prior=rgb_prior, cap=rgb_cap)
        norm_feats = np.zeros_like(feats)
        norm_feats[obs_idx] = obs_norm
    else:
        norm_feats = (feats - rgb_mu) / rgb_sd

    if mode == "pulse":
        ok = (uid15 >= 0) & valid[np.maximum(uid15, 0)]
        if ok.any():
            u_ok = uid15[ok]
            rgb_seq[ok] = norm_feats[u_ok]
            meta[ok, 0] = 1.0
            meta[ok, 1] = 1.0
            meta[ok, 2] = 1.0
            gate[ok] = 1.0
        return rgb_seq, meta, gate

    # mode == "decay": vectorized causal forward latch over the 15 Hz timeline
    is_fresh_arr = (uid15 >= 0) & valid[np.maximum(uid15, 0)]
    if not is_fresh_arr.any():
        return rgb_seq, meta, gate
    u_safe = np.where(is_fresh_arr, uid15, -1)
    first_of_u = is_fresh_arr & np.r_[True, u_safe[1:] != u_safe[:-1]]
    t_idx = np.arange(T, dtype=np.int64)
    last_t = np.maximum.accumulate(np.where(first_of_u, t_idx, -1))
    has = last_t >= 0
    last_u = uid15[last_t[has]]
    age_s = (t_idx[has] - last_t[has]) / fps
    decay = np.exp(-age_s / tau_s).astype(np.float32)
    rgb_seq[has] = norm_feats[last_u]
    meta[has, 0] = 1.0
    meta[has, 1] = is_fresh_arr[has].astype(np.float32)
    meta[has, 2] = decay
    gate[has] = 1.0
    return rgb_seq, meta, gate


def sample_glimpse_mask(U, y30_fine, ends, rng, regime_probs=(0.25, 0.50, 0.25)):
    """Sample a training-time 2 Hz camera-on mask for multi-budget modality dropout."""
    p0, p_sparse, _ = regime_probs
    r = rng.random()
    if r < p0:
        return np.zeros(U, dtype=bool)
    if r >= p0 + p_sparse:
        return np.ones(U, dtype=bool)
    rate = rng.uniform(0.05, 0.35)
    mask = rng.random(U) < rate
    # Half of sparse samples also bias glimpses toward action transitions (strictly training-only)
    if rng.random() < 0.5 and U > 1:
        y_u = y30_fine[np.minimum(ends, len(y30_fine) - 1)]
        chg = np.r_[True, y_u[1:] != y_u[:-1]]
        mask = (rng.random(U) < (rate * 0.5)) | (chg & (rng.random(U) < min(0.8, rate * 2.5)))
    return mask


# ---------------------------------------------------------------------------
# Models: External Baselines (GRU, Causal Transformer) & Active-Vision MS-TCN
# ---------------------------------------------------------------------------

def build_backbone(arch, in_dim, hidden, stages, layers, dropout, heads, rgb_dim=768):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n_out = sum(heads)

    if arch == "mstcn":
        return tc.build_model(in_dim, hidden, stages, layers, dropout, heads=tuple(heads))

    if arch == "gru":
        class CausalGRU(nn.Module):
            """MiniROAD-style streaming unidirectional GRU baseline."""
            def __init__(self):
                super().__init__()
                h_dim = max(hidden * 2, 256)
                self.encoder = nn.Sequential(
                    nn.Conv1d(in_dim, h_dim, 1), nn.GELU(), nn.Dropout(dropout),
                    nn.Conv1d(h_dim, h_dim, 1), nn.GELU(),
                )
                self.gru = nn.GRU(h_dim, h_dim, num_layers=2, batch_first=True, dropout=dropout)
                self.norm = nn.LayerNorm(h_dim)
                self.drop = nn.Dropout(dropout)
                self.cls = nn.Linear(h_dim, n_out)

            def forward(self, x):  # x: (B, F, T)
                h = self.encoder(x).transpose(1, 2)  # (B, T, H)
                y, _ = self.gru(h)
                logits = self.cls(self.drop(self.norm(y))).transpose(1, 2)  # (B, C, T)
                return [logits], None

            def step(self, x_t, state=None):  # single-frame streaming O(1) inference
                h = self.encoder(x_t[:, :, None]).transpose(1, 2)  # (B, 1, H)
                y, state = self.gru(h, state)
                return self.cls(self.norm(y[:, 0])), state

        return CausalGRU()

    if arch == "transformer":
        class CausalTransformer(nn.Module):
            """TeSTra / Causal Self-Attention whole-recording streaming baseline."""
            def __init__(self, d_model=128, nhead=4, num_layers=4):
                super().__init__()
                self.d_model = d_model
                self.nhead = nhead
                self.encoder = nn.Sequential(
                    nn.Conv1d(in_dim, d_model, 1), nn.GELU(), nn.Dropout(dropout),
                    nn.Conv1d(d_model, d_model, 1), nn.GELU(),
                )
                # Local causal conv stem gives short-term position/velocity inductive bias
                self.local_conv = nn.Conv1d(d_model, d_model, 5)
                self.blocks = nn.ModuleList([
                    nn.ModuleDict({
                        "norm1": nn.LayerNorm(d_model),
                        "qkv": nn.Linear(d_model, 3 * d_model),
                        "proj": nn.Linear(d_model, d_model),
                        "drop": nn.Dropout(dropout),
                        "norm2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
                            nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
                        ),
                    })
                    for _ in range(num_layers)
                ])
                self.norm_out = nn.LayerNorm(d_model)
                self.cls = nn.Linear(d_model, n_out)

            def _rope(self, q, k):
                # Rotary positional embedding for arbitrary recording lengths (strictly causal)
                B, H, T, D = q.shape
                half = D // 2
                freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=q.device, dtype=torch.float32) / half)
                pos = torch.arange(T, device=q.device, dtype=torch.float32)[:, None] * freqs[None, :]
                cos, sin = pos.cos().to(q.dtype)[None, None], pos.sin().to(q.dtype)[None, None]
                def rot(t):
                    t1, t2 = t[..., :half], t[..., half:]
                    return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
                return rot(q), rot(k)

            def forward(self, x):  # x: (B, F, T)
                h = self.encoder(x)
                h = h + F.gelu(self.local_conv(F.pad(h, (4, 0))))
                h = h.transpose(1, 2)  # (B, T, D)
                B, T, D = h.shape
                head_d = D // self.nhead
                for blk in self.blocks:
                    z = blk["norm1"](h)
                    qkv = blk["qkv"](z).view(B, T, 3, self.nhead, head_d).permute(2, 0, 3, 1, 4)
                    q, k = self._rope(qkv[0], qkv[1])
                    v = qkv[2]
                    attn = F.scaled_dot_product_attention(
                        q, k, v, dropout_p=dropout if self.training else 0.0, is_causal=True
                    )
                    attn = attn.transpose(1, 2).contiguous().view(B, T, D)
                    h = h + blk["drop"](blk["proj"](attn))
                    h = h + blk["ffn"](blk["norm2"](h))
                logits = self.cls(self.norm_out(h)).transpose(1, 2)
                return [logits], None

        return CausalTransformer()

    if arch == "mstcn_active":
        class CausalResidual(nn.Module):
            def __init__(self, dilation):
                super().__init__()
                self.pad = 2 * dilation
                self.conv = nn.Conv1d(hidden, hidden, 3, dilation=dilation)
                self.out = nn.Conv1d(hidden, hidden, 1)
                self.drop = nn.Dropout(dropout)

            def forward(self, x):
                h = F.relu(self.conv(F.pad(x, (self.pad, 0))))
                return x + self.drop(self.out(h))

        class Stage(nn.Module):
            def __init__(self, dim_in, dim_out=n_out):
                super().__init__()
                self.inp = nn.Conv1d(dim_in, hidden, 1)
                self.layers = nn.ModuleList(CausalResidual(2**i) for i in range(layers))
                self.cls = nn.Conv1d(hidden, dim_out, 1)

            def forward(self, x):
                h = self.inp(x)
                for layer in self.layers:
                    h = layer(h)
                return self.cls(h)

        class ActiveVisionMSTCN(nn.Module):
            """Causal MS-TCN with gated residual visual injection and EXACT camera-off fallback.

            When gate == 0 everywhere, h == h_skel bit-for-bit and rgb tensors are never added.
            A single 1-frame visual glimpse injected at frame t enters Stage 1 and propagates
            forward causally across the full 819 s temporal receptive field.
            """
            def __init__(self):
                super().__init__()
                self.skel_encoder = nn.Sequential(
                    nn.Conv1d(in_dim, hidden, 1), nn.GELU(), nn.Dropout(dropout),
                    nn.Conv1d(hidden, hidden, 1), nn.GELU(),
                )
                self.rgb_norm = nn.LayerNorm(rgb_dim)
                self.rgb_encoder = nn.Sequential(
                    nn.Conv1d(rgb_dim + 3, 64, 1), nn.GELU(), nn.Dropout(dropout),
                    nn.Conv1d(64, hidden, 1), nn.GELU(),
                )
                self.gate_net = nn.Conv1d(hidden * 2 + 3, hidden, 1)
                self.stages = nn.ModuleList([Stage(hidden)] + [Stage(n_out) for _ in range(stages - 1)])

            def forward(self, x_skel, x_rgb=None, rgb_meta=None, rgb_gate=None):
                h = self.skel_encoder(x_skel)  # (B, H, T)
                if x_rgb is not None and rgb_gate is not None and torch.any(rgb_gate > 0):
                    r_norm = self.rgb_norm(x_rgb.transpose(1, 2)).transpose(1, 2)
                    r_in = torch.cat([r_norm, rgb_meta], dim=1)
                    h_rgb = self.rgb_encoder(r_in)
                    g = torch.sigmoid(self.gate_net(torch.cat([h, h_rgb, rgb_meta], dim=1)))
                    h = h + (rgb_gate[:, None, :] * g * h_rgb)
                outs = [self.stages[0](h)]
                for stage in self.stages[1:]:
                    prob = torch.cat([F.softmax(o, dim=1) for o in torch.split(outs[-1], heads, dim=1)], 1)
                    outs.append(stage(prob))
                return outs, None

        return ActiveVisionMSTCN()

    raise ValueError(f"unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Training (5-fold CV on dev workers only)
# ---------------------------------------------------------------------------

def cmd_cv(args):
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ))
    recs = tc.dev_recordings()
    data = tc.load_cache(args.cache, recs)
    labels, fine_names = tf.load_labels(args.data_root, args.cache, recs)
    for rec in recs:
        if not np.array_equal(labels[rec][:, 0], data[rec]["gt"]):
            raise SystemExit(f"{rec}: meta-action timeline differs from cached stream")

    use_rgb = args.arch == "mstcn_active"
    rgb_cache = None
    if use_rgb:
        lengths = {r: len(data[r]["gt"]) for r in recs}
        rgb_cache = load_rgb_cache(
            args.rgb_dir, recs, lengths,
            shuffle_seed=(args.seed + 777) if args.rgb_shuffle else None,
        )

    sizes = {"coarse": tc.NUM_CLASSES + 1, "fine": len(fine_names) + 1, "op": len(tf.OPS)}
    heads = args.heads.split(",")
    head_sizes = [sizes[h] for h in heads]
    cols = [tf.HEAD_COLUMN[h] for h in heads]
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
    args_clean = {k: v for k, v in vars(args).items() if k != "func"}
    results = {"args": args_clean, "device": str(device), "fine_classes": fine_names, "folds": {}}

    use_amp = device.type == "cuda" and args.arch == "transformer"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for fold in args.folds.split(","):
        if fold in tf.HELD_FOLDS:
            raise SystemExit("tas_active.py cv is development-only; held-out folds are disabled")
        train_recs, test_recs = tf.fold_split(fold, recs, args.holdout_calib, False)
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        rn_prior = {}

        if use_rgb:
            tr_rgb = np.concatenate([rgb_cache[r]["feats"][rgb_cache[r]["valid"]] for r in train_recs])
            rgb_mu = tr_rgb.mean(0).astype(np.float32)
            rgb_sd = (tr_rgb.std(0) + 1e-4).astype(np.float32)
        else:
            rgb_mu = rgb_sd = None

        def feats(rec, aug, active_override=None):
            pos = data[rec]["pos"][:, keep_of[rec]]
            y = labels[rec]
            uid = rgb_cache[rec]["uid30"] if use_rgb else None
            if aug:
                center = pos[:, hips_k].mean(0, keepdims=True)[:, None]
                rot = tc.rotation_about(up, rng.uniform(-args.yaw_aug, args.yaw_aug))
                pos = (pos - center) @ rot.T * rng.uniform(0.9, 1.1) + center
                pos = pos + rng.normal(0, args.jitter, size=(1, 1, 3)).astype(np.float32)
                pos = pos + rng.normal(0, args.jitter * 0.1, size=pos.shape).astype(np.float32)
                speed = rng.uniform(0.85, 1.15)
                idx = np.clip(np.round(np.arange(0, len(pos) - 1, speed)).astype(int), 0, len(pos) - 1)
                pos, y = pos[idx], y[idx]
                if uid is not None:
                    uid = uid[idx]
            x = tc.frame_features(pos.astype(np.float32), up, hips_k, kept_parent, args.decim, False)
            if rn_prior:
                x = tc.causal_standardise(x, rn_prior["mu"], rn_prior["sd"])
            y15 = y[:: args.decim][:, cols].copy()
            if args.delay:
                y15 = np.r_[np.full((args.delay, len(cols)), -100), y15[: -args.delay]]
            for i, h in enumerate(heads):
                if h != "op":
                    y15[:, i] = np.where(y15[:, i] == -1, sizes[h] - 1, y15[:, i])
            if not use_rgb:
                return x, y15, None, None, None
            uid15 = uid[:: args.decim]
            entry = rgb_cache[rec]
            if active_override is not None:
                active_u = active_override
            elif aug:
                if args.rgb_always_on:
                    active_u = np.ones(len(entry["feats"]), dtype=bool)
                else:
                    active_u = sample_glimpse_mask(len(entry["feats"]), labels[rec][:, 1], entry["ends"], rng)
            else:
                active_u = np.ones(len(entry["feats"]), dtype=bool)
            r_seq, r_meta, r_gate = build_causal_rgb_sequence(
                uid15, entry, active_u, rgb_mu, rgb_sd,
                mode=args.rgb_hold, tau_s=args.rgb_tau, fps=30.0 / args.decim,
                rgb_norm=args.rgb_norm,
            )
            return x, y15, r_seq, r_meta, r_gate

        raw = np.concatenate([feats(r, False)[0] for r in train_recs])
        rn_prior.update(mu=raw.mean(0), sd=raw.std(0) + 1e-4)
        stack = np.concatenate([feats(r, False)[0] for r in train_recs])
        mu, sd = stack.mean(0), stack.std(0) + 1e-4
        ys = np.concatenate([feats(r, False)[1] for r in train_recs])
        weights = []
        for i, n in enumerate(head_sizes):
            counts = np.bincount(ys[:, i][ys[:, i] >= 0], minlength=n)
            w = (counts.sum() / np.maximum(counts, 1)) ** args.class_weight_power
            w[counts == 0] = 0.0
            weights.append(torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32, device=device))

        model = build_backbone(
            args.arch, stack.shape[1], args.hidden, args.stages, args.layers,
            args.dropout, tuple(head_sizes),
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_steps = args.epochs * args.steps_per_epoch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
        t0 = time.time()

        for epoch in range(args.epochs):
            model.train()
            losses = []
            for _ in range(args.steps_per_epoch):
                batch = [feats(train_recs[rng.integers(len(train_recs))], True) for _ in range(args.batch)]
                crop = args.crop or -(-max(len(b[0]) for b in batch) // 512) * 512
                xs, yb_, rxs, rms, rgs = [], [], [], [], []
                for x, y, r_seq, r_meta, r_gate in batch:
                    L = min(crop, len(x))
                    s = rng.integers(0, len(x) - L + 1)
                    xs.append(np.pad((x[s : s + L] - mu) / sd, ((0, crop - L), (0, 0))))
                    yb_.append(np.pad(y[s : s + L], ((0, crop - L), (0, 0)), constant_values=-100))
                    if use_rgb:
                        rxs.append(np.pad(r_seq[s : s + L], ((0, crop - L), (0, 0))))
                        rms.append(np.pad(r_meta[s : s + L], ((0, crop - L), (0, 0))))
                        rgs.append(np.pad(r_gate[s : s + L], (0, crop - L)))
                xb = torch.tensor(np.stack(xs), device=device).transpose(1, 2)
                yb = torch.tensor(np.stack(yb_), device=device, dtype=torch.long)
                opt.zero_grad()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if use_rgb:
                        rxb = torch.tensor(np.stack(rxs), device=device).transpose(1, 2)
                        rmb = torch.tensor(np.stack(rms), device=device).transpose(1, 2)
                        rgb_g = torch.tensor(np.stack(rgs), device=device)
                        outs, _ = model(xb, rxb, rmb, rgb_g)
                    else:
                        outs, _ = model(xb)
                    mask = (yb[:, :, 0] != -100).float()
                    pair = mask[:, 1:] * mask[:, :-1]
                    loss = 0.0
                    for o in outs:
                        o_f = o.float()
                        for i, part in enumerate(torch.split(o_f, head_sizes, dim=1)):
                            ce = F.cross_entropy(part, yb[:, :, i], weight=weights[i], ignore_index=-100)
                            lp = F.log_softmax(part, dim=1)
                            tmse = torch.clamp((lp[:, :, 1:] - lp.detach()[:, :, :-1]) ** 2, max=16).mean(1)
                            loss = loss + head_w[i] * (ce + args.smooth * (tmse * pair).sum() / pair.sum().clamp(min=1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            if (epoch + 1) % max(1, args.epochs // 8) == 0:
                print(f"[{fold}] epoch {epoch + 1}/{args.epochs} loss {np.mean(losses):.4f} ({time.time() - t0:.0f}s)", flush=True)

        model.eval()
        # Evaluate (and for mstcn_active, evaluate BOTH 100% camera-on AND 0% camera-off + verify exact fallback!)
        modes = [("on", True), ("off", False)] if use_rgb else [("skel", None)]
        fold_m = {"params": n_params, "train_recordings": train_recs, "test_recordings": test_recs,
                  "train_seconds": time.time() - t0}
        save = {}
        with torch.no_grad():
            for tag, cam_on in modes:
                gts = {h: {} for h in heads}
                preds = {h: {} for h in heads}
                for rec in test_recs:
                    if use_rgb:
                        U = len(rgb_cache[rec]["feats"])
                        act_u = np.ones(U, dtype=bool) if cam_on else np.zeros(U, dtype=bool)
                        x, _, r_seq, r_meta, r_gate = feats(rec, False, active_override=act_u)
                        xt = torch.tensor((x - mu) / sd, device=device).T[None]
                        rxt = torch.tensor(r_seq, device=device).T[None]
                        rmt = torch.tensor(r_meta, device=device).T[None]
                        rgt = torch.tensor(r_gate, device=device)[None]
                        out = model(xt, rxt, rmt, rgt)[0][-1][0]
                        if not cam_on:
                            # Verify bit-exact camera-off fallback against None RGB
                            out_none = model(xt, None, None, None)[0][-1][0]
                            assert torch.equal(out, out_none), "camera-off exact fallback invariant failed!"
                    else:
                        x, _, _, _, _ = feats(rec, False)
                        xt = torch.tensor((x - mu) / sd, device=device).T[None]
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            out = model(xt)[0][-1][0].float()
                    for h, part in zip(heads, torch.split(out, head_sizes, dim=0)):
                        prob = torch.softmax(part, 0).T.cpu().numpy()
                        if args.delay:
                            prob = np.r_[prob[args.delay :], np.repeat(prob[-1:], args.delay, 0)]
                        key = f"p_{h}_{rec}" if tag in ("skel", "on") else f"p_{tag}_{h}_{rec}"
                        save[key] = prob.astype(np.float16)
                        p30 = tf.hold30(prob.argmax(1), len(labels[rec]), args.decim)
                        gts[h][rec] = labels[rec][:, tf.HEAD_COLUMN[h]]
                        preds[h][rec] = p30 if h == "op" else np.where(p30 == sizes[h] - 1, -1, p30)
                sub = {h: tf.seg_metrics(gts[h], preds[h], sizes[h] - (h != "op")) for h in heads}
                if tag == "skel":
                    fold_m.update(sub)
                else:
                    fold_m[f"cam_{tag}"] = sub
                    if tag == "on":
                        fold_m.update(sub)
                print(f"[{fold}/{tag}] " + "  ".join(
                    f"{h}: acc {sub[h]['frame_accuracy']:.4f} mF1 {sub[h]['frame_macro_f1']:.4f} "
                    f"F1@50 {sub[h]['f1_50']:.4f} edit {sub[h]['edit_score']:.1f}" for h in heads), flush=True)

        results["folds"][fold] = fold_m
        np.savez_compressed(out_dir / f"pred_{fold}.npz", **save)
        if args.save_model:
            ckpt = {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "mu": mu, "sd": sd, "rn_prior": dict(rn_prior),
                "rgb_mu": rgb_mu, "rgb_sd": rgb_sd,
                "heads": heads, "head_sizes": head_sizes, "args": args_clean,
                "train_recordings": train_recs, "test_recordings": test_recs,
            }
            torch.save(ckpt, out_dir / f"model_{fold}.pt")
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Event-Triggered Active Vision Evaluation (Strictly Causal!)
# ---------------------------------------------------------------------------

def trigger_scores_2hz(p_skel_fine, uid15, U, kind="entropy"):
    """Compute strictly causal skeleton-only trigger scores at every 2 Hz RGB tick u.

    At tick u, we read p_skel_fine at the FIRST 15 Hz frame t where uid15[t] == u.
    Because p_skel_fine[t] is produced by the causal skeleton-only pass (camera=OFF,
    shifted-back alignment NOT applied yet!), p_skel_fine[t] uses ONLY skeleton frames <= t.
    """
    # Map each tick u to the first 15 Hz frame index where ends[u] <= f30
    T = len(uid15)
    tick_t = np.full(U, -1, dtype=np.int64)
    for t in range(T):
        u = int(uid15[t])
        if u >= 0 and tick_t[u] < 0:
            tick_t[u] = t
    scores = np.full(U, -1e9, dtype=np.float64)
    p = np.clip(p_skel_fine.astype(np.float64), 1e-9, 1.0)
    ent = -(p * np.log(p)).sum(1)  # (T,)
    psort = np.sort(p, axis=1)
    margin = 1.0 - (psort[:, -1] - psort[:, -2])
    # Actionness-weighted entropy: ignore obvious long background stretches if needed
    p_act = 1.0 - p[:, -1]  # prob of NOT being background
    chg = np.zeros(T, dtype=np.float64)
    chg[1:] = 0.5 * np.abs(p[1:] - p[:-1]).sum(1)
    # Causal 0.5 s change (over last 7 frames ~ 0.47 s)
    chg7 = np.zeros(T, dtype=np.float64)
    if T > 7:
        chg7[7:] = 0.5 * np.abs(p[7:] - p[:-7]).sum(1)

    for u in range(U):
        t = tick_t[u]
        if t < 0:
            continue
        if kind == "entropy":
            scores[u] = ent[t]
        elif kind == "act_entropy":
            scores[u] = ent[t] * (0.2 + 0.8 * p_act[t])
        elif kind == "margin":
            scores[u] = margin[t]
        elif kind == "onset":
            scores[u] = max(chg[t], chg7[t])
        elif kind == "ent_onset":
            scores[u] = ent[t] + 1.5 * chg7[t]
        else:
            raise ValueError(f"unknown trigger kind: {kind}")
    return scores


def select_mask_causal(scores, tau, cooldown=0):
    """Strictly causal online thresholding with optional refractory cooldown (in 2 Hz ticks)."""
    U = len(scores)
    mask = np.zeros(U, dtype=bool)
    cool = 0
    for u in range(U):
        if cool > 0:
            cool -= 1
            continue
        if scores[u] >= tau:
            mask[u] = True
            cool = cooldown
    return mask


def select_mask_causal_pi(scores, tau0, target_b, eta=0.05, cooldown=0):
    """Strictly causal online thresholding with an integral rate controller.
    Uses ONLY past firing decisions (< u) to adapt tau on unseen workers."""
    U = len(scores)
    mask = np.zeros(U, dtype=bool)
    tau = float(tau0)
    cool = 0
    for u in range(U):
        fired = False
        if cool > 0:
            cool -= 1
        elif scores[u] >= tau:
            fired = True
            mask[u] = True
            cool = cooldown
        tau += eta * ((1.0 if fired else 0.0) - target_b)
    return mask


def cmd_eval_active(args):
    """Evaluate trained mstcn_active checkpoints across camera-on budgets and trigger policies."""
    import torch

    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ))
    run_dir = Path(args.run)
    recs = tc.dev_recordings()
    data = tc.load_cache(args.cache, recs)
    labels, fine_names = tf.load_labels(args.data_root, args.cache, recs)
    lengths = {r: len(data[r]["gt"]) for r in recs}
    rgb_cache = load_rgb_cache(
        args.rgb_dir, recs, lengths,
        shuffle_seed=(args.shuffle_seed if args.rgb_shuffle else None),
    )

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
    n_fine = len(fine_names)
    parsed = [tf.parse(n) for n in fine_names]
    verb_of = np.array([v for v, _, _, _ in parsed] + ["bg"])
    obj_of = np.array([o for _, o, _, _ in parsed] + ["bg"])

    budgets = [float(b) for b in args.budgets.split(",")]
    policies = args.policies.split(",")
    folds = args.folds.split(",")

    # Preload fold models and compute strictly causal raw (unshifted) skeleton-only posteriors
    # on BOTH train_recs (to calibrate tau without test leakage!) and test_recs!
    fold_objs = {}
    for fold in folds:
        ckpt = torch.load(run_dir / f"model_{fold}.pt", map_location="cpu", weights_only=False)
        cargs = ckpt["args"]
        decim = int(cargs["decim"])
        delay = int(cargs["delay"])
        heads = ckpt["heads"]
        head_sizes = ckpt["head_sizes"]
        fine_idx = heads.index("fine")
        model = build_backbone(
            "mstcn_active", len(ckpt["mu"]), cargs["hidden"], cargs["stages"], cargs["layers"],
            cargs["dropout"], tuple(head_sizes),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        mu, sd = ckpt["mu"], ckpt["sd"]
        rn_prior = ckpt["rn_prior"]
        rgb_mu, rgb_sd = ckpt["rgb_mu"], ckpt["rgb_sd"]
        hold_mode, tau_s = cargs.get("rgb_hold", "decay"), float(cargs.get("rgb_tau", 5.0))

        def skel_x(rec, _decim=decim, _rn=rn_prior, _mu=mu, _sd=sd):
            pos = data[rec]["pos"][:, keep_of[rec]]
            x = tc.frame_features(pos.astype(np.float32), up, hips_k, kept_parent, _decim, False)
            x = tc.causal_standardise(x, _rn["mu"], _rn["sd"])
            return ((x - _mu) / _sd).astype(np.float32)

        # Raw (unshifted!) causal skeleton-only posteriors for online triggering
        raw_skel_p = {}
        with torch.no_grad():
            for rec in ckpt["train_recordings"] + ckpt["test_recordings"]:
                xt = torch.tensor(skel_x(rec), device=device).T[None]
                out = model(xt, None, None, None)[0][-1][0]
                part = torch.split(out, head_sizes, dim=0)[fine_idx]
                raw_skel_p[rec] = torch.softmax(part, 0).T.cpu().numpy()

        fold_objs[fold] = {
            "ckpt": ckpt, "model": model, "decim": decim, "delay": delay,
            "heads": heads, "head_sizes": head_sizes, "fine_idx": fine_idx,
            "mu": mu, "sd": sd, "rn_prior": rn_prior, "rgb_mu": rgb_mu, "rgb_sd": rgb_sd,
            "hold_mode": hold_mode, "tau_s": tau_s, "skel_x": skel_x, "raw_skel_p": raw_skel_p,
        }

    # Optional StepGraph filter (same as paper: order=False duration-aware 8-frame lag smoother,
    # or order=True step-graph filter, evaluated with pows={'fine': 0.3})
    graphs = {}
    if args.lag > 0:
        for fold in folds:
            fo = fold_objs[fold]
            tr_lbls = [labels[r] for r in fo["ckpt"]["train_recordings"]]
            graphs[fold] = tf.StepGraph(tr_lbls, n_fine, fo["decim"], order=False)

    # Precompute trigger scores once per (fold, base_kind, rec) to avoid redundant work
    score_cache = {}
    def get_scores(fold, rec, base_kind):
        key = (fold, rec, base_kind)
        if key not in score_cache:
            fo = fold_objs[fold]
            entry = rgb_cache[rec]
            score_cache[key] = trigger_scores_2hz(
                fo["raw_skel_p"][rec], entry["uid30"][:: fo["decim"]], len(entry["feats"]), kind=base_kind
            )
        return score_cache[key]

    summary = {"run": str(run_dir), "rgb_shuffle": bool(args.rgb_shuffle), "lag": args.lag, "rows": []}
    for policy in policies:
        is_pi = policy.startswith("pi_")
        base_kind = policy[3:] if is_pi else policy
        for b in budgets:
            # Skip redundant 0% / 100% across policies except first
            if b in (0.0, 1.0) and policy != policies[0]:
                continue
            gts_all, preds_all = {}, {}
            gts_dec, preds_dec = {}, {}
            fired_tot, ticks_tot = 0, 0
            for fold in folds:
                fo = fold_objs[fold]
                decim, delay = fo["decim"], fo["delay"]
                model = fo["model"]
                # Calibrate threshold strictly on training recordings of this fold!
                tau = None
                if base_kind in ("entropy", "act_entropy", "margin", "onset", "ent_onset") and 0.0 < b < 1.0:
                    tr_sc_list = [get_scores(fold, r, base_kind) for r in fo["ckpt"]["train_recordings"]]
                    tr_scores = np.concatenate(tr_sc_list)
                    valid_s = tr_scores[tr_scores > -1e8]
                    lo, hi = float(np.min(valid_s)), float(np.max(valid_s))
                    for _ in range(25):
                        mid = 0.5 * (lo + hi)
                        f_c, t_c = 0, 0
                        for sc in tr_sc_list:
                            m = select_mask_causal(sc, mid, cooldown=args.cooldown)
                            f_c += int(m.sum()); t_c += len(m)
                        if f_c / max(t_c, 1) > b:
                            lo = mid
                        else:
                            hi = mid
                    tau = 0.5 * (lo + hi)

                with torch.no_grad():
                    for rec in fo["ckpt"]["test_recordings"]:
                        entry = rgb_cache[rec]
                        U = len(entry["feats"])
                        uid15 = entry["uid30"][::decim]
                        if b <= 0.0:
                            act_u = np.zeros(U, dtype=bool)
                        elif b >= 1.0:
                            act_u = np.ones(U, dtype=bool)
                        elif policy == "uniform":
                            step_u = max(1, int(round(1.0 / b)))
                            act_u = np.zeros(U, dtype=bool)
                            act_u[::step_u] = True
                        elif policy == "random":
                            seed_u = zlib.crc32(f"{args.rand_seed}:{rec}:{int(b * 1000)}".encode()) & 0xFFFFFFFF
                            rng_r = np.random.default_rng(seed_u)
                            act_u = rng_r.random(U) < b
                        elif is_pi:
                            sc = get_scores(fold, rec, base_kind)
                            act_u = select_mask_causal_pi(sc, tau, b, eta=args.pi_eta, cooldown=args.cooldown)
                        else:
                            sc = get_scores(fold, rec, base_kind)
                            act_u = select_mask_causal(sc, tau, cooldown=args.cooldown)

                        fired_tot += int(act_u.sum())
                        ticks_tot += U
                        r_seq, r_meta, r_gate = build_causal_rgb_sequence(
                            uid15, entry, act_u, fo["rgb_mu"], fo["rgb_sd"],
                            mode=fo["hold_mode"], tau_s=fo["tau_s"], fps=30.0 / decim,
                            rgb_norm=fo["ckpt"]["args"].get("rgb_norm", "causal"),
                        )
                        xt = torch.tensor(fo["skel_x"](rec), device=device).T[None]
                        rxt = torch.tensor(r_seq, device=device).T[None]
                        rmt = torch.tensor(r_meta, device=device).T[None]
                        rgt = torch.tensor(r_gate, device=device)[None]
                        out = model(xt, rxt, rmt, rgt)[0][-1][0]
                        part = torch.split(out, fo["head_sizes"], dim=0)[fo["fine_idx"]]
                        prob = torch.softmax(part, 0).T.cpu().numpy()
                        if delay:
                            prob = np.r_[prob[delay :], np.repeat(prob[-1:], delay, 0)]
                        p30 = tf.hold30(prob.argmax(1), len(labels[rec]), decim)
                        gts_all[rec] = labels[rec][:, 1]
                        preds_all[rec] = np.where(p30 == n_fine, -1, p30)
                        if args.lag > 0:
                            fp, _ = graphs[fold].filter({"fine": prob}, {"fine": 0.3}, lag=args.lag)
                            d30 = tf.hold30(fp.argmax(1), len(labels[rec]), decim)
                            gts_dec[rec] = labels[rec][:, 1]
                            preds_dec[rec] = np.where(d30 == n_fine, -1, d30)

            def add_vo_and_workers(m, gts, preds):
                g = np.concatenate(list(gts.values()))
                p = np.concatenate(list(preds.values()))
                act = g >= 0
                yt = np.where(g < 0, n_fine, g)[act]
                yp = np.where(p < 0, n_fine, p)[act]
                m["verb_accuracy"] = float((verb_of[yt] == verb_of[yp]).mean())
                m["object_accuracy"] = float((obj_of[yt] == obj_of[yp]).mean())
                by_w = {}
                for w in sorted({r.split("_")[0] for r in gts}):
                    w_recs = [r for r in gts if r.startswith(w + "_")]
                    wm = tf.seg_metrics({r: gts[r] for r in w_recs}, {r: preds[r] for r in w_recs}, n_fine)
                    by_w[w] = {"acc": wm["frame_accuracy"], "mF1": wm["frame_macro_f1"],
                               "f1_50": wm["f1_50"], "edit": wm["edit_score"]}
                m["by_worker"] = by_w
                return m

            m_raw = add_vo_and_workers(tf.seg_metrics(gts_all, preds_all, n_fine), gts_all, preds_all)
            m_dec = add_vo_and_workers(tf.seg_metrics(gts_dec, preds_dec, n_fine), gts_dec, preds_dec) if args.lag > 0 else None
            actual_b = fired_tot / max(ticks_tot, 1)
            row = {
                "policy": policy, "target_budget": b, "actual_budget": actual_b,
                "fired_ticks": fired_tot, "total_ticks": ticks_tot,
                "raw": {k: v for k, v in m_raw.items() if k != "per_class_f1"},
                "filtered": ({k: v for k, v in m_dec.items() if k != "per_class_f1"} if m_dec else None),
            }
            summary["rows"].append(row)
            dm = m_dec or m_raw
            print(
                f"{policy:12s} tgt={b:4.2f} act={actual_b:5.3f} | "
                f"raw acc={m_raw['frame_accuracy']*100:5.2f} mF1={m_raw['frame_macro_f1']*100:5.2f} "
                f"F1@50={m_raw['f1_50']*100:5.2f} edit={m_raw['edit_score']:5.2f} obj={m_raw['object_accuracy']*100:5.2f}"
                + (f" | filt acc={dm['frame_accuracy']*100:5.2f} F1@50={dm['f1_50']*100:5.2f} edit={dm['edit_score']:5.2f}" if m_dec else ""),
                flush=True,
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Streaming Latency Benchmark
# ---------------------------------------------------------------------------

def cmd_bench(args):
    import torch

    device = torch.device(args.device)
    heads = (14, 47, 7)
    in_dim = 193  # 21*3*3 + 3 + 1
    T = 4500  # 5-minute recording at 15 Hz
    out = {"device": str(device), "T_15hz": T, "models": {}}

    for arch in ("mstcn", "gru", "transformer", "mstcn_active"):
        m = build_backbone(arch, in_dim, 96, 3, 11, 0.25, heads).to(device).eval()
        n_params = sum(p.numel() for p in m.parameters())
        x = torch.randn(1, in_dim, T, device=device)
        with torch.no_grad():
            for _ in range(3):
                m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 10
            for _ in range(iters):
                m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
        row = {"params": n_params, "full_5min_ms": dt * 1000.0, "ms_per_frame_batch": dt * 1000.0 / T}
        # Exact O(1) single-frame causal ring-buffer streaming step for MS-TCN
        if arch == "mstcn":
            with torch.no_grad():
                # Build ring buffers for each stage's dilated causal conv layers (kernel_size=3)
                bufs = []
                ptrs = []
                for st in m.stages:
                    s_bufs, s_ptrs = [], []
                    for layer in st.layers:
                        d = layer.conv.dilation[0]
                        L_buf = 2 * d + 1
                        s_bufs.append(torch.zeros(1, layer.conv.in_channels, L_buf, device=device))
                        s_ptrs.append(0)
                    bufs.append(s_bufs)
                    ptrs.append(s_ptrs)

                def mstcn_step(x_t):  # x_t: (1, in_dim, 1)
                    h_in = m.encoder(x_t)
                    for si, st in enumerate(m.stages):
                        h = st.inp(h_in)  # (1, H, 1)
                        for li, layer in enumerate(st.layers):
                            d = layer.conv.dilation[0]
                            buf = bufs[si][li]
                            L_buf = buf.shape[2]
                            ptr = ptrs[si][li]
                            buf[:, :, ptr] = h[:, :, 0]
                            idx0 = (ptr - 2 * d) % L_buf
                            idx1 = (ptr - d) % L_buf
                            idx2 = ptr
                            w = layer.conv.weight  # (H, H, 3)
                            y = (
                                torch.matmul(buf[:, :, idx0], w[:, :, 0].T)
                                + torch.matmul(buf[:, :, idx1], w[:, :, 1].T)
                                + torch.matmul(buf[:, :, idx2], w[:, :, 2].T)
                                + layer.conv.bias
                            )
                            h = h + layer.out(torch.relu(y)[:, :, None])
                            ptrs[si][li] = (ptr + 1) % L_buf
                        out_s = st.cls(h)  # (1, n_out, 1)
                        if si + 1 < len(m.stages):
                            h_in = torch.cat(
                                [torch.softmax(o, dim=1) for o in torch.split(out_s, heads, dim=1)], dim=1
                            )
                    return out_s[:, :, 0]

                # Verify exact equivalence against batch forward over 64 frames!
                x_chk = torch.randn(1, in_dim, 64, device=device)
                y_batch = m(x_chk)[0][-1][0].T  # (64, n_out)
                y_stream = torch.stack([mstcn_step(x_chk[:, :, t : t + 1])[0] for t in range(64)], dim=0)
                max_diff = float((y_batch - y_stream).abs().max().item())
                assert max_diff < 1e-3, f"MS-TCN streaming mismatch: {max_diff}"
                xt1 = torch.randn(1, in_dim, 1, device=device)
                for _ in range(20):
                    mstcn_step(xt1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(500):
                    mstcn_step(xt1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                row["step_ms_per_frame"] = (time.perf_counter() - t0) * 1000.0 / 500
                row["step_max_diff"] = max_diff
        # Single-frame O(1) step latency for GRU
        if arch == "gru":
            xt = torch.randn(1, in_dim, device=device)
            st = None
            with torch.no_grad():
                for _ in range(20):
                    _, st = m.step(xt, st)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(500):
                    _, st = m.step(xt, st)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                row["step_ms_per_frame"] = (time.perf_counter() - t0) * 1000.0 / 500
        out["models"][arch] = row
        step_str = f"  step={row['step_ms_per_frame']:.3f}ms/f" if "step_ms_per_frame" in row else ""
        print(f"{arch:14s}: params={n_params:8,d}  5min={row['full_5min_ms']:7.2f}ms  ms/frame={row['ms_per_frame_batch']:.4f}{step_str}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cv")
    c.add_argument("--arch", choices=("mstcn", "gru", "transformer", "mstcn_active"), required=True)
    c.add_argument("--cache", default="data/tas_cache")
    c.add_argument("--data-root", default="data/InHARD")
    c.add_argument("--rgb-dir", default="data/rgb_stream_features/inhard_s1")
    c.add_argument("--rgb-hold", choices=("decay", "pulse"), default="decay")
    c.add_argument("--rgb-norm", choices=("train", "causal"), default="causal")
    c.add_argument("--rgb-tau", type=float, default=5.0)
    c.add_argument("--rgb-always-on", action="store_true")
    c.add_argument("--rgb-shuffle", action="store_true")
    c.add_argument("--heads", default="coarse,fine,op")
    c.add_argument("--head-weights", default=None)
    c.add_argument("--folds", default="f1,f2,f3,f4,calib")
    c.add_argument("--holdout-calib", action="store_true")
    c.add_argument("--decim", type=int, default=2)
    c.add_argument("--delay", type=int, default=8)
    c.add_argument("--hidden", type=int, default=96)
    c.add_argument("--stages", type=int, default=3)
    c.add_argument("--layers", type=int, default=11)
    c.add_argument("--dropout", type=float, default=0.3)
    c.add_argument("--epochs", type=int, default=40)
    c.add_argument("--steps-per-epoch", type=int, default=25)
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--crop", type=int, default=0)
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--weight-decay", type=float, default=1e-2)
    c.add_argument("--smooth", type=float, default=0.3)
    c.add_argument("--class-weight-power", type=float, default=0.5)
    c.add_argument("--yaw-aug", type=float, default=25.0)
    c.add_argument("--jitter", type=float, default=2.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="auto")
    c.add_argument("--save-model", action="store_true")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cv)

    e = sub.add_parser("eval-active")
    e.add_argument("--run", required=True)
    e.add_argument("--cache", default="data/tas_cache")
    e.add_argument("--data-root", default="data/InHARD")
    e.add_argument("--rgb-dir", default="data/rgb_stream_features/inhard_s1")
    e.add_argument("--rgb-shuffle", action="store_true")
    e.add_argument("--shuffle-seed", type=int, default=999)
    e.add_argument("--folds", default="f1,f2,f3,f4,calib")
    e.add_argument("--budgets", default="0.0,0.05,0.10,0.15,0.20,0.35,0.50,1.0")
    e.add_argument("--policies", default="pi_entropy,pi_act_entropy,pi_ent_onset,entropy,uniform,random")
    e.add_argument("--pi-eta", type=float, default=0.05)
    e.add_argument("--cooldown", type=int, default=1)
    e.add_argument("--lag", type=int, default=8)
    e.add_argument("--rand-seed", type=int, default=42)
    e.add_argument("--device", default="auto")
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_eval_active)

    b = sub.add_parser("bench")
    b.add_argument("--device", default="cpu")
    b.add_argument("--out", default=None)
    b.set_defaults(func=cmd_bench)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
