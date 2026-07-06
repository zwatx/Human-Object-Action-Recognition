"""On-the-fly skeleton augmentation for training (Phase 9 group A).

Two formats, chosen explicitly via --augment-format:
  3d     — InHARD BVH world-space joints (cm), first-frame-root-centered,
           Y (channel 1) vertical. Rotation is about the vertical axis.
  2dconf — IKEA 2D poses: x,y in [-1, 1] about the image center, channel 2 is
           confidence in [0, 1]; absent joints are all-zero and must stay
           all-zero. Rotation/scale are linear maps about the origin, so
           absent joints are preserved automatically; translation is masked to
           present joints; dropout zeroes coordinates and confidence together;
           temporal resampling uses nearest-neighbor so output frames are
           actual input frames (no interpolation ghosts on absent joints).

Per-format levers (registered in docs/post_phase8_execution_plan.md Step B):
3d gets jitter, 2dconf gets translation; both get rotation, scale and
(medium) temporal crop; dropout is 2dconf-only.

All random parameters are drawn per sample on CPU from the caller's seeded
generator, so runs stay reproducible under --seed regardless of device.
"""

import torch
import torch.nn.functional as F

LEVELS = {
    "light": {"rot_deg": 10.0, "scale": 0.05, "jitter": 0.0, "translate": 0.02,
              "tcrop": 0.0, "dropout": 0.0},
    "medium": {"rot_deg": 15.0, "scale": 0.10, "jitter": 0.01, "translate": 0.04,
               "tcrop": 0.1, "dropout": 0.05},
}
JITTER_UNIT_3D = 100.0  # jitter sigma in cm = jitter * this


def _uniform(n, lo, hi, gen):
    return torch.rand(n, generator=gen) * (hi - lo) + lo


def _temporal_crop(x, frac, gen, mode):
    """Per-sample random contiguous window of >= (1-frac)*T frames, resized
    back to T. mode='nearest' selects real frames (2dconf zero preservation);
    mode='linear' interpolates (3d)."""
    N, C, T, V = x.shape
    lens = (_uniform(N, 1.0 - frac, 1.0, gen) * T).round().long().clamp(4, T)
    starts = ((T - lens).float() * torch.rand(N, generator=gen)).long()
    out = x.clone()
    for i in range(N):
        s, l = int(starts[i]), int(lens[i])
        if l == T:
            continue
        w = x[i : i + 1, :, s : s + l, :].permute(0, 1, 3, 2).reshape(1, C * V, l)
        kw = {"align_corners": True} if mode == "linear" else {}
        w = F.interpolate(w, size=T, mode=mode, **kw)
        out[i] = w.reshape(1, C, V, T).permute(0, 1, 3, 2)[0]
    return out


def augment(x, level, fmt, gen):
    """Return an augmented copy of x (N, C, T, V). x is not modified."""
    p = LEVELS[level]
    N = x.shape[0]
    dev = x.device

    theta = torch.deg2rad(_uniform(N, -p["rot_deg"], p["rot_deg"], gen)).to(dev)
    cos, sin = torch.cos(theta).view(N, 1, 1), torch.sin(theta).view(N, 1, 1)
    scale = _uniform(N, 1.0 - p["scale"], 1.0 + p["scale"], gen).to(dev).view(N, 1, 1)

    x = x.clone()
    if fmt == "3d":
        # rotate (x, z) about the vertical Y axis, then uniform scale
        cx, cz = x[:, 0], x[:, 2]
        x[:, 0], x[:, 2] = cx * cos + cz * sin, -cx * sin + cz * cos
        x[:, :3] = x[:, :3] * scale.unsqueeze(1)
    else:  # 2dconf: in-plane rotation + scale about the image center; both are
        # linear, so all-zero (absent) joints stay all-zero
        cx, cy = x[:, 0], x[:, 1]
        x[:, 0], x[:, 1] = cx * cos - cy * sin, cx * sin + cy * cos
        x[:, :2] = x[:, :2] * scale.unsqueeze(1)

    if fmt == "3d" and p["jitter"]:
        sigma = p["jitter"] * JITTER_UNIT_3D
        noise = torch.randn(N, 3, x.shape[2], x.shape[3], generator=gen).to(dev) * sigma
        x[:, :3] = x[:, :3] + noise

    if fmt == "2dconf" and p["translate"]:
        off = _uniform(N * 2, -p["translate"], p["translate"], gen).view(N, 2, 1, 1).to(dev)
        present = (x[:, 2:3] > 0)
        x[:, :2] = x[:, :2] + off * present

    if p["dropout"] and fmt == "2dconf":
        keep = (torch.rand(N, x.shape[3], generator=gen) >= p["dropout"]).to(dev)
        x = x * keep.view(N, 1, 1, -1)

    if p["tcrop"]:
        x = _temporal_crop(x, p["tcrop"], gen, "linear" if fmt == "3d" else "nearest")
    return x
