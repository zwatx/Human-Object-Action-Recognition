"""Derived skeleton input streams (Phase 13 candidates 1 and 5).

Builds extra input channels from the base skeleton tensor and concatenates
them along C, so the ST-GCN consumes them through its existing data_bn /
graph-conv path (in_channels simply grows). Applied identically at train and
eval time; the spec is recorded in the run's config.json.

Formats (matching --augment-format):
  2dconf: channels (x, y, conf). bone/velocity are computed on x/y only and
          masked so absent joints (conf == 0) contribute exact zeros;
          velocity is confidence-gated (scaled by the min of the two frames'
          confidences) per plan rev 3 Phase 13 candidate 1.
  3d:     channels (x, y, z), clean mocap — plain differences, no gating.

Streams:
  joint: the input tensor unchanged (always first).
  bone:  coord(v) - coord(parent(v)) per frame; roots stay zero.
  vel:   coord(t+1) - coord(t) per joint; last frame stays zero.
"""

import json
from pathlib import Path

import torch

STREAMS = ("joint", "bone", "vel")


def parse_spec(spec):
    parts = tuple(s.strip() for s in spec.split(",") if s.strip())
    if not parts or parts[0] != "joint":
        raise ValueError(f"--skeleton-streams must start with 'joint': {spec!r}")
    unknown = [p for p in parts if p not in STREAMS]
    if unknown or len(set(parts)) != len(parts):
        raise ValueError(f"bad --skeleton-streams {spec!r} (streams: {STREAMS})")
    return parts


def load_parents(data_dir):
    return json.load(open(Path(data_dir) / "parents.json"))["parents"]


def build_streams(X, spec, fmt, parents):
    """X: (N, C, T, V) float32. Returns (N, C', T, V) with derived channels."""
    parts = parse_spec(spec)
    if fmt == "2dconf":
        coords, mask = X[:, :2], (X[:, 2:3] > 0).to(X.dtype)  # (N,2,T,V), (N,1,T,V)
        conf = X[:, 2:3]
    elif fmt == "3d":
        coords, mask, conf = X, None, None
    else:
        raise ValueError(f"unknown stream format {fmt!r}")
    out = [X]
    for name in parts[1:]:
        if name == "bone":
            par = torch.tensor([p if p >= 0 else v for v, p in enumerate(parents)],
                               device=X.device)
            bone = coords - coords[:, :, :, par]
            if mask is not None:
                bone = bone * mask * mask[:, :, :, par]
            out.append(bone)
        elif name == "vel":
            vel = torch.zeros_like(coords)
            vel[:, :, :-1] = coords[:, :, 1:] - coords[:, :, :-1]
            if mask is not None:
                both = mask[:, :, 1:] * mask[:, :, :-1]
                gate = torch.minimum(conf[:, :, 1:], conf[:, :, :-1]) * both
                vel[:, :, :-1] = vel[:, :, :-1] * gate
            out.append(vel)
    return torch.cat(out, dim=1)
