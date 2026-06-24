"""Minimal BVH parser with forward kinematics.

Parses a BVH file into joint hierarchy + per-frame channel values and computes
world-space joint positions via FK. Only depends on numpy.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Joint:
    name: str
    parent: int  # index into joints list, -1 for root
    offset: np.ndarray  # (3,)
    channels: list = field(default_factory=list)  # e.g. ["Xposition", ..., "Zrotation"]
    channel_start: int = 0  # index of first channel in the frame vector


class BVH:
    def __init__(self, joints, frames, frame_time):
        self.joints = joints  # list[Joint], topological order (parents first)
        self.frames = frames  # (T, total_channels) float32
        self.frame_time = frame_time

    @property
    def joint_names(self):
        return [j.name for j in self.joints]

    @property
    def parents(self):
        return [j.parent for j in self.joints]

    def world_positions(self, start=None, end=None):
        """Compute world-space joint positions. Returns (T, J, 3) float32."""
        frames = self.frames[start:end]
        T = frames.shape[0]
        J = len(self.joints)
        pos = np.zeros((T, J, 3), dtype=np.float32)
        rot = np.zeros((T, J, 3, 3), dtype=np.float32)

        for ji, joint in enumerate(self.joints):
            local_t = np.broadcast_to(joint.offset, (T, 3)).copy()
            local_r = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
            for ci, ch in enumerate(joint.channels):
                vals = frames[:, joint.channel_start + ci]
                if ch == "Xposition":
                    local_t[:, 0] += vals
                elif ch == "Yposition":
                    local_t[:, 1] += vals
                elif ch == "Zposition":
                    local_t[:, 2] += vals
                elif ch.endswith("rotation"):
                    axis = ch[0]  # 'X' | 'Y' | 'Z'
                    local_r = local_r @ _axis_rot(vals, axis)
            if joint.parent < 0:
                pos[:, ji] = local_t
                rot[:, ji] = local_r
            else:
                p = joint.parent
                pos[:, ji] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], local_t)
                rot[:, ji] = rot[:, p] @ local_r
        return pos


def _axis_rot(deg, axis):
    """Rotation matrices (T, 3, 3) for angles in degrees around a fixed axis."""
    rad = np.deg2rad(deg.astype(np.float64))
    c, s = np.cos(rad), np.sin(rad)
    T = deg.shape[0]
    m = np.zeros((T, 3, 3), dtype=np.float32)
    if axis == "X":
        m[:, 0, 0] = 1
        m[:, 1, 1], m[:, 1, 2] = c, -s
        m[:, 2, 1], m[:, 2, 2] = s, c
    elif axis == "Y":
        m[:, 0, 0], m[:, 0, 2] = c, s
        m[:, 1, 1] = 1
        m[:, 2, 0], m[:, 2, 2] = -s, c
    else:  # Z
        m[:, 0, 0], m[:, 0, 1] = c, -s
        m[:, 1, 0], m[:, 1, 1] = s, c
        m[:, 2, 2] = 1
    return m


def load(path, load_motion=True):
    with open(path) as f:
        text = f.read()
    tokens = text.split()
    i = 0

    def expect(tok):
        nonlocal i
        if tokens[i].upper() != tok:
            raise ValueError(f"BVH parse error at token {i}: expected {tok}, got {tokens[i]}")
        i += 1

    expect("HIERARCHY")
    joints = []
    stack = []  # indices of ancestor joints
    channel_count = 0

    while i < len(tokens):
        tok = tokens[i].upper()
        if tok in ("ROOT", "JOINT"):
            i += 1
            name = tokens[i]
            i += 1
            expect("{")
            expect("OFFSET")
            offset = np.array([float(tokens[i]), float(tokens[i + 1]), float(tokens[i + 2])], dtype=np.float32)
            i += 3
            expect("CHANNELS")
            n = int(tokens[i])
            i += 1
            channels = tokens[i : i + n]
            i += n
            parent = stack[-1] if stack else -1
            joints.append(Joint(name, parent, offset, channels, channel_count))
            channel_count += n
            stack.append(len(joints) - 1)
        elif tok == "END":  # "End Site"
            i += 2
            expect("{")
            expect("OFFSET")
            i += 3
            expect("}")
        elif tok == "}":
            i += 1
            stack.pop()
        elif tok == "MOTION":
            i += 1
            break
        else:
            raise ValueError(f"BVH parse error: unexpected token {tokens[i]}")

    expect("FRAMES:")
    n_frames = int(tokens[i])
    i += 1
    # "Frame Time: <t>"
    i += 2
    frame_time = float(tokens[i])
    i += 1

    if load_motion:
        vals = np.array(tokens[i : i + n_frames * channel_count], dtype=np.float32)
        frames = vals.reshape(n_frames, channel_count)
    else:
        frames = np.zeros((0, channel_count), dtype=np.float32)
    return BVH(joints, frames, frame_time)
